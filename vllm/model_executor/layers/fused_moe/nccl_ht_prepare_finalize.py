# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Callable, Optional, Union

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous, TopKWeightAndReduceDelegate)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id


class NCCLHTPrepareAndFinalize(mk.FusedMoEPrepareAndFinalize):
    """
    Prepare/Finalize using NCCL high-throughput kernels via NCCLEPBuffer.

    Compared to low-latency (LL) mode:
    - Uses Standard activation format: 2D tensors of shape [num_tokens, hidden].
    - Dispatch inputs: (x, topk_weights); outputs: (recv_x, recv_topk_weights, recv_topk_idx).
    - Combine: the NCCL combine kernel performs aggregation and weight application.
      TopKWeightAndReduceContiguous is not used because HT tensors are
      [num_recv_tokens, hidden], not [m * top_k, hidden].
    - Intended for throughput-oriented workloads.
    """

    def __init__(self,
                 communicator,
                 num_dispatchers: int,
                 num_local_experts: int,
                 use_fp8_dispatch: bool = False):
        super().__init__()
        raise NotImplementedError(
            "NCCL high-throughput (HT) prepare/finalize is not yet implemented; "
            "use low-latency (LL) backend instead (e.g. nccl_low_latency).")

        self.communicator = communicator
        self.num_local_experts = num_local_experts
        self.use_fp8_dispatch = use_fp8_dispatch
        self.num_dispatchers_ = num_dispatchers

        # Reserved for future per-token scale handling in HT mode.
        self._dispatched_scales = False

        # When True, dispatch/combine use async_finish for communication-compute
        # overlap.
        self.async_prepare = True

        # The dispatch function returns a handle that the combine function
        # requires. We store the handle here so it is available to the
        # combine function.
        self.handles: list[Optional[tuple]] = [None, None]

        # Store intermediate tensors for explicit memory management.
        # Double-buffered to match handles pattern.
        self._recv_x: list[Optional[torch.Tensor]] = [None, None]
        self._recv_topk_idx: list[Optional[torch.Tensor]] = [None, None]
        self._recv_topk_weights: list[Optional[torch.Tensor]] = [None, None]

    def __del__(self):
        """Cleanup any orphaned MoE handles and tensors on destruction."""
        try:
            for i, handle in enumerate(self.handles):
                if handle is not None:
                    self.communicator.destroy_handle(handle)
                    self.handles[i] = None
            # Explicitly release intermediate tensors
            for i in range(len(self._recv_x)):
                self._recv_x[i] = None
                self._recv_topk_idx[i] = None
                self._recv_topk_weights[i] = None
        except Exception:
            pass  # Best effort cleanup

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        # High-throughput mode uses Standard format: 2D tensors [num_recv_tokens, hidden].
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> Optional[int]:
        # Return None; allocation size is determined at runtime by the NCCL EP handle.
        return None

    def topk_indices_dtype(self) -> Optional[torch.dtype]:
        return torch.int64

    def _do_dispatch(
        self,
        tokens: torch.Tensor,
        token_scales: Optional[torch.Tensor],
        rank_topk_ids: torch.Tensor,
        rank_topk_weights: torch.Tensor,
        num_experts: int,
        a1_scale: Optional[torch.Tensor],
        quant_config: FusedMoEQuantConfig,
    ) -> Callable:
        has_scales = token_scales is not None

        (recv_x, recv_topk_idx, recv_topk_weights,
         moe_handle, dispatch_hook,
         num_token_per_local_expert) = self.communicator.dispatch(
            x=tokens,
            topk_idx=rank_topk_ids,
            topk_weights=rank_topk_weights,
            use_fp8=self.use_fp8_dispatch,
            handle=None,
        )

        a2a_idx = dbo_current_ubatch_id()
        self.handles[a2a_idx] = moe_handle

        # Store intermediate tensors for explicit memory management
        self._recv_x[a2a_idx] = recv_x
        self._recv_topk_idx[a2a_idx] = recv_topk_idx
        self._recv_topk_weights[a2a_idx] = recv_topk_weights

        return lambda: self._receiver(
            has_scales=False,
            token_data=recv_x,
            expert_topk_ids=recv_topk_idx,
            num_experts=num_experts,
            expert_topk_weights=recv_topk_weights,
            a1_scale=a1_scale,
            quant_config=quant_config,
            num_token_per_local_expert=num_token_per_local_expert)

    def _receiver(
        self,
        has_scales: bool,
        token_data: Union[tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        expert_topk_ids: Optional[torch.Tensor],
        num_experts: int,
        expert_topk_weights: Optional[torch.Tensor],
        a1_scale: Optional[torch.Tensor],
        quant_config: FusedMoEQuantConfig,
        num_token_per_local_expert: list[int],
    ) -> mk.PrepareResultType:
        # Per-token scales are not used in the HT path.
        if has_scales:
            expert_x, expert_x_scale = token_data
        else:
            expert_x, expert_x_scale = token_data, None

        # Convert local expert indices to global for Triton experts and expert_map.
        assert expert_topk_ids is not None
        rank_offset = self.communicator.rank * self.num_local_experts
        expert_topk_ids = torch.where(
            expert_topk_ids == -1,
            (num_experts - 1) if self.communicator.rank == 0 else 0,
            expert_topk_ids + rank_offset,
        )

        # ExpertTokensMetadata expects a CPU list of per-expert token counts.
        expert_tokens_meta = mk.ExpertTokensMetadata.make_from_list(
            num_token_per_local_expert, device=expert_x.device)

        # NCCL EP dispatch supports only block-quantized activation scales;
        # otherwise we dispatch in bfloat16 and quantize here.
        if not quant_config.is_block_quantized:
            # Quantize after dispatch (non-block-quantized path).
            expert_x_scale = None
            if expert_x.numel() != 0:
                expert_x, expert_x_scale = moe_kernel_quantize_input(
                    expert_x,
                    a1_scale,
                    quant_dtype=quant_config.quant_dtype,
                    per_act_token_quant=False,
                    block_shape=quant_config.block_shape)

        return (
            expert_x,
            expert_x_scale,
            expert_tokens_meta,
            expert_topk_ids,
            expert_topk_weights,
        )

    def supports_async(self) -> bool:
        return True

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: Optional[torch.Tensor],
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
    ) -> tuple[Callable, mk.ReceiverType]:
        if apply_router_weight_on_input:
            top_k = topk_ids.size(1)  # topk_ids shape: [num_tokens, top_k]
            assert top_k == 1, (
                "apply_router_weight_on_input is only implemented for topk=1")
            a1 = a1 * topk_weights.to(a1.dtype)

        if quant_config.is_block_quantized:
            # Quantize then dispatch.
            a1q, a1q_scale = moe_kernel_quantize_input(
                a1,
                quant_config.a1_scale,
                quant_dtype=quant_config.quant_dtype,
                per_act_token_quant=quant_config.per_act_token_quant,
                block_shape=quant_config.block_shape,
            )
            if a1q_scale is not None and a1q_scale.numel() == 1:
                a1q_scale = a1q_scale.view(1, 1)
            a1_post_scale = None
        else:
            # Dispatch in bfloat16; quantize in _receiver.
            a1q = a1
            a1q_scale = None
            a1_post_scale = quant_config.a1_scale

        return (lambda *args: None,
                self._do_dispatch(tokens=a1q,
                                  token_scales=a1q_scale,
                                  rank_topk_ids=topk_ids,
                                  rank_topk_weights=topk_weights,
                                  num_experts=num_experts,
                                  a1_scale=a1_post_scale,
                                  quant_config=quant_config))

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: Optional[torch.Tensor],
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
    ) -> mk.PrepareResultType:
        (_, receiver) = self.prepare_async(
            a1, topk_weights, topk_ids, num_experts, expert_map,
            apply_router_weight_on_input, quant_config)
        return receiver()

    def _finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        do_async: bool,
    ) -> Optional[Callable]:
        # fused_expert_output may be empty when no tokens are assigned to this
        # expert-parallel rank in the all2all.
        if fused_expert_output.numel() != 0:
            if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
                weight_and_reduce_impl = TopKWeightAndReduceContiguous()
            fused_expert_output = weight_and_reduce_impl.apply(
                output=None,
                fused_expert_output=fused_expert_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        a2a_idx = dbo_current_ubatch_id()
        handle = self.handles[a2a_idx]
        assert handle is not None

        # Write combined output into the provided output buffer.
        combined_x, _, combine_hook = self.communicator.combine(
            x=fused_expert_output,
            handle=handle,
            topk_weights=None,  # Unused in HT; weights have already been applied.
            recv_x=output,
            recv_topk_weights=None,  # HT combine does not use top-k weights
        )
        # handles cleanup on completion.
        self.handles[a2a_idx] = None

        # Wrap combine_hook with explicit memory cleanup
        def cleanup_hook():
            combine_hook()
            # Explicitly nullify intermediate tensors to release GPU memory
            self._recv_x[a2a_idx] = None
            self._recv_topk_idx[a2a_idx] = None
            self._recv_topk_weights[a2a_idx] = None

        if do_async:
            return cleanup_hook
        else:
            cleanup_hook()
            return None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> Callable:
        recv_hook = self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=True,
        )
        assert recv_hook is not None
        return recv_hook

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
