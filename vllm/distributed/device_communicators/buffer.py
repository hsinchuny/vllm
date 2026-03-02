# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NCCLEPBuffer: High-level Python interface for NCCL EP dispatch and combine operations.

This module provides a Buffer class similar to DeepEP's Buffer, adapted for vLLM's
MoE all2all backend. It wraps the low-level NCCL EP C API with a Pythonic interface.

REQUIREMENTS:
    1. NCCL library with MoE extensions
    2. PyTorch distributed initialized
"""

import ctypes
import ctypes.util
import logging
import os
from typing import Optional, Tuple, Union, Any

import torch

try:
    from nccl_ep import (
        NCCLLibrary,
        get_nccl_comm_from_group,
        ncclDataTypeEnum,
        ncclEpAlgorithm_t,
        ncclEpDispatchConfig_t,
        ncclEpGroupConfig_t,
        ncclEpTensorTag_t,
        ncclNDTensor_t,
        ncclEpAllocFn_t,
        ncclEpFreeFn_t,
        CUDA_SUCCESS,
        CUDA_ERROR_MEMORY_ALLOCATION,
    )
except ImportError as e:
    raise ImportError(
        "Failed to import NCCL EP wrapper. "
        "Please install the nccl-ep package from: "
        "tools/ep_kernels/ep_kernels_workspace/nccl-moe/nccl-ep/python\n"
        f"Error: {e}"
    )

# Logger for NCCL EP buffer operations
logger = logging.getLogger(__name__)

# Global tensor map to prevent garbage collection (PyTorch allocator integration)
_g_tensor_map: dict = {}

# Global references to prevent garbage collection of callback wrappers
_g_pytorch_alloc_callback = None
_g_pytorch_free_callback = None


def _pytorch_alloc_callback(ptr_ptr, size: int) -> int:
    """Allocate memory from PyTorch's caching allocator for NCCL EP.

    Uses PyTorch's memory pool instead of cudaMalloc for efficiency.

    Args:
        ptr_ptr: Pointer to pointer where allocated address will be stored
        size: Number of bytes to allocate

    Returns:
        cudaError_t (0 = cudaSuccess, 2 = cudaErrorMemoryAllocation)
    """
    try:
        # Allocate a byte tensor of the requested size
        tensor = torch.empty(size, dtype=torch.uint8, device='cuda')
        ptr = tensor.data_ptr()

        # Store tensor to prevent garbage collection
        _g_tensor_map[ptr] = tensor

        # Write pointer value to output parameter
        ptr_ptr[0] = ptr
        return CUDA_SUCCESS
    except Exception as e:
        logger.error(f"PyTorch alloc failed for {size} bytes: {e}")
        return CUDA_ERROR_MEMORY_ALLOCATION


def _pytorch_free_callback(ptr: int) -> int:
    """Free memory back to PyTorch's caching allocator.

    Args:
        ptr: Pointer to memory to free

    Returns:
        cudaError_t (0 = cudaSuccess)
    """
    try:
        # Remove from map, tensor will be garbage collected
        _g_tensor_map.pop(ptr, None)
        return CUDA_SUCCESS
    except Exception as e:
        logger.error(f"PyTorch free failed: {e}")
        return CUDA_SUCCESS  # Don't fail on free errors


def _get_pytorch_allocator_callbacks():
    """Get or create PyTorch allocator callback wrappers.

    Returns:
        Tuple of (alloc_callback, free_callback) ctypes function pointers
    """
    global _g_pytorch_alloc_callback, _g_pytorch_free_callback

    if _g_pytorch_alloc_callback is None:
        # Ensure CUDA is initialized
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")  # Force context creation

        # Create callback wrappers (must keep references to prevent GC)
        _g_pytorch_alloc_callback = ncclEpAllocFn_t(_pytorch_alloc_callback)
        _g_pytorch_free_callback = ncclEpFreeFn_t(_pytorch_free_callback)

    return _g_pytorch_alloc_callback, _g_pytorch_free_callback

# Control logging verbosity via environment variable
# Set NCCL_EP_LOG_LEVEL=INFO or NCCL_EP_LOG_LEVEL=DEBUG to see logs
_NCCL_EP_LOG_LEVEL = os.environ.get("NCCL_EP_LOG_LEVEL", "WARNING").upper()
if _NCCL_EP_LOG_LEVEL == "DEBUG":
    logger.setLevel(logging.DEBUG)
elif _NCCL_EP_LOG_LEVEL == "INFO":
    logger.setLevel(logging.INFO)
else:
    logger.setLevel(logging.WARNING)

# Add handler with minimal format to match NCCL output style (message only, no Python prefix)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(_handler)
    logger.propagate = False  # Don't duplicate to root logger


def _nccl_log_prefix() -> str:
    """Generate NCCL-style log prefix: hostname:pid:pid [local_rank]"""
    import socket
    pid = os.getpid()
    hostname = socket.gethostname()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    return f"{hostname}:{pid}:{pid} [{local_rank}]"


class NDTensorWrapper:
    """Wrapper that encapsulates ncclNDTensor_t with its sizes/strides arrays.

    This class keeps the ctypes arrays alive as long as the wrapper exists,
    preventing dangling pointers when the nd_tensor struct references them.

    Usage:
        wrapper = NDTensorWrapper(tensor, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
        # Pass wrapper.nd_tensor to C API
        ctypes.pointer(wrapper.nd_tensor)

        # Later, update data pointer for reuse:
        wrapper.update_data_ptr(new_tensor)
    """
    __slots__ = ['nd_tensor', '_sizes', '_strides', '_pointer', '_max_ndim']

    def __init__(self, tensor: Optional[torch.Tensor] = None, tag: int = 0, flags: int = 0, max_ndim: int = 2):
        """Create an NDTensorWrapper from a PyTorch tensor or pre-allocate for later use.

        Args:
            tensor: PyTorch tensor (must be contiguous), or None to pre-allocate
            tag: Tensor tag (e.g., NCCL_EP_TENSOR_TAG_TOKENS)
            flags: Tensor flags
            max_ndim: Maximum number of dimensions (for pre-allocation)
        """
        self._max_ndim = max_ndim
        self.nd_tensor = ncclNDTensor_t()
        self.nd_tensor.version = 1

        # Pre-allocate arrays at max size
        self._sizes = (ctypes.c_uint * max_ndim)()
        self._strides = (ctypes.c_uint * max_ndim)()
        self.nd_tensor.sizes = ctypes.cast(self._sizes, ctypes.POINTER(ctypes.c_uint))
        self.nd_tensor.strides = ctypes.cast(self._strides, ctypes.POINTER(ctypes.c_uint))

        # Pre-create pointer
        self._pointer = ctypes.pointer(self.nd_tensor)

        if tensor is not None:
            self.configure(tensor, tag, flags)

    def configure(self, tensor: torch.Tensor, tag: int = 0, flags: int = 0):
        """Configure this wrapper for a tensor. Updates values in-place, no allocations."""
        ndim = len(tensor.shape)
        assert ndim <= self._max_ndim, f"ndim {ndim} exceeds max_ndim {self._max_ndim}"

        self.nd_tensor.ndim = ndim
        for i in range(ndim):
            self._sizes[i] = tensor.shape[i]
            self._strides[i] = 1

        self.nd_tensor.datatype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nd_tensor.data = tensor.data_ptr()
        self.nd_tensor.tag = tag
        self.nd_tensor.flags = flags

    def update_data_ptr(self, tensor: torch.Tensor):
        """Update only the data pointer for reuse with a new tensor.

        Note: The new tensor must have the same shape and dtype as the original.
        """
        self.nd_tensor.data = tensor.data_ptr()

    def get_pointer(self):
        """Get a ctypes pointer to the nd_tensor for passing to C API."""
        return self._pointer


class NCCLEPBuffer:
    """Buffer for NCCL EP low-latency dispatch and combine operations.

    This buffer uses pre-allocated buffers and supports the low-latency algorithm.
    Similar to the flow in NCCLLLPrepareAndFinalize:
    - dispatch: creates handle, performs dispatch, returns handle
    - combine: takes the handle and performs combine
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup = None,
        num_experts: int = None,
        hidden_dim: int = None,
        max_tokens_per_rank: int = None,
        num_dispatchers: int = None,
        token_size_bytes: int = None,
        algorithm: int = ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY,
        nvl_buffer_size: int = 0,
        rdma_buffer_size: int = 0,
        num_qp_per_rank: int = 0,
        num_channels: int = 0,
        use_pytorch_allocator: bool = True,
    ):
        """Initialize NCCL EP buffer (low-latency and high-throughput modes).

        Args:
            group: PyTorch distributed process group
            num_experts: Total number of experts across all ranks
            hidden_dim: Hidden dimension size
            max_tokens_per_rank: Maximum tokens per rank (required for LL mode)
            num_dispatchers: Number of dispatchers (world_size)
            token_size_bytes: Token size in bytes (required)
            algorithm: NCCL EP algorithm (LOW_LATENCY or HIGH_THROUGHPUT).
                Currently only LOW_LATENCY is fully supported.
            nvl_buffer_size: NVLink buffer size in bytes (0 = auto)
            rdma_buffer_size: RDMA buffer size in bytes (0 = auto)
            num_qp_per_rank: Number of RDMA queue pairs per rank (0 = auto)
            num_channels: Number of communication channels (0 = auto)
            use_pytorch_allocator: Use PyTorch's allocator for NCCL internal buffers
        """
        if num_experts is None or hidden_dim is None or max_tokens_per_rank is None:
            raise ValueError(
                "num_experts, hidden_dim, and max_tokens_per_rank are required for LL mode."
            )

        self.group = group
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self.algorithm = algorithm

        # Initialize NCCL library wrapper
        self.nccl = NCCLLibrary()
        if not self.nccl.ep_available:
            raise RuntimeError(
                "NCCL EP extensions not available. "
                "Please rebuild NCCL with EP support."
            )

        # Get rank and device information
        self.device = torch.cuda.current_device()

        if group is None and 'OMPI_COMM_WORLD_RANK' in os.environ:
            self.rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
            self.world_size = int(os.environ['OMPI_COMM_WORLD_SIZE'])
        else:
            import torch.distributed as dist
            self.rank = dist.get_rank(group) if dist.is_initialized() else int(os.environ.get('RANK', 0))
            self.world_size = dist.get_world_size(group) if dist.is_initialized() else int(os.environ.get('WORLD_SIZE', 1))

        if self.num_dispatchers_ is None:
            self.num_dispatchers_ = self.world_size

        self.num_local_experts = self.num_experts // self.num_dispatchers_

        # Create NCCL communicator
        torch.cuda.set_device(self.device)
        self.nccl_comm = get_nccl_comm_from_group(group, self.nccl)

        # Dedicated communication stream
        self._comm_stream = torch.cuda.Stream()
        self._compute_stream = torch.cuda.current_stream()

        # Warmup: all-reduce to ensure communicator is initialized
        warmup_stream, warmup_stream_handle = self._compute_stream, self._compute_stream.cuda_stream
        warmup_data = torch.zeros(1, device=self.device, dtype=torch.float32)
        warmup_out = torch.empty_like(warmup_data)

        self.nccl.ncclAllReduce(
            warmup_data.data_ptr(),
            warmup_out.data_ptr(),
            warmup_data.numel(),
            ncclDataTypeEnum.from_torch(warmup_data.dtype),
            0,
            self.nccl_comm,
            warmup_stream_handle,
        )
        warmup_stream.synchronize()
        del warmup_data, warmup_out

        # Create MoE group
        if token_size_bytes is None:
            raise ValueError("token_size_bytes is required for LL mode.")
        group_config = ncclEpGroupConfig_t()
        group_config.version = 1
        group_config.algorithm = algorithm
        group_config.num_experts = self.num_experts
        group_config.max_tokens_per_rank = self.max_tokens_per_rank
        group_config.token_size_bytes = token_size_bytes
        group_config.rdma_buffer_size = rdma_buffer_size
        group_config.num_qp_per_rank = num_qp_per_rank
        group_config.num_channels = num_channels
        if use_pytorch_allocator:
            alloc_fn, free_fn = _get_pytorch_allocator_callbacks()
        else:
            alloc_fn, free_fn = None, None
        self.moe_group = self.nccl.ncclEpCreateGroup(
            self.nccl_comm,
            group_config,
            self._comm_stream.cuda_stream,
            alloc_fn=alloc_fn,
            free_fn=free_fn,
        )
        # Pre-allocate wrapper for handle creation
        self._handle_topk_wrapper = NDTensorWrapper(max_ndim=2)
        self._handle_config = None  # Reserved in nccl_ep; must be NULL
        self._recv_expert_counter_ptr = None
        if algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_HIGH_THROUGHPUT:
            # HT mode: pinned host memory for recv_expert_counter (expert counts
            # written during handle creation; device-backed alternative possible).
            self._recv_expert_counter_size = self.num_local_experts
            self._recv_expert_counter_host_ptr = self._cuda_host_alloc_mapped(self._recv_expert_counter_size * 4)
            self._recv_expert_counter_array = (ctypes.c_int * self._recv_expert_counter_size).from_address(
                self._recv_expert_counter_host_ptr
            )
            self._recv_expert_counter_wrapper = NDTensorWrapper(max_ndim=1)
            # Configure the wrapper manually for host-mapped memory
            self._recv_expert_counter_wrapper.nd_tensor.ndim = 1
            self._recv_expert_counter_wrapper._sizes[0] = self._recv_expert_counter_size
            self._recv_expert_counter_wrapper._strides[0] = 1
            self._recv_expert_counter_wrapper.nd_tensor.datatype = ncclDataTypeEnum.ncclInt32
            self._recv_expert_counter_wrapper.nd_tensor.data = self._recv_expert_counter_host_ptr
            self._recv_expert_counter_wrapper.nd_tensor.tag = ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST
            self._recv_expert_counter_wrapper.nd_tensor.flags = 0
            self._recv_expert_counter_ptr = self._recv_expert_counter_wrapper.nd_tensor

        # Pre-allocate wrappers and pointer arrays for dispatch
        # LL: (1 input, 1 output, 1 local)(max_dim=2, max_dim=3, max_dim=1)
        # HT: (3 inputs, 3 outputs, 0 local)(max_dim=2)
        self._dispatch_in_wrappers = [NDTensorWrapper(max_ndim=2) for _ in range(3)]
        self._dispatch_out_wrappers = [NDTensorWrapper(max_ndim=3) for _ in range(3)]
        self._dispatch_local_wrappers = [NDTensorWrapper(max_ndim=1)]
        self._dispatch_in_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 3)()
        self._dispatch_out_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 3)()
        self._dispatch_local_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 1)()
        self._dispatch_config = ncclEpDispatchConfig_t()
        self._dispatch_config.round_scales = 0
        if algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY:
            self.dispatch_recv_x_tensors = [None, None]
            self.dispatch_tokens_per_local_expert = [None, None]
            self._dispatch_buffer_idx = 0

        # Pre-allocate wrappers and pointer arrays for combine
        # LL: (1 input, 1 output, 1 local)(max_dim=3, max_dim=2, max_dim=2)
        # HT: (2 inputs, 2 outputs, 0 local)(max_dim=3, max_dim=2)
        self._combine_in_wrappers = [NDTensorWrapper(max_ndim=3) for _ in range(2)]
        self._combine_out_wrappers = [NDTensorWrapper(max_ndim=2) for _ in range(2)]
        self._combine_local_wrappers = [NDTensorWrapper(max_ndim=2)]
        self._combine_in_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 2)()
        self._combine_out_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 2)()
        self._combine_local_ptrs = (ctypes.POINTER(ncclNDTensor_t) * 1)()

    @staticmethod
    def _cuda_host_alloc_mapped(size_bytes: int) -> int:
        """Allocate pinned host memory with cudaHostAlloc (mapped for device access)."""
        cuda_lib_name = ctypes.util.find_library('cudart')
        if cuda_lib_name is None:
            for lib_name in ['libcudart.so', 'libcudart.so.12', 'libcudart.so.11']:
                try:
                    cudart = ctypes.CDLL(lib_name)
                    break
                except OSError:
                    continue
            else:
                raise RuntimeError("Could not find CUDA runtime library (libcudart.so)")
        else:
            cudart = ctypes.CDLL(cuda_lib_name)
        ptr = ctypes.c_void_p()
        result = cudart.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(size_bytes), ctypes.c_uint(2))
        if result != 0:
            raise RuntimeError(f"cudaHostAlloc failed with error {result}")
        return ptr.value

    @staticmethod
    def _cuda_free_host(ptr: int):
        """Free pinned host memory allocated with cudaHostAlloc."""
        cuda_lib_name = ctypes.util.find_library('cudart')
        if cuda_lib_name is None:
            for lib_name in ['libcudart.so', 'libcudart.so.12', 'libcudart.so.11']:
                try:
                    cudart = ctypes.CDLL(lib_name)
                    break
                except OSError:
                    continue
            else:
                return
        else:
            cudart = ctypes.CDLL(cuda_lib_name)
        cudart.cudaFreeHost(ctypes.c_void_p(ptr))

    def __del__(self):
        """Cleanup NCCL EP resources."""
        try:
            # Clean up LL mode double-buffered tensors
            if hasattr(self, 'dispatch_recv_x_tensors'):
                for i in range(len(self.dispatch_recv_x_tensors)):
                    self.dispatch_recv_x_tensors[i] = None
            if hasattr(self, 'dispatch_tokens_per_local_expert'):
                for i in range(len(self.dispatch_tokens_per_local_expert)):
                    self.dispatch_tokens_per_local_expert[i] = None

            # Clean up HT mode recv_expert_counter host memory
            if hasattr(self, '_recv_expert_counter_host_ptr') and self._recv_expert_counter_host_ptr:
                self._cuda_free_host(self._recv_expert_counter_host_ptr)
                self._recv_expert_counter_host_ptr = None

            # Destroy MoE group (must happen before tensors are freed)
            if hasattr(self, 'moe_group') and self.moe_group:
                self.nccl.ncclEpGroupDestroy(self.moe_group, self._compute_stream.cuda_stream)
                self.moe_group = None
        except Exception:
            pass  # Best effort cleanup

    def dispatch(
        self,
        x: Union[torch.Tensor, Any],
        topk_idx: Optional[Union[torch.Tensor, Any]] = None,
        topk_weights: Optional[Union[torch.Tensor, Any]] = None,
        use_fp8: bool = False,
        handle: Optional[object] = None,
    ):
        """Dispatch tokens to experts using NCCL EP.

        Args:
            x: Input token tensor shaped [num_tokens, hidden]
            topk_idx: Expert indices per token shaped [num_tokens, top_k]
            topk_weights: Routing weights per token (HT mode only)
            use_fp8: Whether the input dispatch uses FP8 mode
            handle: Existing handle for cached mode (not supported yet)

        Returns:
            Tuple of (recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_hook,
                      num_tokens_per_local_expert)
        """
        cache_mode = handle is not None
        assert cache_mode is False, "cache mode is not supported for now"

        torch.cuda.set_device(self.device)

        # Argument check
        if self.algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY:
            assert topk_idx is not None, "topk_idx is required for LL dispatch"
            assert isinstance(x, torch.Tensor), "x must be a torch.Tensor for LL dispatch"
            assert isinstance(topk_idx, torch.Tensor), "topk_idx must be a torch.Tensor for LL dispatch"
            assert topk_weights is None, "LL dispatch does not accept topk_weights"
            assert handle is None, "LL dispatch does not accept handle"

        # All operations run on compute stream
        actual_stream = self._compute_stream

        # Create handle
        handle_config = self._handle_config

        self._handle_topk_wrapper.configure(
            topk_idx,
            tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_IDX,
        )

        local_tensors = None
        if (self.algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_HIGH_THROUGHPUT and
                self.max_tokens_per_rank == 0 and
                self._recv_expert_counter_ptr is not None):
            local_tensors = [self._recv_expert_counter_ptr]

        moe_handle = self.nccl.ncclEpCreateHandle(
            self.moe_group,
            self._handle_topk_wrapper.nd_tensor,
            handle_config,
            actual_stream.cuda_stream,
            local_tensors=local_tensors,
            use_fp8=bool(use_fp8),
        )

        if self.algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY:
            # Lazy initialization of the output and local tensors (LL only)
            # Buffer reuse: double buffer (round-robin), n = 2
            batch_idx = self._dispatch_buffer_idx
            self._dispatch_buffer_idx = (
                batch_idx + 1
            ) % len(self.dispatch_recv_x_tensors)

            hidden_size = x.size(1)
            expected_out_shape = (
                self.num_local_experts,
                self.num_dispatchers_ * self.max_tokens_per_rank,
                hidden_size,
            )

            recv_x = self.dispatch_recv_x_tensors[batch_idx]
            if (recv_x is None or recv_x.shape != expected_out_shape or
                    recv_x.dtype != x.dtype or recv_x.device != x.device):
                recv_x = torch.empty(
                    expected_out_shape,
                    dtype=x.dtype,
                    device=x.device,
                )
                self.dispatch_recv_x_tensors[batch_idx] = recv_x

            num_token_per_local_expert = self.dispatch_tokens_per_local_expert[batch_idx]
            if (num_token_per_local_expert is None or num_token_per_local_expert.shape != (self.num_local_experts,) or
                    num_token_per_local_expert.device != x.device):
                num_token_per_local_expert = torch.empty(
                    self.num_local_experts,
                    dtype=torch.int32,
                    device=x.device,
                )
                self.dispatch_tokens_per_local_expert[batch_idx] = num_token_per_local_expert

            # LL mode: configure input, output, and local tensors
            self._dispatch_in_wrappers[0].configure(x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._dispatch_in_ptrs[0] = self._dispatch_in_wrappers[0].get_pointer()

            self._dispatch_out_wrappers[0].configure(recv_x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._dispatch_out_ptrs[0] = self._dispatch_out_wrappers[0].get_pointer()

            self._dispatch_local_wrappers[0].configure(
                num_token_per_local_expert,
                tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
            )
            self._dispatch_local_ptrs[0] = self._dispatch_local_wrappers[0].get_pointer()

            self.nccl.ncclEpDispatch(
                moe_handle,
                self._dispatch_in_ptrs, 1,
                self._dispatch_out_ptrs, 1,
                self._dispatch_local_ptrs, 1,
                1,
                self._dispatch_config,
                actual_stream.cuda_stream,
            )

            recv_topk_idx = None
            recv_topk_weights = None
        else:
            # HT mode: configure input, output, and local tensors
            num_tokens = topk_idx.shape[0]
            top_k = topk_idx.shape[1]

            # Number of receive tokens from handle creation (HT with max_tokens_per_rank=0)
            if self.max_tokens_per_rank == 0:
                num_recv_tokens = self.nccl.ncclEpHandleGetNumRecvTokens(moe_handle)
            else:
                num_recv_tokens = self.max_tokens_per_rank * self.num_dispatchers_

            # Sync so expert counts written by backend are visible in host-mapped memory
            actual_stream.synchronize()
            num_token_per_local_expert = torch.tensor(
                list(self._recv_expert_counter_array),
                dtype=torch.int32,
                device=x.device,
            )
            
            self._dispatch_in_wrappers[0].configure(x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._dispatch_in_ptrs[0] = self._dispatch_in_wrappers[0].get_pointer()

            self._dispatch_in_wrappers[1].configure(topk_weights, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_WEIGHTS)
            self._dispatch_in_ptrs[1] = self._dispatch_in_wrappers[1].get_pointer()
            
            self._dispatch_in_wrappers[2].configure(topk_idx, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_IDX)
            self._dispatch_in_ptrs[2] = self._dispatch_in_wrappers[2].get_pointer()

            recv_x = torch.empty((num_recv_tokens, x.shape[1]), dtype=x.dtype, device=x.device)
            self._dispatch_out_wrappers[0].configure(recv_x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._dispatch_out_ptrs[0] = self._dispatch_out_wrappers[0].get_pointer()
        
            recv_topk_weights = torch.empty((num_recv_tokens, top_k), dtype=topk_weights.dtype, device=topk_weights.device)
            self._dispatch_out_wrappers[1].configure(recv_topk_weights, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_WEIGHTS)
            self._dispatch_out_ptrs[1] = self._dispatch_out_wrappers[1].get_pointer()

            recv_topk_idx = torch.empty((num_recv_tokens, top_k), dtype=topk_idx.dtype, device=topk_idx.device)
            self._dispatch_out_wrappers[2].configure(recv_topk_idx, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_IDX)
            self._dispatch_out_ptrs[2] = self._dispatch_out_wrappers[2].get_pointer()

            self.nccl.ncclEpDispatch(
                moe_handle,
                self._dispatch_in_ptrs, 3,
                self._dispatch_out_ptrs, 3,
                None, 0,  # No local tensors in HT mode
                0,  # send_only = False
                self._dispatch_config,
                actual_stream.cuda_stream
            )

        # Dispatch hook: call to signal async completion
        dispatch_hook = lambda: self.nccl.ncclEpComplete(moe_handle, None, actual_stream.cuda_stream)

        return (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            moe_handle,
            dispatch_hook,
            num_token_per_local_expert,
        )

    def combine(
        self,
        x: torch.Tensor,
        handle: object,
        topk_weights: torch.Tensor = None,
        recv_x: Optional[torch.Tensor] = None,
        recv_topk_weights: Optional[torch.Tensor] = None,
    ):
        """Combine expert outputs using NCCL EP.

        Args:
            x: Input token tensor (fused_expert_output)
            handle: NCCL EP handle from dispatch
            topk_weights: Optional routing weights [num_recv_tokens, top_k]
            recv_x: Buffer to store the combined output
            recv_topk_weights: Buffer to store the combined topk weights (HT only)

        Returns:
            Tuple of (recv_x, recv_topk_weights, combine_hook)
        """
        torch.cuda.set_device(self.device)

        # Argument check for HT mode
        if self.algorithm != ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY:
            if topk_weights is not None:
                assert recv_topk_weights is not None, "recv_topk_weights is required for HT combine"
            else:
                assert recv_topk_weights is None, "recv_topk_weights is not required when topk_weights is None"

        # All operations run on compute stream
        actual_stream = self._compute_stream

        # Configure input, output, and local tensors
        if self.algorithm == ncclEpAlgorithm_t.NCCL_EP_ALGO_LOW_LATENCY:
            self._combine_in_wrappers[0].configure(x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._combine_in_ptrs[0] = self._combine_in_wrappers[0].get_pointer()

            self._combine_out_wrappers[0].configure(recv_x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._combine_out_ptrs[0] = self._combine_out_wrappers[0].get_pointer()

            local_ptrs = None
            num_locals = 0
            if topk_weights is not None:
                self._combine_local_wrappers[0].configure(topk_weights, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_WEIGHTS)
                self._combine_local_ptrs[0] = self._combine_local_wrappers[0].get_pointer()
                num_locals = 1
                local_ptrs = self._combine_local_ptrs

            self.nccl.ncclEpCombine(
                handle,
                self._combine_in_ptrs, 1,
                self._combine_out_ptrs, 1,
                local_ptrs, num_locals,
                1,  # Always async
                None,  # combine config is always None
                actual_stream.cuda_stream,
            )
        else:
            self._combine_in_wrappers[0].configure(x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._combine_in_ptrs[0] = self._combine_in_wrappers[0].get_pointer()
            num_inputs = 1

            # Build output tensor list
            self._combine_out_wrappers[0].configure(recv_x, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOKENS)
            self._combine_out_ptrs[0] = self._combine_out_wrappers[0].get_pointer()
            num_outputs = 1

            if topk_weights is not None:
                # Input weights
                self._combine_in_wrappers[num_inputs].configure(topk_weights, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_WEIGHTS)
                self._combine_in_ptrs[num_inputs] = self._combine_in_wrappers[num_inputs].get_pointer()
                num_inputs += 1

                # Output combined weights tensor - shape [original_num_tokens, top_k]
                self._combine_out_wrappers[num_outputs].configure(recv_topk_weights, tag=ncclEpTensorTag_t.NCCL_EP_TENSOR_TAG_TOPK_WEIGHTS)
                self._combine_out_ptrs[num_outputs] = self._combine_out_wrappers[num_outputs].get_pointer()
                num_outputs += 1

            # Execute combine (no local tensors in HT; weights are input/output)
            self.nccl.ncclEpCombine(
                handle,
                self._combine_in_ptrs, num_inputs,
                self._combine_out_ptrs, num_outputs,
                None, 0,
                0,
                None,
                actual_stream.cuda_stream
            )

        def combine_hook():
            self.nccl.ncclEpComplete(handle, None, actual_stream.cuda_stream)
            self.nccl.ncclEpHandleDestroy(handle)

        return (recv_x, recv_topk_weights, combine_hook)

    def destroy_handle(self, handle):
        """Destroy a handle."""
        if handle is None:
            return
        self.nccl.ncclEpHandleDestroy(handle)



