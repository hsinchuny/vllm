# vLLM with NCCL EP

NCCL EP integration for vLLM: Expert Parallel (EP) backend for MoE using the NCCL EP API for token dispatch and combine (routing and expert reduction).

---

## Release notes

**Version:** Based on vLLM 0.10.2rc2, with modifications to support the **NCCL-EP API**.

### Supported today

- **Status:** Beta.
- **Scope:** MoE token dispatch/combine (intranode and internode) via the NCCL EP API.
- **Integration:** vLLM backend via `VLLM_ALL2ALL_BACKEND` (`nccl_low_latency`).
- **Algorithm:** NCCL EP LOW_LATENCY only (HIGH_THROUGHPUT is not yet supported).
- **Precision:** BF16/FP16.

### Limitations and known issues

- **Sync mode only.** CUDA graph capture is not yet supported; use `--enforce-eager`.
- **HT backend:** HIGH_THROUGHPUT backend is currently not supported.
- **FP8 dispatch:** Not supported.
- **NCCL EP:** For further limitations and supported platforms, see the NCCL EP (nccl-moe) repository documentation.

---

## How to run

### Prerequisites: NCCL EP build and environment

Use an NCCL build with MoE extensions (e.g. NCCL 2.29.x / nccl-moe). Ensure the process and PyTorch load this build:

```bash
export NCCL_HOME=/path/to/nccl-moe/build
export LD_LIBRARY_PATH=$NCCL_HOME/lib:$LD_LIBRARY_PATH
```


**Required environment:**

```bash
export VLLM_ALL2ALL_BACKEND=nccl_low_latency
```

**Minimal launch args:**

```bash
vllm serve <MODEL> \
    --tensor-parallel-size <TP> \
    --enable-expert-parallel \
    --data-parallel-size <DP> \
    --enforce-eager \
    --port 8000
```

Example:

```bash
VLLM_ALL2ALL_BACKEND=nccl_low_latency \
vllm serve Qwen/Qwen3-30B-A3B \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --data-parallel-size 2 \
    --gpu-memory-utilization 0.85 \
    --enforce-eager \
    --port 8000
```

Optional tuning:

- `VLLM_USE_DEEP_GEMM=1` — use DeepGEMM if installed (can improve performance).
- `HF_HUB_OFFLINE=1` — use local Hugging Face cache only.

---
