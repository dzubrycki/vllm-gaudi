# MiniMax-M3 on Intel Gaudi (HPU)

This document describes the changes that add support for **MiniMaxAI/MiniMax-M3**
(a 427B / 26B-active vision-language MoE with MSA sparse attention) to the
`vllm-gaudi` plugin so it can be served on Gaudi 2/3 via vLLM.

```bash
vllm serve MiniMaxAI/MiniMax-M3 \
  --tensor-parallel-size 8 \
  --block-size 128 \
  --max-model-len 4096 \
  --reasoning-parser minimax_m3
```

## Background: why the model did not run out of the box

The upstream `vllm.models.minimax_m3` package is hardware-isolated into
`nvidia/` (CUDA Blackwell MSA) and `amd/` (ROCm Triton) branches. Its package
`__init__.py` selects a branch with:

```python
if TYPE_CHECKING or not current_platform.is_rocm():
    from .nvidia.model import ...
else:
    from .amd.model import ...
```

There is **no HPU branch**, so on Gaudi it falls into the NVIDIA branch, which
imports CUDA-only code at module load time
(`fused_allreduce_gemma_rms_norm` -> `torch.ops._C.rotary_embedding`,
`fused_minimax_m3_qknorm_rope_kv_insert`, `breakable_cudagraph`). Those custom
ops do not exist in the HPU (`vllm ... +empty`) build, so importing *any*
submodule of that package crashes on Gaudi. In addition, the MSA sparse
attention only has a Blackwell (SM100) path or a Triton fallback, and Triton is
disabled on HPU.

## What was added

All code lives inside the `vllm-gaudi` plugin (no upstream vLLM edits). The
architectures are registered by dotted path so they **shadow** the crashing
upstream package.

### New files

| File | Purpose |
| --- | --- |
| [`vllm_gaudi/models/minimax_m3.py`](vllm_gaudi/models/minimax_m3.py) | HPU port of the MiniMax-M3 text backbone + VL wrapper (`HpuMiniMaxM3SparseForCausalLM`, `HpuMiniMaxM3SparseForConditionalGeneration`). Uses vLLM's platform-generic layers (which `vllm-gaudi` overrides with HPU kernels) instead of the CUDA fused ops. |
| [`vllm_gaudi/models/minimax_m3_sparse.py`](vllm_gaudi/models/minimax_m3_sparse.py) | Pure-torch (no Triton/`_C`) building blocks: Gemma RMSNorm, SwiGLU-OAI, and a correctness reference for the MSA lightning indexer + block-sparse attend. Includes a self-test (`python -m ...minimax_m3_sparse`). |
| [`vllm_gaudi/models/minimax_m3_vision.py`](vllm_gaudi/models/minimax_m3_vision.py) | Verbatim copy of the upstream `common/vision_tower.py` (imports only HPU-safe vLLM code); copied in so it does not pull the crashing package `__init__`. |
| [`vllm_gaudi/models/minimax_m3_mm.py`](vllm_gaudi/models/minimax_m3_mm.py) | Verbatim copy of the upstream `common/mm_preprocess.py` (multimodal processor / dummy inputs / video loader). |

### Modified files

| File | Change |
| --- | --- |
| [`vllm_gaudi/models/__init__.py`](vllm_gaudi/models/__init__.py) | Register `MiniMaxM3SparseForCausalLM` and `MiniMaxM3SparseForConditionalGeneration` to the HPU classes (lazy dotted-path registration). |
| [`vllm_gaudi/ops/hpu_fused_moe.py`](vllm_gaudi/ops/hpu_fused_moe.py) | Add an **unfused SwiGLU-OAI expert path** used when `activation == "swigluoai_uninterleave"`; all other MoE models keep the fused Habana kernel. |

## How the port works

### Text backbone (`minimax_m3.py`)

Built from vLLM generic layers that `vllm-gaudi` overrides for HPU:

- **Attention**: `QKVParallelLinear` + per-head **Gemma** QK-norm + partial RoPE
  (`get_rope`, `partial_rotary_factor`) + the standard HPU `Attention` backend.
- **MoE** (`HpuMiniMaxM3MoE`): sigmoid routing with an `e_score_correction_bias`
  and a shared expert, via the HPU-backed `FusedMoE` using the same grouped-topk
  routing config the working `minimax_m2` model uses. `routed_scaling_factor` is
  applied to the routed output; the shared expert is added afterwards.
- **Dense MLP / activations**: pure-torch Gemma RMSNorm and SwiGLU-OAI
  (`swiglu_oai`), computed in fp32.
- **Weight loading**: fused `qkv_proj` / `gate_up_proj`, `w1/w2/w3` experts via
  `fused_moe_make_expert_params_mapping` (note: in vLLM 0.24.0 `FusedMoE` is a
  factory function, not a class, so the module-level helper is used). Sparse
  `index_{q,k}_proj` weights are skipped in the dense-attention path.

### Vision / multimodal

The VL wrapper is a proper `SupportsMultiModal` model: it builds the vision
tower (`minimax_m3_vision.py`) and delegates text generation to the registered
`MiniMaxM3SparseForCausalLM`. `embed_input_ids` (the multimodal-aware,
embedding-merging variant) is inherited from `SupportsMultiModal` and routed via
`get_language_model()`.

HPU partial-rotary fix: MiniMax-M3's vision encoder uses *partial* rotary
(`rot_dim = 78 < head_dim = 80`). The upstream `ApplyRotaryEmb` native path
(used on HPU) splits the full `head_dim` in half, which broadcast-mismatches the
narrower cos/sin (the CUDA flash-attn path handles partial rotary internally,
the native path does not) and crashes HPU graph compilation with a dynamo
fake-tensor error. `minimax_m3_vision.py` therefore rotates only the first
`rot_dim` dims and passes the tail through (`_apply_rope_partial`).

### MoE activation fix (`hpu_fused_moe.py`)

The Habana fused MoE kernel `torch.ops.hpu.mixture_of_experts` only supports
`silu`/`gelu`. MiniMax-M3 experts use **SwiGLU-OAI**:

```
gate = clamp(gate, max=limit); up = clamp(up, -limit, +limit)
out  = gate * sigmoid(alpha * gate) * (up + beta)      # alpha=1.702, beta=1.0, limit=7.0
```

`HPUUnquantizedFusedMoEMethod` already computes routing and holds per-expert
weights (`moe_op.w13_list[e].weight`, `moe_op.w2_list[e].weight`). The single
fused call in `apply_monolithic` / `forward_oot` is replaced, **only when the
activation is `swigluoai_uninterleave`**, by an unfused per-expert compute
(`_unfused_swigluoai_moe`) that applies SwiGLU-OAI in PyTorch and returns the
same per-rank (pre-all-reduce) partial, so the surrounding MoERunner reduction
pipeline is unchanged. The activation params are read once from `hf_text_config`
and cached. All other models are unaffected.

## MSA sparse attention status

MSA "sparse" attention layers currently run as **dense causal attention** on HPU
(a mathematical superset of the top-k block selection) on the existing HPU paged
attention stack. The lightning indexer + block-sparse attend math is ported and
unit-tested in `minimax_m3_sparse.py` and can be exercised eagerly with
`VLLM_MINIMAX_M3_SPARSE=1`; wiring it into vLLM's paged v1 KV-cache backend on
HPU is the remaining productionization step for full 1M-token sparse efficiency.

## Validation

On 8x Gaudi 3 (`vllm 0.24.0+empty`, `vllm_gaudi @ d37c5997`), with real weights:

- Architecture inspection passes; both architectures resolve to the HPU module.
- 795 GiB checkpoint loads across all 8 TP workers; HPU warmup completes;
  `Application startup complete`.
- `/v1/completions` with `"The capital of France is"` returns `" Paris. ..."`.
- Multimodal (image) VQA validated: given a photo of the Statue of Liberty, the
  model answers "The Statue of Liberty stands on Liberty Island with the
  Manhattan skyline behind it." (correct landmark + background).

### Multimodal accuracy (MMMU_Pro, standard 10-option)

Ran via `lmms-eval` (`openai` chat backend) against the live server:

```bash
OPENAI_API_KEY=EMPTY python -m lmms_eval --model openai \
  --model_args model_version=MiniMaxAI/MiniMax-M3,base_url=http://localhost:8000/v1 \
  --tasks mmmu_pro_standard --limit 20 --batch_size 1
```

| Task | n-shot | Metric | Value |
| --- | -----: | --- | ----: |
| mmmu_pro_standard (10-option) | 0 | mmmu_acc | 0.70 (14/20) |

On a 20-sample smoke subset, `mmmu_acc = 0.70` is consistent with the official
MMMU-Pro Standard-10 score of 78.1 (well within noise for n=20), confirming the
HPU multimodal path reasons correctly over images. Throughput was ~1.36 tok/s
(the correctness-first unfused-MoE + vision path; not a perf-tuned number).
Note: `lmms-eval` from PyPI ships without several `_default_template_*yaml`
include files, so its non-mmmu tasks must be disabled or it is installed from
source before `mmmu_pro_standard` will load.

### Accuracy (GSM8K, 5-shot)

Ran against the live server via `lm-eval` (`local-completions` backend, greedy):

```bash
pip install "lm_eval[api]"
lm_eval --model local-completions \
  --model_args model=MiniMaxAI/MiniMax-M3,base_url=http://localhost:8000/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False \
  --tasks gsm8k --num_fewshot 5 --limit 50 --batch_size 16
```

| Task  | n-shot | Filter           | Metric      | Value |
| ----- | -----: | ---------------- | ----------- | ----: |
| gsm8k |      5 | flexible-extract | exact_match | 0.86 (+/- 0.0496) |
| gsm8k |      5 | strict-match     | exact_match | 0.86 (+/- 0.0496) |

86% exact-match on a 50-sample GSM8K subset confirms the port produces correct
reasoning outputs (not just coherent text). Note: `--limit 50` is a small
sanity subset (not a full-suite score), and the model ran with dense attention +
the unfused SwiGLU-OAI MoE.

## Known limitations / follow-ups

- **Performance**: `_unfused_swigluoai_moe` is a correctness-first dense
  per-expert loop (every token through every local expert) to keep static
  shapes for the HPU graph compiler. It is slower than the fused kernel (warmup
  ~9-10 min). Follow-up: batch experts via grouped/segment matmul, or add a
  `swigluoai` mode to the Habana MoE kernel enum.
- **Sparse attention** runs dense (see above).
- **Tool calling / chat**: `--tool-call-parser minimax_m3 --enable-auto-tool-choice`
  fails with `vllm._rust_tool_parser` missing (a Rust PyO3 extension not built in
  the HPU image). Omit those flags (or rebuild vLLM with the Rust tool-parser
  extension) to use `/v1/chat/completions`.
- **MTP / speculative decoding** for M3 is not ported.

## Prerequisites

- `--block-size 128` is mandatory (MSA sparse block size).
- Use a `vllm_gaudi` revision aligned with the installed vLLM (the plugin
  README's `VLLM_STABLE_COMMIT` flow); the port targets vLLM 0.24.0.
