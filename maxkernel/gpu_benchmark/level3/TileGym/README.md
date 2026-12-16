# TileGym Benchmark Suite (Level 3 — 14 Complex LLM Ops)

14 complex LLM GPU operators curated from [NVIDIA/TileGym](https://github.com/NVIDIA/TileGym) at pinned commit `81b3b24dbd19b7fe95f5b455acfcc3b4ef68ec63` (2026-11-18, `tilegym` v1.7.0), combining verbatim **cuTile Python** (`cuda.tile`) and **CUDA Tile C++** (`tilecpp`, `.cuh` + `.py`) kernel sources with independently packaged, CPU-verified pure-PyTorch reference implementations for GPU-to-Pallas TPU conversion and optimization benchmarking.

## Overview & Selection Rationale

TileGym ships 81+ cuTile Python kernels (and 27 CUDA Tile C++ `tilecpp` kernels) spanning core operators (`src/tilegym/ops/`) and ports of four external kernel libraries (`src/tilegym/suites/{fla,flashinfer,liger,unsloth}/`). Starting from an initial 18-op Level 3 candidate list, each op was audited against TileGym source code, test oracles, dtype compatibility with TPU/Pallas (`bfloat16`/`float32`), and backward-pass coverage:

| Change | Ops | Rationale |
| --- | --- | --- |
| **Kept as-is (9)** | `mla`, `gemma_attention`, `mamba2`, `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`, `moe_actgrad_bwd`, `fused_linear_cross_entropy` (Liger copy), `linear_gluact_linear`, `fused_add_rms_norm` | Distinct algorithmic patterns with verified pure-PyTorch test oracles in TileGym. For `fused_linear_cross_entropy`, the registered `suites/liger` training copy (forward + backward) was selected over the forward-only `ops/cutile/experimental` copy. |
| **Merged duplicates (2)** | `mla_decoding` (+ `mla_decoding_split_kv`), `moe` (+ `moe_align_block`) | `mla_decoding_split_kv` computes the identical mathematical function as `mla_decoding` using a GPU SM-count split-K decomposition + `splitk_reduce`; keeping it as an alternate GPU source inside `mla_decoding/` avoids double-counting while still testing whether a converter collapses GPU-only work splits. `moe_align_block` is an integer token-sorting pre-pass invoked inside `moe_interface.py` (`fused_experts_impl`) with no standalone test; folding it into `moe/` yields one end-to-end MoE benchmark. |
| **Dropped & swapped in (3)** | `fmha` (replaces `fmha_prefill_bsr`), `linear_attention_gdn_chunk` (replaces `linear_attention_deltanet_chunk`), `grouped_gemm` (replaces `group_gemm`) | `fmha_prefill_bsr` uses cuDNN on GPU as its active test oracle (skipping checks when cuDNN is absent); `fmha` (`ops/cutile/attention.py` + `ops/tilecpp/attention.{cuh,py}`) provides the baseline FlashAttention control and adds attention backward coverage. `linear_attention_deltanet_chunk` is an unregistered internal helper with no standalone test and no backward numerical check; `suites/fla/cutile/linear_attention_gdn_chunk.py` is a registered op with a full tested backward. `ops/cutile/group_gemm.py` is a forward-only list of dense GEMMs; `suites/unsloth/cutile/grouped_gemm.py` is a true ragged MoE grouped GEMM with forward + `dX` + `dW` backward kernels and adds `suites/unsloth` coverage. |
| **Dropped (2)** | `fp8_quantization_matmul`, `grpo_loss` | `fp8_quantization_matmul` operates on `float8_e4m3fn` with a `0.9` test tolerance (`float8_e4m3fn` matmul is not native on TPU v5e/v5p/v6e). `grpo_loss` has a 22-argument, 8-variant specification and no numerical gradient check in TileGym (`test_op_backward` only asserts `grad is not None`). |

### Suite Composition

- **14 operators across 4 categories:**
  - **Attention & MLA (4):** `mla`, `mla_decoding` (with `mla_decoding_split_kv`), `gemma_attention`, `fmha`
  - **Linear Attention / SSM (4):** `mamba2`, `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`, `linear_attention_gdn_chunk`
  - **MoE & Grouped GEMM (3):** `moe` (with `moe_align_block` + `silu_and_mul`), `moe_actgrad_bwd`, `grouped_gemm`
  - **Fused MLP / Loss / Norm (3):** `fused_linear_cross_entropy`, `linear_gluact_linear`, `fused_add_rms_norm`
- **Training vs. Inference balance — 7 / 14 (50%) training:**
  - **6 `both` (forward + backward):** `fmha`, `mamba2`, `linear_attention_gdn_chunk`, `grouped_gemm`, `fused_linear_cross_entropy`, `fused_add_rms_norm`
  - **1 `backward` (pure backward kernel):** `moe_actgrad_bwd`
  - **7 `forward` (inference-only):** `mla`, `mla_decoding`, `gemma_attention`, `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`, `moe`, `linear_gluact_linear`
- **GPU dialect coverage:**
  - **cuTile Python (`cuda.tile`):** 14 / 14 ops
  - **CUDA Tile C++ (`tilecpp` `.cuh` + `.py`):** 7 / 14 ops (`mla`, `mla_decoding`, `gemma_attention`, `fmha`, `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`, `moe`)
  - **Triton:** 0 / 14 ops (TileGym ships Triton kernels for only 5 simpler ops — `attention_variant`, `dropout`, `layer_norm_legacy`, `rms_norm`, `rope` — none of which is in this Level 3 set)
- **TileGym namespace coverage:** `tilegym.ops` (10), `tilegym.suites.liger` (2), `tilegym.suites.fla` (1), `tilegym.suites.unsloth` (1).

## Operator Summary

| # | Op Name | Category | Dialects | Direction | TileGym Namespace | Upstream Origin / License | TileGym Test Tolerances (bf16/fp16) |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | `mla` | Attention & MLA | cuTile, tilecpp | forward | `ops` | DeepSeek-V2 MLA / MIT | `atol=1e-2, rtol=1e-2` (bf16) |
| 2 | `mla_decoding` | Attention & MLA | cuTile, tilecpp | forward | `ops` | DeepSeek-V2 MLA decode (+ split-KV) / MIT | `atol=1e-2, rtol=1e-2` (fp16); `2e-2` (bf16) |
| 3 | `gemma_attention` | Attention & MLA | cuTile, tilecpp | forward | `ops` | Gemma 3 soft-cap + sliding-window attn / MIT | `atol=1e-2, rtol=1e-2` |
| 4 | `fmha` | Attention & MLA | cuTile, tilecpp | **both** | `ops` | FlashAttention fwd + bwd / MIT | fwd/bwd `atol=5e-2, rtol=1e-2` (LLM perf `1e-2/1e-2`) |
| 5 | `mamba2` | Linear Attention / SSM | cuTile | **both** | `ops` | Mamba-2 SSD chunked scan / MIT | fwd `out 2e-2`, `state 1e-2`; bwd `1e-2` to `8e-2` (`ddt`) |
| 6 | `chunk_gated_delta_rule` | Linear Attention / SSM | cuTile, tilecpp | forward | `ops` | Qwen3.5 / HF Gated DeltaNet prefill / MIT | `atol=2e-3, rtol=5e-3` (bf16) |
| 7 | `recurrent_gated_delta_rule` | Linear Attention / SSM | cuTile, tilecpp | forward | `ops` | Qwen3.5 / HF Gated DeltaNet decode / MIT | `atol=2e-3, rtol=5e-3` (bf16); `1e-4/1e-3` (fp32) |
| 8 | `linear_attention_gdn_chunk` | Linear Attention / SSM | cuTile | **both** | `suites.fla` | flash-linear-attention GDN / MIT | `rms_ratio < 2e-2` fwd (`< 1e-2` large K/V), `< 5e-2` bwd |
| 9 | `moe` | MoE & Grouped GEMM | cuTile, tilecpp | forward | `ops` | vLLM fused MoE + align-block + SiLU*mul / MIT | `atol=1e-1, rtol=1e-1` (bf16); `5e-2` (fp16) |
| 10 | `moe_actgrad_bwd` | MoE & Grouped GEMM | cuTile | **backward** | `ops` | SonicMoE down-proj act-grad bwd / MIT | `atol=1e-2, rtol=1e-2` (bf16) |
| 11 | `grouped_gemm` | MoE & Grouped GEMM | cuTile | **both** | `suites.unsloth` | Unsloth ragged grouped GEMM (fwd + dX + dW) / MIT (Apache-2.0 upstream) | `atol=5e-2, rtol=5e-2` (bf16); `1e-2` (fp16); `1e-5` (fp32) |
| 12 | `fused_linear_cross_entropy` | Fused MLP / Loss / Norm | cuTile | **both** | `suites.liger` | Liger-Kernel chunked linear + CE / MIT (BSD-2-Clause upstream) | fwd `1e-2` (half), `5e-3` (fp32); bwd `2e-2` (chunked), `1e-1` (single-pass) |
| 13 | `linear_gluact_linear` | Fused MLP / Loss / Norm | cuTile | forward | `ops` | OLMo 3 fused gated MLP / MIT | `rtol=3e-3, atol=1e-5` (fp32); `5e-3/1e-3` (fp16) |
| 14 | `fused_add_rms_norm` | Fused MLP / Loss / Norm | cuTile | **both** | `suites.liger` | Liger-Kernel residual add + RMSNorm / MIT (BSD-2-Clause upstream) | fwd `1e-2` (half), `5e-3` (fp32); bwd `1e-1` |

> **Per-op tolerances:** TileGym's own test tolerances vary substantially across ops (from `1e-5` to `1e-1`, plus `rms_ratio` for `linear_attention_gdn_chunk` and per-gradient tolerances up to `8e-2` for `mamba2`). Evaluation harnesses should consult each op's `tilegym_test_tolerances` field in `metadata.json` rather than enforcing a single flat threshold.

## Directory Layout (69 files)

```text
maxkernel/gpu_benchmark/level3/TileGym/
├── README.md
├── metadata.json
├── pytorch_references/
│   └── <op_name>_ref.py              # 14 standalone CPU-verified pure-PyTorch references
└── <op_name>/                        # 14 GPU kernel directories (53 verbatim TileGym files)
    ├── <kernel>.py                   # Verbatim cuTile Python kernel + local sibling helpers
    └── tilecpp/                      # Present for 7 dual-dialect ops
        ├── <kernel>.cuh              # Verbatim CUDA Tile C++ (__tile_global__) device kernel
        └── <kernel>.py               # Verbatim tilecpp Python compile/launch wrapper
```

### Design & Isolation Notes

1. **Verbatim GPU sources:** Every file inside the 14 `<op_name>/` directories is copied byte-for-byte from `NVIDIA/TileGym` at commit `81b3b24dbd19b7fe95f5b455acfcc3b4ef68ec63` (verified by SHA-256). No PyTorch test files (`tests/`) are placed inside `<op_name>/`.
2. **Local sibling helpers included:** Every local helper module imported by a kernel is co-located verbatim inside `<op_name>/` (e.g., `mla_tile_config.py`, `splitk_reduce.py`, `utils.py` in `mla_decoding/`; `_host_utils.py`, `_tuning.py` in `linear_attention_gdn_chunk/`; `moe_align_block.py`, `moe_interface.py`, `silu_and_mul.py`, `utils.py` in `moe/`; `ct_ops.py` in `grouped_gemm/`; `cross_entropy.py`, `utils.py` in `fused_linear_cross_entropy/`; `matmul.py` in `linear_gluact_linear/`). Note that `moe/moe_interface.py` is TileGym's verbatim MoE dispatch driver (`fused_moe` / `fused_experts_impl`), which upstream also happens to store two unused `*_torch` helper functions alongside the dispatch glue.
3. **`tilecpp/` subdirectory:** Because TileGym gives cuTile and `tilecpp` Python wrappers identical basenames (e.g., `ops/cutile/mla.py` and `ops/tilecpp/mla.py`), placing `tilecpp` sources in `<op_name>/tilecpp/` prevents filename collisions and preserves `Path(__file__).parent / "<kernel>.cuh"` relative paths inside the `tilecpp` wrappers.
4. **Standalone CPU-runnable PyTorch references (`pytorch_references/<op_name>_ref.py`):** Each file uses only `torch` and the Python standard library (zero `tilegym`, `cuda.tile`, `triton`, or `.cuda()` calls), exposes `<op_name>_ref(...)` (plus `<op_name>_bwd_ref(...)` or differentiable autograd for training ops) and `get_inputs()`, and runs a deterministic self-test via `python3 pytorch_references/<op_name>_ref.py` using TPU-friendly dtypes (`bfloat16`/`float32`).

## Verification Status

- **GPU kernels (NOT executed):** No NVIDIA Blackwell/Ampere GPU with CUDA 13.1+/13.3+ (`cuda-tile` / `nvcc -enable-tile`) was available when packaging this suite. Therefore, the 53 verbatim cuTile and `tilecpp` kernel files were **not** compiled or executed on GPU; they were verified for byte-for-byte identity against `NVIDIA/TileGym@81b3b24dbd19b7fe95f5b455acfcc3b4ef68ec63`, local import closure, and repository integrity hygiene.
- **PyTorch references (ALL 14 executed on CPU):** Every `pytorch_references/<op_name>_ref.py` file was executed standalone on CPU (`python3 pytorch_references/<op_name>_ref.py`), confirming deterministic execution, finite outputs for all 14 ops, and finite non-zero gradients / backward outputs for all 7 training ops (`fmha`, `mamba2`, `linear_attention_gdn_chunk`, `moe_actgrad_bwd`, `grouped_gemm`, `fused_linear_cross_entropy`, `fused_add_rms_norm`).

## Using With MaxKernel (`classify_inputs.py`)

`maxkernel/claude-code/tools/classify_inputs.py` recognizes cuTile Python (`import cuda.tile` / `@ct.kernel`) as `cutile` / `pytorch_with_cutile`, `.cuh` files as `cuda` references, and every `pytorch_references/<op_name>_ref.py` (which defines `def get_inputs()`) as an unambiguous `pytorch` primary candidate.

**Known `classify_inputs.py` caveat for dual-dialect ops:**
- CUDA Tile C++ `.cuh` kernels use `__tile_global__` rather than `__global__`, so `classify_inputs.py` currently classifies `.cuh` files by extension as `cuda` (`slot_candidacy: ["reference"]`) without a dedicated `tilecpp` dialect tag.
- Several `tilecpp/<kernel>.py` launch wrappers define a `torch.autograd.Function` with `def forward(...)` without importing `cuda.tile`, causing `classify_inputs.py` to classify them as `language: "pytorch", slot_candidacy: ["primary"]`.
- When invoking `classify_inputs.py` on a pair of files, pass `pytorch_references/<op_name>_ref.py` as the primary alongside the specific GPU source file(s) — e.g., `<op_name>/<kernel>.py` (cuTile) or `<op_name>/tilecpp/<kernel>.cuh` (CUDA Tile C++) — rather than passing an entire dual-dialect `<op_name>/` directory unfiltered.

## Upstream Kernel Notes & Caveats

- **`grouped_gemm` (`suites/unsloth/cutile/grouped_gemm.py`):** Code inspection identified an upstream bug in `_grouped_gemm_dW_kernel_ct` (L490–498): `dW` is flattened to `(E*N, K)` and scattered with `expert_idx * N + offs_n` and `check_bounds=True`; when `N % BLOCK_N != 0`, rows with `offs_n >= N` still satisfy `< E*N` for `expert_idx < E-1` and overwrite the next expert's rows (untested upstream because `test_op_backward_W_grad` only runs `N in {64, 128, 256, 512}`). In addition, `permute_x=True` / `permute_y=True` are untested upstream, `fuse_mul_post=True` is unsupported, and passing 2D `W` `(E*N, K)` produces a 3D `dW` `(E, N, K)` in backward (use 3D `W`). `pytorch_references/grouped_gemm_ref.py` implements the clean mathematical contract without this bug.
- **`fmha` (`ops/cutile/attention.py` & `ops/tilecpp/attention.py`):** cuTile supports forward + backward for MHA, GQA, irregular sequence lengths, and `S_kv >= S_qo` with bottom-right causal alignment. `tilecpp/attention.py` also implements a backward pass, but restricts it to MHA (`H_q == H_kv`) with `S_qo % 64 == 0` due to unmasked `atomic_add` writes into `dQ`.
- **`linear_attention_gdn_chunk` (`suites/fla/cutile/linear_attention_gdn_chunk.py`):** The public op takes `(q, k, v, g, beta)` (matching `pytorch_references/linear_attention_gdn_chunk_ref.py`), whereas TileGym's internal test helper `naive_recurrent_gated_delta_rule` swaps the last two arguments to `(q, k, v, beta, g)`.
- **`chunk_gated_delta_rule` (`ops/cutile/chunk_gated_delta_rule.py`):** Upstream skips `float32` tests due to known failures under investigation and skips `tilecpp` for `K >= 256` due to shared-memory limits. On TPU, matmuls inside the 63-step unit lower-triangular solve should request `float32` precision to avoid `bfloat16` rounding cancellation.

## Licensing & Attribution

- **NVIDIA TileGym (`src/tilegym/`):** All 53 verbatim GPU source files originate from `src/tilegym/` in [NVIDIA/TileGym](https://github.com/NVIDIA/TileGym) (commit `81b3b24dbd19b7fe95f5b455acfcc3b4ef68ec63`), which is governed solely by the **MIT License** (`SPDX-License-Identifier: MIT`, Copyright (c) 2025–2026 NVIDIA CORPORATION & AFFILIATES). TileGym's separate Agent License (CC-BY-4.0 AND Apache-2.0) applies only to files under `skills/`, none of which are included here.
- **Upstream suite attributions** (per TileGym's `LICENSES/ATTRIBUTIONS.md`):
  - `suites/fla` (`linear_attention_gdn_chunk`): ported from [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (**MIT License**).
  - `suites/liger` (`fused_linear_cross_entropy`, `fused_add_rms_norm`): ported from [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (**BSD 2-Clause License**).
  - `suites/unsloth` (`grouped_gemm`): ported from [unslothai/unsloth](https://github.com/unslothai/unsloth) (**Apache License 2.0**; original copyright Daniel Han-Chen & the Unsloth team).
