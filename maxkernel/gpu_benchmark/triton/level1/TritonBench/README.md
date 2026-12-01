# TritonBench Benchmark Suite (Tier 2 — 30 Ops)

30 human-optimized Triton GPU kernels curated from [thunlp/TritonBench](https://github.com/thunlp/TritonBench) at pinned commit `603e28a5050e8c268f6883a69709d477a272d49a` (`data/TritonBench_G_v1/`), each paired with an independently written and CPU-verified PyTorch reference implementation for GPU-to-Pallas porting and optimization evaluation.

## Overview & Selection Funnel

TritonBench ships two disjoint channels:

- **TritonBench-G (`data/TritonBench_G_v1/`, 184 ops):** Real-world, human-authored Triton kernels crawled from 61 GitHub repositories (`@triton.jit` present in 184/184 files). Upstream ships no PyTorch counterparts (only 1 file compares against a PyTorch golden; the rest execute an appended CUDA smoke test below a `####` separator and check exit code / stdout equality).
- **TritonBench-T (`data/TritonBench_T_v1/`, 166 ops):** Pure-PyTorch interface specifications with zero human-written Triton kernels (only LLM-generated outputs exist under `LLM_generated/`).

Because Tier 2 targets **human-optimized Triton kernels with verified PyTorch semantics**, TritonBench-G is the sole eligible candidate pool. Every op passed through a strict four-stage curation funnel:

| Stage | Count | Description |
| --- | ---: | --- |
| **1. Upstream G corpus** | 184 | Full `data/TritonBench_G_v1/` snapshot across 61 GitHub repositories. |
| **2. Manual code survey** | 184 | Full read of every kernel section (above `####`), classifying category, direction (`forward`/`backward`/`both`), complexity, PyTorch equivalence, upstream repo licensing, and CPU-interpreter hazards. |
| **3. Nominated & executed on CPU** | 79 | Non-trivial candidates paired with freshly authored pure-PyTorch references and executed under Triton's CPU interpreter (`TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=""`) against PyTorch (and `torch.autograd` for backward passes) on `triton==3.9.0` and `triton==3.8.0` (for block-pointer ops). |
| **4. Verified passing (`allclose_1e-2`)** | 68 | Ops matching their PyTorch reference within `atol = rtol = 1e-2` across all forward and (where applicable) backward tests. |
| **5. Final Tier 2 curated suite** | **30** | Bug-free, deduplicated, permissively licensed, category-diverse, backward-rich production kernels across 12 categories and 19 upstream repositories. |

## Selection Rationale

1. **Verified PyTorch Correspondence Standard:** Every selected kernel was executed under `TRITON_INTERPRET=1` against a deterministic, self-contained PyTorch reference (using `torch.autograd` for backward verification) and achieved `allclose_1e-2 == True` on both forward and, where applicable, backward passes. Any kernel exhibiting a measured numerical mismatch, unmasked-tail bug, OOB memory access, or upstream stub truncation was excluded—even if it passed on a narrow subset of shapes.
2. **Backward-Pass & Training Coverage (16 / 30 = 53.3%):** Whereas Tiers 1A (KernelBench/SakanaAI), 1B (NVIDIA CUDA Samples), and 3 are overwhelmingly forward-only, Tier 2 deliberately maximizes training coverage: **15 ops** include both forward and backward Triton kernels (`direction: "both"`) and **1 op** (`bmm_chunk_bwd`) is a dedicated backward-only kernel (`direction: "backward"`), spanning FlashAttention, Linear Attention, LayerNorm+Residual, RMSNorm, SwiGLU, Online Softmax, Cross-Entropy, KL Divergence, LogSoftmax, RoPE, four SSM/Recurrent models, Mamba-2 chunked BMM backward, and 5th-order Spherical Harmonics.
3. **Breadth Across 12 ML & Scientific Categories:**
   - **Attention (5):** Standard causal FlashAttention (`triton_attention`), ragged variable-length GQA sliding-window prefill (`context_attn_mistral`), paged KV-cache decode (`token_attn_llama2`), block-sparse / streaming sliding-window + complement attention (`attention_fwd_triton3`), and chunkwise state-passing linear attention (`chunk_linear_attn`).
   - **Recurrent / SSM (5):** Complex-valued Diagonal SSM (`diag_ssm_triton`), inter-chunk gated recurrence (`chunk_gate_recurrence`), HGRN (`fused_recurrent_hgrn`), RetNet multi-scale retention (`fused_recurrent_retention`), and RWKV-6 time-varying decay recurrence (`fused_rwkv6_kernel`).
   - **Matmul / Linear / LoRA (4):** Swizzled BMM (`bmm_optimized`), Mamba-2 chunked BMM backward (`bmm_chunk_bwd`), and vLLM's multi-tenant LoRA BGMV expand/shrink pair (`bgmv_expand_slice`, `bgmv_shrink_kernel`).
   - **Loss (3):** Full-featured Cross-Entropy with z-loss & label smoothing (`cross_entropy_ops`), KL Divergence (`kldiv_ops`), and arbitrary-dim LogSoftmax (`log_softmax`).
   - **Quantization / Dtype (3):** Groupwise W4A16 INT4 weight-only dequant GEMM (`int4_matmul`), integer-exact 2-bit packed GEMM (`int8_matmul_kernel`), and bit-level MX FP4-to-BF16 dequantization (`fp4_to_bf16`).
   - **Normalization (2):** Fused LayerNorm + Residual + RMSNorm (`layer_norm_ops`) and Unsloth Llama/Gemma RMSNorm (`fast_rms_layernorm`).
   - **Activation (2):** Fused SwiGLU (`swiglu_triton`) and multi-kernel inner/non-inner online Softmax (`softmax_flaggems`).
   - **Reduction (2):** Two-stage value+index Max Reduction (`max_reduction`) and chunked reverse-time vector cumsum (`reversed_cumsum`).
   - **Positional Encoding (1):** Bit-exact forward+backward RoPE (`rope_embedding`).
   - **Indexing / Scatter (1):** Ragged LLM decoding repetition/frequency/presence penalty (`apply_penalty`).
   - **Convolution (1):** Implicit-GEMM grouped 2D Convolution (`triton_conv2d_fwd`).
   - **Geometric / Scientific (1):** Degree-5 real solid spherical harmonics (`fifth_order_sph_harmonics`).
4. **Production Complexity Over Tutorials:** Trivial/tutorial kernels (`add_example`, `vector_addition`, `softmax_triton1`, `triton_matmul`, `index_select_cat`) were excluded. All 30 selected ops have upstream difficulty 3–5 (`12` difficulty 3, `15` difficulty 4, `3` difficulty 5; `9` complex, `12` moderate, `9` simple).
5. **Zero Algorithmic Duplicates:** At most one kernel represents each algorithmic family—one RoPE (`rope_embedding`), one LayerNorm+Residual (`layer_norm_ops`), one dedicated RMSNorm (`fast_rms_layernorm`), one Softmax (`softmax_flaggems`), one Cross-Entropy (`cross_entropy_ops`), one SwiGLU (`swiglu_triton`), one chunked linear attention (`chunk_linear_attn`), one LoRA expand/shrink pair (`bgmv_expand_slice` + `bgmv_shrink_kernel`), and one cumsum (`reversed_cumsum`).
6. **Permissive Licensing & Provenance (100% Permissive across 19 Repos):**
   - **16 ops** from `Apache-2.0` repos (`FlagOpen/FlagGems` [4], `ModelTC/lightllm` [3], `vllm-project/vllm` [2], `HazyResearch/based` [1], `HorizonRobotics/alf` [1], `IntelLabs/EquiTriton` [1], `Lightning-AI/litgpt` [1], `S-LoRA/S-LoRA` [1], `ridgerchu/matmulfreellm` [1], `unslothai/unsloth` [1]).
   - **10 ops** from `MIT` repos (`sustcsonglin/flash-linear-attention` [4], `BobMcDear/attorch` [1], `HazyResearch/ThunderKittens` [1], `MzeroMiko/VMamba` [1], `jeromeku/triton-aot` [1], `microsoft/MInference` [1], `microsoft/unilm` [1]).
   - **3 ops** from `BSD-2-Clause` (`linkedin/Liger-Kernel` [3]).
   - **1 op** from `BSD-3-Clause` (`pytorch/ao` [1]: GitHub API reports `NOASSERTION` due to its dual Meta/Arm copyright header, but the repository `LICENSE` text is verbatim BSD-3-Clause).
   - Zero ops from unlicensed, copyleft, or 404 repositories (e.g., `microsoft/onnxruntime` 404 `block_sparse_attn` was replaced by MIT-licensed `attention_fwd_triton3`). Note that TritonBench itself is Apache-2.0 and does not record per-file upstream commit hashes or file paths; repository licenses reflect the upstream GitHub default branch at curation time.
7. **Triton 3.8.0 Compatibility & CPU Wrapper Hazards:**
   - **Block pointers (`tl.make_block_ptr` / `tl.advance`):** Removed in `triton==3.9.0` (`NotImplementedError`), but execute cleanly in **`triton==3.8.0`** (within MaxKernel's `triton>=3.4,<4` pin). Four selected ops use block pointers (`triton_attention`, `attention_fwd_triton3`, `chunk_linear_attn`, `reversed_cumsum`) and were verified on `triton==3.8.0`; all remaining 26 ops were verified on `triton==3.9.0` and also run on `triton==3.8.0`.
   - **Unpatched vs. wrapper-only CPU hazards:** **16 of 30 ops** execute completely unmodified under `TRITON_INTERPRET=1` on CPU. The remaining **14 ops** have only host-wrapper or autotuner hazards (e.g., `with torch.cuda.device(...)`, hardcoded `device="cuda"`, `assert x.is_cuda`, `torch.cuda.get_device_properties(...)`, or multi-config `@triton.autotune` which queries the active GPU driver). Zero selected ops require `libdevice` math substitutions or removed `triton.ops` imports. Upstream kernel source files are preserved verbatim above `####`; all CPU hazards are transparently documented in `metadata.json`.

## Notable Exclusions

The CPU verification pass uncovered genuine kernel bugs, silent numerical mismatches, and upstream snapshot defects in several high-profile TritonBench-G kernels. All of the following were excluded:

| Excluded Op | Upstream Repo | Reason for Exclusion (Measured Root Cause) |
| --- | --- | --- |
| `fast_layernorm` | `unslothai/unsloth` | **Forward variance bug (`max_abs = 0.0449`, `allclose = False`; up to `1.22` with non-zero mean):** `XX = X_row - mean_X` runs over all `BLOCK_SIZE` lanes, so masked zero-loaded lanes add `(BLOCK_SIZE - D)/D * mean^2` to `row_var` whenever `D` is not a power of two. Replaced by `layer_norm_ops`. |
| `layer_norm_liger` | `linkedin/Liger-Kernel` | **Forward & backward variance bug (`fwd max_abs = 0.1336`, `bwd max_abs = 0.1223`, both `allclose = False`):** Line 74 sums `(X_row - mean)**2` without masking columns `>= n_cols`, corrupting variance and gradients for any non-power-of-2 hidden size (e.g., `N=100`). Replaced by `layer_norm_ops`. |
| `softmax_optimize` | `iclementine/optimize_softmax` | **All-NaN output (`max_abs = nan`, `allclose = False`):** Online softmax initializes per-lane `m = -inf` and loads `other = -inf` for masked lanes; when `N < TILE_N`, empty lanes evaluate `(-inf) - (-inf) = NaN`, poisoning the cross-lane reduction for the entire row (`1500/1500` NaNs on `[5, 300]`). Replaced by `softmax_flaggems`. |
| `fast_ce_loss` | `unslothai/unsloth` | **Two kernel bugs (`fwd max_abs = 0.0664` on `V=70000`, `0.757` on `V=140000`):** (1) With `DO_SOFTCAPPING`, masked `-inf` lanes become `-SOFTCAP` and pollute `logsumexp`; (2) In `_chunked_cross_entropy_forward`, `tl.store(logsumexp_ptr, ...)` sits inside `if chunk_idx == 0`, leaving chunks `>= 1` uninitialized memory for vocabularies `> 65536`. Replaced by `cross_entropy_ops`. |
| `chunk_bwd_dqkg` | `sustcsonglin/flash-linear-attention` | **Chunk-boundary OOB bleed (`bwd max_abs = 10.53`, `allclose = False` on `triton==3.8.0`):** `tl.make_block_ptr` uses `shape=(V, NT*K)` instead of clamping at `(i_t + 1) * K`, so when `K % BK != 0` (e.g., `K=48, 80`), `b_h` and `b_dh` bleed into chunk `i_t + 1` and corrupt `dg` at chunk-final positions. |
| `decay_cumsum` | `josStorer/RWKV-Runner` | **Deterministic SIGSEGV (OOB write):** All three launchers set `s_qk_h = H * T * DK` instead of `T * DK` while launching `B * H` programs, skipping odd heads and writing past the end of the buffer. Replaced by `reversed_cumsum`. |
| `geglu_tanh_triton` | `linkedin/Liger-Kernel` | **Benchmark-stubbed truncation (`BLOCK_SIZE = 128`):** The TritonBench snapshot stubs `calculate_settings` to fix `BLOCK_SIZE = 128`, silently leaving columns `>= 128` uncomputed (`allclose = False` for `n_cols = 256`); also requires `libdevice.tanh` substitution. |
| `sgmv_expand_slice` | `vllm-project/vllm` | **Syntax bug as shipped:** Trailing comma on lines 49–50 makes `a_ptr` a Python 1-tuple (`AttributeError: 'tuple' object has no attribute 'type'`), preventing execution unmodified. Replaced by `bgmv_expand_slice`. |
| `ksoftmax_triton` | `HazyResearch/fly` | **Backward mismatch (`bwd max_abs = 4.78`, `allclose = False`) & mask stride bug:** Backward fails verification, and the additive mask wrapper passes `M.stride(-1) = 1` instead of `M.stride(0)` (`max_abs = 0.386` with `mask_type='qk'`). Replaced by `softmax_flaggems`. |
| `l2_norm_triton2` | `josStorer/RWKV-Runner` | **Backward eps mismatch (`bwd max_abs = 0.197`, `allclose = False`):** Backward kernel defaults to `eps = 1e-5` inside `sqrt` (diverging sharply from `F.normalize` autograd on small-norm vectors). |
| `int8_matmul_quantization` | `S-LoRA/S-LoRA` | **Quantization scale rounding mismatch (`fwd max_abs = 0.0391`, `allclose = False`):** Divides by fp32 `a_scale` before storing fp16 `a_scale`, causing int8 truncation boundary discrepancies. Replaced by bit-exact `int8_matmul_kernel`. |
| `block_sparse_attn` | `microsoft/onnxruntime` | **Missing `import torch` (`NameError` unpatched) & 404 upstream repo:** Upstream repository returns HTTP 404 (no verifiable license), and bundled test config produces all-NaN outputs. Replaced by MIT-licensed `attention_fwd_triton3`. |
| `fused_recurrent_delta` | `sustcsonglin/flash-linear-attention` | **Known `dbeta` offset bug for `V > 32`:** Backward kernel has an `i_v * BV` offset bug when head value dimension exceeds 32. |
| `token_attn_mistral` | `ModelTC/lightllm` | **Fragile fp16 tolerance (`fwd max_abs = 0.0703`):** Fails `allclose_1e-2` on 4 of 5 random seeds in fp16 due to fp16 in-block summation order. |

## Complete 30-Op Summary Table

| # | Op Name | Category | Dir | Cplx | Diff | Upstream Repo (License) | PyTorch Counterpart | Fwd Max Abs | Bwd Max Abs | Triton / CPU Notes | Rationale |
| ---: | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| 1 | `triton_attention` | Attention | `both` | complex | 4 | `jeromeku/triton-aot` (MIT) | `F.scaled_dot_product_attention(..., is_causal=True)` + autograd | `9.58e-04` | `1.44e-03` | `3.8.0` (block ptr; unpatched) | Only verified softmax FlashAttention with full fwd+bwd in TritonBench-G |
| 2 | `context_attn_mistral` | Attention | `forward` | complex | 4 | `ModelTC/lightllm` (Apache-2.0) | Per-request ragged GQA sliding-window SDPA | `1.95e-03` | — | `3.9.0` (unpatched) | Production ragged varlen GQA + sliding-window prefill attention |
| 3 | `token_attn_llama2` | Attention | `forward` | moderate | 4 | `S-LoRA/S-LoRA` (Apache-2.0) | Paged KV-cache decode score `D**-0.5 * dot(q, k_paged)` | `1.95e-03` | — | `3.9.0` (unpatched) | Production paged-KV-cache decode attention with GQA table lookups |
| 4 | `attention_fwd_triton3` | Attention | `forward` | complex | 4 | `microsoft/MInference` (MIT) | Grouped-KV sliding-window / complement masked attention + log2 LSE | `1.91e-06` | — | `3.8.0` (block ptr; cuda ctx) | MIT block-sparse / streaming attention (replaces 404 `block_sparse_attn`) |
| 5 | `chunk_linear_attn` | Attention | `both` | complex | 4 | `sustcsonglin/flash-linear-attention` (MIT) | Causal linear attention `S_t = S_{t-1} + k_t^T v_t` + autograd | `2.29e-05` | `1.91e-05` | `3.8.0` (block ptr; unpatched) | Canonical FLA chunkwise state-passing linear attention fwd+bwd |
| 6 | `layer_norm_ops` | Normalization | `both` | complex | 5 | `HazyResearch/ThunderKittens` (MIT) | `F.layer_norm` / `F.rms_norm` + optional residual + autograd | `4.77e-07` | `1.43e-06` | `3.9.0` (autotune; cuda ctx/SM) | Diff-5 bug-free fused LayerNorm+Residual+RMSNorm fwd+bwd |
| 7 | `fast_rms_layernorm` | Normalization | `both` | simple | 4 | `unslothai/unsloth` (Apache-2.0) | `F.rms_norm(x, (D,), W (+1 if gemma), eps)` + `dX` autograd | `2.64e-03` | `2.10e-03` | `3.9.0` (`device="cuda:0"`) | Production Unsloth Llama/Gemma RMSNorm fwd+bwd (`dX` only) |
| 8 | `swiglu_triton` | Activation | `both` | simple | 3 | `linkedin/Liger-Kernel` (BSD-2-Clause) | `F.silu(a) * b` + autograd | `1.91e-06` | `9.54e-07` | `3.9.0` (unpatched) | Production Liger-Kernel fused SwiGLU fwd+bwd, zero CPU hazards |
| 9 | `softmax_flaggems` | Activation | `both` | complex | 5 | `FlagOpen/FlagGems` (Apache-2.0) | `torch.softmax(x, dim=dim, dtype=dtype)` + autograd | `1.49e-07` | `8.94e-08` | `3.9.0` (autotune; `NUM_SMS`/cuda ctx) | Diff-5 4-kernel inner/non-inner online Softmax fwd+bwd |
| 10 | `cross_entropy_ops` | Loss | `both` | moderate | 4 | `HazyResearch/based` (Apache-2.0) | `F.cross_entropy` + label smoothing + z-loss + autograd | `1.47e-04` | `2.03e-04` | `3.9.0` (cuda ctx) | Full-featured fused Cross-Entropy + z-loss + >65K split vocab fwd+bwd |
| 11 | `kldiv_ops` | Loss | `both` | simple | 3 | `linkedin/Liger-Kernel` (BSD-2-Clause) | `F.kl_div(y_pred, y_true, log_target, reduction)` + autograd | `4.77e-07` | `3.73e-09` | `3.9.0` (unpatched) | Clean BSD-2-Clause KL Divergence fwd+bwd, zero CPU hazards |
| 12 | `log_softmax` | Loss | `both` | moderate | 3 | `FlagOpen/FlagGems` (Apache-2.0) | `F.log_softmax(x, dim=dim, dtype=dtype)` + autograd | `1.91e-06` | `1.91e-06` | `3.9.0` (autotune; cuda ctx) | Arbitrary-dim strided `(M,N,K)` LogSoftmax fwd+bwd |
| 13 | `rope_embedding` | Positional Encoding | `both` | simple | 4 | `Lightning-AI/litgpt` (Apache-2.0) | `Q * cos + rotate_half(Q) * sin` + autograd | `0.00e+00` | `0.00e+00` | `3.9.0` (unpatched) | Cleanest RoPE: bit-exact `0.0` fwd+bwd, non-mutating, zero hazards |
| 14 | `diag_ssm_triton` | Recurrent / SSM | `both` | moderate | 3 | `HorizonRobotics/alf` (Apache-2.0) | `y_t = y_{t-1} * Lambda + x_t` (real/complex64) + autograd | `1.19e-07` | `1.53e-05` | `3.9.0` (unpatched) | Complex-valued Diagonal SSM (S4D/LRU) scan fwd+bwd |
| 15 | `chunk_gate_recurrence` | Recurrent / SSM | `both` | moderate | 4 | `microsoft/unilm` (MIT) | `O[i+1] = O[i] * cross_decay[i] + kv[i]` + autograd | `0.00e+00` | `3.81e-05` | `3.9.0` (unpatched) | UniLM inter-chunk gated state recurrence fwd+bwd |
| 16 | `fused_recurrent_hgrn` | Recurrent / SSM | `both` | simple | 3 | `ridgerchu/matmulfreellm` (Apache-2.0) | `h_t = g_t * h_{t-1} + x_t` + autograd | `0.00e+00` | `0.00e+00` | `3.9.0` (12-cfg autotune) | MatMul-Free LLM HGRN gated scan, bit-exact `0.0` fwd+bwd |
| 17 | `fused_recurrent_retention` | Recurrent / SSM | `both` | complex | 4 | `sustcsonglin/flash-linear-attention` (MIT) | RetNet `S_t = gamma_h * S_{t-1} + k_t v_t^T` + autograd | `2.86e-06` | `1.91e-06` | `3.9.0` (unpatched) | Complex 2D matrix-state RetNet recurrent scan fwd+bwd |
| 18 | `fused_rwkv6_kernel` | Recurrent / SSM | `forward` | moderate | 3 | `sustcsonglin/flash-linear-attention` (MIT) | RWKV-6 recurrence with data-dependent `exp(w_t)` decay | `1.91e-06` | — | `3.9.0` (unpatched) | Production RWKV-6 time-varying decay recurrence, zero hazards |
| 19 | `bmm_optimized` | Matmul / Linear / LoRA | `forward` | moderate | 3 | `FlagOpen/FlagGems` (Apache-2.0) | `torch.bmm(A, B)` | `9.54e-06` | — | `3.9.0` (12-cfg autotune; cuda ctx) | Production swizzled batched GEMM (stronger than `triton_matmul`) |
| 20 | `bmm_chunk_bwd` | Matmul / Linear / LoRA | `backward` | moderate | 4 | `MzeroMiko/VMamba` (MIT) | Autograd wrt `b` of Mamba-2 chunked BMM + optional residual | — | `2.44e-04` | `3.9.0` (9-cfg autotune; cuda ctx) | Dedicated backward-only Mamba-2 SSD chunked BMM kernel |
| 21 | `bgmv_expand_slice` | Matmul / Linear / LoRA | `forward` | simple | 4 | `vllm-project/vllm` (Apache-2.0) | Multi-LoRA `output[b, off:off+sz] (+)= lora_b[idx[b]] @ x[b]` | `7.81e-03` | — | `3.9.0` (unpatched) | Production vLLM multi-LoRA expand stage (replaces buggy `sgmv_expand_slice`) |
| 22 | `bgmv_shrink_kernel` | Matmul / Linear / LoRA | `forward` | simple | 3 | `vllm-project/vllm` (Apache-2.0) | Multi-LoRA `output[b, :N] += scale * lora_a[idx[b]] @ x[b]` | `3.12e-02` | — | `3.9.0` (unpatched) | Production vLLM multi-LoRA shrink stage with split-K `tl.atomic_add` |
| 23 | `int4_matmul` | Quantization / Dtype | `forward` | complex | 5 | `ModelTC/lightllm` (Apache-2.0) | `x @ ((unpack_int4(qw) - unpack_int4(qz)) * scale)` | `4.79e-03` | — | `3.9.0` (36-cfg autotune) | Diff-5 W4A16 groupwise dequant GEMM with zero-points & split-K atomics |
| 24 | `int8_matmul_kernel` | Quantization / Dtype | `forward` | moderate | 3 | `linkedin/Liger-Kernel` (BSD-2-Clause) | Integer-exact `matmul(a, unpack_2bit_signed(b)) -> int32` | `0.00e+00` | — | `3.9.0` (15-cfg autotune) | Bit-exact 2-bit/ternary packed GEMM (replaces mismatched `int8_matmul_quantization`) |
| 25 | `fp4_to_bf16` | Quantization / Dtype | `forward` | moderate | 3 | `pytorch/ao` (BSD-3-Clause*) | MX FP4 (E2M1) high/low nibble unpack to `bfloat16` | `0.00e+00` | — | `3.9.0` (`assert *.is_cuda`) | Bit-exact (incl. `-0.0`) sub-byte FP4-to-BF16 dtype conversion |
| 26 | `max_reduction` | Reduction | `forward` | moderate | 3 | `FlagOpen/FlagGems` (Apache-2.0) | `torch.max(inp, dim=dim)` (values + int64 indices) & global max | `0.00e+00` | — | `3.9.0` (3-cfg autotune; cuda ctx) | Two-stage max + int64 argmax index reduction (exact `0.0`) |
| 27 | `reversed_cumsum` | Reduction | `forward` | simple | 4 | `sustcsonglin/flash-linear-attention` (MIT) | Reverse-time suffix `cumsum` along `T` | `3.81e-06` | — | `3.8.0` (block ptr; 9-cfg autotune) | Chunked suffix prefix sum for SSM reverse scans (replaces broken `decay_cumsum`) |
| 28 | `apply_penalty` | Indexing / Scatter | `forward` | simple | 3 | `ModelTC/lightllm` (Apache-2.0) | Ragged per-request repetition/frequency/presence logit penalty | `0.00e+00` | — | `3.9.0` (unpatched) | Real LLM decoding ragged scatter-update, bit-exact `0.0` |
| 29 | `triton_conv2d_fwd` | Convolution | `forward` | complex | 4 | `BobMcDear/attorch` (MIT) | `F.conv2d(input, weight, stride, padding, groups)` | `4.77e-05` | — | `3.9.0` (unpatched) | Complex implicit-GEMM grouped 2D convolution, zero hazards |
| 30 | `fifth_order_sph_harmonics` | Geometric / Scientific | `both` | moderate | 4 | `IntelLabs/EquiTriton` (Apache-2.0) | Degree-5 real solid spherical harmonics `Y_{5,m}` + autograd | `2.44e-04` | `4.88e-04` | `3.9.0` (unpatched) | Scientific equivariant-GNN degree-5 polynomial kernel fwd+bwd |

*\*`pytorch/ao`'s `LICENSE` file is verbatim BSD-3-Clause (GitHub's API returns `NOASSERTION` because the header lists both Meta and Arm copyright lines).*

## Directory Layout & Usage Notes

```text
TritonBench/
├── README.md
├── metadata.json                         # Machine-readable provenance, verification diffs, hazards, rationale
├── <op_name>/
│   └── <op_name>.py                      # Verbatim upstream Triton kernel section ABOVE the `####` separator
└── pytorch_references/
    └── <op_name>_ref.py                  # Verified, CPU-runnable pure-PyTorch reference (no triton import)
```

### Isolation Rule & MaxKernel Evaluation Modes

- **Triton-Only Mode (`input.type: "triton"`):** Hand an agent `<op_name>/` (or `<op_name>/<op_name>.py`). Each `<op_name>/` folder contains **only** the Triton kernel source (with TritonBench's appended CUDA test harness below `####` stripped so import-time CUDA calls do not crash on CPU) and **no PyTorch reference**, preserving strict input isolation.
  - Note on `classify_inputs.py`: **12 of 30 ops** (11 `both` ops + `fused_rwkv6_kernel`) expose a `torch.autograd.Function` or `nn.Module` with `def forward(...)` and classify automatically with exit code `0` (`PRIMARY: triton`, `REFERENCES: 0`, `files[0].language: "pytorch_with_triton"`). The remaining **18 of 30 ops** (13 `forward` ops + 4 `both` ops [`layer_norm_ops`, `swiglu_triton`, `kldiv_ops`, `rope_embedding`] + 1 `backward` op [`bmm_chunk_bwd`]) expose standalone `*_forward`/`*_backward` or custom wrapper functions without a `def forward`/`def computation` marker, so they report exit code `3` (`primary_language: null`, `REFERENCES: 1`) while preserving verbatim upstream code; bind their wrapper explicitly via `input.entry_point` in the MaxKernel job specification.
- **PyTorch Primary + Triton Donor-Reference Mode (`input.type: "pytorch"`, `references[0].type: "triton"`):** Use `pytorch_references/<op_name>_ref.py` as the primary semantic specification (wrapping the reference function in a `Model` / `get_inputs` harness or binding `--entry-point`) and `<op_name>/<op_name>.py` as the static Triton donor reference.

### Running Under `TRITON_INTERPRET=1` on CPU

- **Recommended Triton Version:** Use **`triton==3.8.0`** (with `torch>=2.9.0` and `numpy>=2.2.6`) when generating CPU golden outputs across the entire 30-op suite. `triton==3.8.0` falls within MaxKernel's `triton>=3.4,<4` pin and is the newest release that still executes the 4 block-pointer kernels (`triton_attention`, `attention_fwd_triton3`, `chunk_linear_attn`, `reversed_cumsum`) unmodified before `triton==3.9.0` removed `tl.make_block_ptr` / `tl.advance`.
- **Wrapper Hazards & In-Place Ops:**
  - The 16 ops with `cpu_hazards: []` run directly under `TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=""` with CPU tensors.
  - The 14 ops with wrapper-level `cpu_hazards` require trivial host-side shims when run on a CPU-only machine (e.g., selecting the first `@triton.autotune` config to avoid querying a GPU driver, bypassing `with torch.cuda.device(...)` / `assert *.is_cuda`, replacing `device="cuda:0"` with `x.device`, or substituting a constant `NUM_SMS` / `sm_count`).
  - Five forward-only ops mutate an output tensor in-place and return `None` (`context_attn_mistral`, `token_attn_llama2`, `bgmv_expand_slice`, `bgmv_shrink_kernel`, `apply_penalty`); wrap them in a thin functional shim that clones the output buffer and returns it when invoking `capture_torch_golden.py` (which requires tensor returns and bitwise determinism across two calls).
  - For `log_softmax`, select the first autotune config (`BLOCK_M=1`) under the CPU interpreter (multi-row `BLOCK_M>1` triggers a Triton interpreter quirk on Python `and` over boolean tensors; GPU compilation lowers `and` to `logical_and`).
