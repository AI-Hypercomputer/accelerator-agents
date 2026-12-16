"""PyTorch reference for TileGym absorbed MLA decoding (`ops/cutile/mla_decoding.py` and `mla_decoding_split_kv.py`).

Computes single-token absorbed Multi-Head Latent Attention decoding where the compressed
KV latent cache is shared across all query heads:
    S = sm_scale * (Q @ KV^T + Q_pe @ K_pe^T)
    m = max_j S[..., j]
    p = exp(S - m) / sum_j exp(S - m)
    O = p @ KV
    L = log2(sum_j exp(S[..., j])) = m / ln(2) + log2(sum_j exp(S[..., j] - m))

Tensor shapes:
    q:   (B, H, D)       absorbed query tensor (DeepSeek D=512)
    qpe: (B, H, D_pe)    positional query tensor (DeepSeek D_pe=64; may have D_pe=0)
    kv:  (B, S_kv, D)    shared compressed KV cache
    kpe: (B, S_kv, D_pe) shared positional key cache
    o:   (B, H, D)       attention output in `q.dtype`
    l:   (B, H)          log2-domain log-sum-exp in `float32`

Notes:
    - `mla_decoding` returns `(o, l)`. The alternate `mla_decoding_split_kv` implementation
      computes the identical attention output `o` via split-KV reduction and returns `o` only.
    - TileGym's own tests (`test_mla_decoding.py`, `test_mla_decoding_split_kv.py`) use
      `float16` inputs (and `float8_e5m2` in perf) with `compute_dtype=float16`
      (tolerances: rtol=atol=1e-2 for fp16, 2e-2 for other non-fp8 dtypes).
    - This reference uses TPU-friendly `bfloat16` test inputs in `get_inputs()` and
      accumulates in `float32` for CPU/TPU fidelity, returning `(o.to(q.dtype), l.float())`.
"""

import math
from typing import Optional

import torch


def mla_decoding_ref(
    q: torch.Tensor,
    qpe: torch.Tensor,
    kv: torch.Tensor,
    kpe: torch.Tensor,
    sm_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference absorbed MLA decoding forward pass. Returns `(o, l)`."""
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1) + qpe.size(-1))

    out_dtype = q.dtype
    qf = q.float()
    kvf = kv.float()

    qk = torch.matmul(qf, kvf.transpose(1, 2))
    if kpe.numel() > 0 and qpe.numel() > 0:
        qk = qk + torch.matmul(qpe.float(), kpe.float().transpose(1, 2))

    qk = qk * sm_scale

    m = qk.max(dim=-1).values
    p = torch.exp(qk - m.unsqueeze(-1))
    l_sum = p.sum(dim=-1)
    p = p / l_sum.unsqueeze(-1)

    o = torch.matmul(p, kvf).to(out_dtype)
    lse_log2 = m / math.log(2.0) + torch.log2(l_sum)
    return o, lse_log2


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, DeepSeek D=512 / D_pe=64)."""
    torch.manual_seed(0)
    batch_size = 2
    num_heads = 16
    head_dim = 512
    kpe_dim = 64
    s_kv = 256
    dtype = torch.bfloat16

    q = torch.empty(batch_size, num_heads, head_dim, dtype=torch.float32).normal_(0.3, 0.2).to(dtype)
    qpe = torch.empty(batch_size, num_heads, kpe_dim, dtype=torch.float32).normal_(0.3, 0.1).to(dtype)
    kv = torch.empty(batch_size, s_kv, head_dim, dtype=torch.float32).normal_(0.3, 0.2).to(dtype)
    kpe = torch.empty(batch_size, s_kv, kpe_dim, dtype=torch.float32).normal_(0.3, 0.1).to(dtype)
    sm_scale = 1.0 / math.sqrt(head_dim + kpe_dim)
    return {
        "q": q,
        "qpe": qpe,
        "kv": kv,
        "kpe": kpe,
        "sm_scale": sm_scale,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    o, l = mla_decoding_ref(**inputs)
    assert o.shape == inputs["q"].shape
    assert o.dtype == inputs["q"].dtype
    assert l.shape == inputs["q"].shape[:2]
    assert l.dtype == torch.float32
    assert torch.isfinite(o).all(), "mla_decoding_ref output o has non-finite values"
    assert torch.isfinite(l).all(), "mla_decoding_ref output l has non-finite values"
    print(
        f"mla_decoding_ref: o.shape={tuple(o.shape)} ({o.dtype}), max_abs={o.abs().max().item():.4f}; "
        f"l.shape={tuple(l.shape)} ({l.dtype}), max_abs={l.abs().max().item():.4f}"
    )

    # Also verify empty kpe/qpe path (D_pe == 0)
    b, h, _ = inputs["q"].shape
    s_kv = inputs["kv"].shape[1]
    empty_qpe = torch.empty(b, h, 0, dtype=inputs["q"].dtype)
    empty_kpe = torch.empty(b, s_kv, 0, dtype=inputs["kv"].dtype)
    o_nope, l_nope = mla_decoding_ref(inputs["q"], empty_qpe, inputs["kv"], empty_kpe)
    assert torch.isfinite(o_nope).all() and torch.isfinite(l_nope).all()
    print(f"mla_decoding_ref (no PE): o.max_abs={o_nope.abs().max().item():.4f}")
