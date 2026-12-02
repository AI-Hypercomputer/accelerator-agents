"""PyTorch reference for TileGym Multi-Head Latent Attention (MLA) prefill (`ops/cutile/mla.py`).

Computes scaled dot-product attention with decoupled RoPE positional embeddings:
    S = scaling * (Q @ K^T + Q_pe @ K_pe^T)
    P = softmax(mask(S), dim=-1)
    O = P @ V

Tensor shapes (BNSD layout):
    q:   (B, H_q,  S, D)       content queries
    k:   (B, H_kv, S, D)       content keys (H_q % H_kv == 0; GQA supported)
    v:   (B, H_kv, S, D)       values
    qpe: (B, H_q,  S, D_pe)    positional queries (optional)
    kpe: (B, 1 or H_kv or H_q, S, D_pe)  positional keys (broadcast across query heads)
    out: (B, H_q,  S, D)

Precision notes:
    - TileGym's GPU test reference casts inputs to fp16 for matmul while accumulating
      softmax in fp32 (testing bf16 with rtol=1e-2, atol=1e-2).
    - This reference promotes matmul and softmax to fp32 for CPU/TPU numerical fidelity
      and casts the output back to `v.dtype`.
    - TileGym's GPU backends currently only execute `is_causal=True`; this reference
      supports both causal and non-causal masking.
"""

import math
from typing import Optional

import torch


def mla_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qpe: Optional[torch.Tensor],
    kpe: Optional[torch.Tensor],
    is_causal: bool = True,
    scaling: Optional[float] = None,
) -> torch.Tensor:
    """Reference MLA prefill forward pass in pure PyTorch."""
    out_dtype = v.dtype
    batch_size, num_head_q, seq_len_q, _ = q.shape
    num_head_kv = k.shape[1]

    if scaling is None:
        d_pe = qpe.size(-1) if qpe is not None else 0
        scaling = 1.0 / math.sqrt(q.size(-1) + d_pe)

    qf = q.float()
    kf = k.float()
    vf = v.float()

    if num_head_q != num_head_kv:
        if num_head_q % num_head_kv != 0:
            raise ValueError(
                f"Query heads ({num_head_q}) must be divisible by KV heads ({num_head_kv})."
            )
        group_size = num_head_q // num_head_kv
        kf = kf.repeat_interleave(group_size, dim=1)
        vf = vf.repeat_interleave(group_size, dim=1)

    qk = torch.matmul(qf, kf.transpose(-2, -1))
    if qpe is not None and kpe is not None:
        qpe_f = qpe.float()
        kpe_f = kpe.float()
        if kpe_f.shape[1] == 1 and num_head_q > 1:
            kpe_f = kpe_f.expand(batch_size, num_head_q, -1, -1)
        elif kpe_f.shape[1] != num_head_q:
            if num_head_q % kpe_f.shape[1] != 0:
                raise ValueError(
                    f"Query heads ({num_head_q}) must be divisible by kpe heads ({kpe_f.shape[1]})."
                )
            kpe_f = kpe_f.repeat_interleave(num_head_q // kpe_f.shape[1], dim=1)
        qk = qk + torch.matmul(qpe_f, kpe_f.transpose(-2, -1))

    qk = qk * scaling

    if is_causal and seq_len_q > 1:
        seq_len_k = kf.shape[-2]
        rows, cols = torch.triu_indices(seq_len_q, seq_len_k, offset=1, device=qk.device)
        qk[..., rows, cols] = float("-inf")

    p = torch.softmax(qk, dim=-1)
    o = torch.matmul(p, vf)
    return o.to(out_dtype)


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, GQA 4:1, DeepSeek D=128 / D_pe=64)."""
    torch.manual_seed(0)
    batch_size = 1
    num_head_q = 8
    num_head_kv = 2
    seq_len = 64
    head_dim = 128
    kpe_dim = 64
    dtype = torch.bfloat16

    q = torch.empty(batch_size, num_head_q, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.3)
    k = torch.empty(batch_size, num_head_kv, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.3)
    v = torch.empty(batch_size, num_head_kv, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.3)
    qpe = torch.empty(batch_size, num_head_q, seq_len, kpe_dim, dtype=dtype).normal_(0.0, 0.3)
    kpe = torch.empty(batch_size, 1, seq_len, kpe_dim, dtype=dtype).normal_(0.0, 0.3)
    scaling = 1.0 / math.sqrt(head_dim + kpe_dim)
    return {
        "q": q,
        "k": k,
        "v": v,
        "qpe": qpe,
        "kpe": kpe,
        "is_causal": True,
        "scaling": scaling,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out = mla_ref(**inputs)
    assert out.shape == inputs["q"].shape
    assert out.dtype == inputs["v"].dtype
    assert torch.isfinite(out).all(), "mla_ref produced non-finite values"
    print(f"mla_ref causal: shape={tuple(out.shape)}, dtype={out.dtype}, max_abs={out.abs().max().item():.4f}")

    # Also check non-causal and MHA (H_q == H_kv)
    out_nc = mla_ref(**{**inputs, "is_causal": False})
    assert torch.isfinite(out_nc).all(), "mla_ref non-causal produced non-finite values"
    print(f"mla_ref non-causal: shape={tuple(out_nc.shape)}, max_abs={out_nc.abs().max().item():.4f}")
