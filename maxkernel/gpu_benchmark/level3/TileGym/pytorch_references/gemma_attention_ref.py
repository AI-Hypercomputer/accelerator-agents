"""PyTorch reference for TileGym Gemma Attention (`ops/cutile/gemma_attention.py`).

Computes Grouped-Query Attention with optional Gemma-2 logit soft-capping, sliding-window
masking, and causal masking:
    S = scaling * (Q @ K^T)
    if soft_cap is not None:
        S = soft_cap * tanh(S / soft_cap)       # applied BEFORE masking
    mask out positions where:
        (is_causal and k_pos > q_pos) or (window_size > 0 and |k_pos - q_pos| > window_size)
    P = softmax(S, dim=-1)
    O = P @ V

Tensor shapes (BNSD layout):
    q:   (B, H_q,  S, D)
    k:   (B, H_kv, S, D)   (H_q % H_kv == 0)
    v:   (B, H_kv, S, D)
    out: (B, H_q,  S, D)   in `q.dtype`

Precision notes:
    - Scores, soft-cap, masking (`-inf`), softmax, and output accumulation are performed
      in `float32`, then cast back to `q.dtype`.
    - TileGym tests fp16, bf16, and fp32 with `atol=1e-2, rtol=1e-2`.
"""

import math
from typing import Optional

import torch


def gemma_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: Optional[float] = None,
    window_size: int = 0,
    soft_cap: Optional[float] = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Reference Gemma attention forward pass with GQA, soft-cap, and sliding window."""
    out_dtype = q.dtype
    _, num_heads_q, seq_len_q, head_dim = q.shape
    num_heads_kv = k.shape[1]
    seq_len_kv = k.shape[2]

    if scaling is None:
        scaling = 1.0 / math.sqrt(head_dim)

    qf = q.float()
    kf = k.float()
    vf = v.float()

    if num_heads_q != num_heads_kv:
        if num_heads_q % num_heads_kv != 0:
            raise ValueError(
                f"Query heads ({num_heads_q}) must be divisible by KV heads ({num_heads_kv})."
            )
        group_size = num_heads_q // num_heads_kv
        kf = kf.repeat_interleave(group_size, dim=1)
        vf = vf.repeat_interleave(group_size, dim=1)

    logits = torch.einsum("bnid,bnjd->bnij", qf, kf) * scaling

    # Soft-cap MUST be applied before masking so masked positions remain -inf.
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap

    mask = None
    q_pos = torch.arange(seq_len_q, device=q.device).unsqueeze(1)
    k_pos = torch.arange(seq_len_kv, device=q.device).unsqueeze(0)

    if is_causal:
        mask = k_pos > q_pos
    if window_size > 0:
        window_mask = (k_pos - q_pos).abs() > window_size
        mask = window_mask if mask is None else (mask | window_mask)

    if mask is not None:
        logits = logits.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("bnij,bnjd->bnid", probs, vf)
    return out.to(out_dtype)


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, 3:1 GQA, causal + sliding window + soft cap)."""
    torch.manual_seed(0)
    batch_size = 1
    num_heads_q = 12
    num_heads_kv = 4
    seq_len = 128
    head_dim = 64
    dtype = torch.bfloat16

    q = torch.empty(batch_size, num_heads_q, seq_len, head_dim, dtype=dtype).normal_(0.1, 0.5)
    k = torch.empty(batch_size, num_heads_kv, seq_len, head_dim, dtype=dtype).normal_(0.1, 0.5)
    v = torch.empty(batch_size, num_heads_kv, seq_len, head_dim, dtype=dtype).normal_(0.1, 0.5)
    scaling = 1.0 / math.sqrt(head_dim)
    return {
        "q": q,
        "k": k,
        "v": v,
        "scaling": scaling,
        "window_size": 64,
        "soft_cap": 30.0,
        "is_causal": True,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out = gemma_attention_ref(**inputs)
    assert out.shape == inputs["q"].shape
    assert out.dtype == inputs["q"].dtype
    assert torch.isfinite(out).all(), "gemma_attention_ref produced non-finite values"
    print(
        f"gemma_attention_ref (causal+window+softcap): shape={tuple(out.shape)}, "
        f"dtype={out.dtype}, max_abs={out.abs().max().item():.4f}"
    )

    # Also verify non-causal with soft_cap + window, and global causal without soft_cap
    out_nc = gemma_attention_ref(**{**inputs, "is_causal": False})
    out_global = gemma_attention_ref(**{**inputs, "window_size": 0, "soft_cap": None})
    assert torch.isfinite(out_nc).all() and torch.isfinite(out_global).all()
    print(
        f"gemma_attention_ref (non-causal): max_abs={out_nc.abs().max().item():.4f}; "
        f"(global, no soft_cap): max_abs={out_global.abs().max().item():.4f}"
    )
