"""PyTorch reference for TileGym Flash Multi-Head Attention (`ops/cutile/attention.py`).

Computes scaled dot-product attention with Grouped-Query Attention (GQA) and optional
causal masking, supporting both forward inference and backward training gradients
(`dq`, `dk`, `dv`):
    S = scaling * (Q @ K^T)
    if is_causal: mask positions with k_pos > q_pos + (S_kv - S_qo)
    O = softmax(S, dim=-1) @ V

Tensor shapes (BNSD layout):
    q:   (B, H_q,  S_qo, D)
    k:   (B, H_kv, S_kv, D)    (H_q % H_kv == 0; S_kv >= S_qo when is_causal=True)
    v:   (B, H_kv, S_kv, D)
    out: (B, H_q,  S_qo, D)    in `q.dtype`

Precision & TileGym notes:
    - Matches `tests/ops/test_attention.py` and `tests/ops/experimental/test_attention_backward.py`
      (`F.scaled_dot_product_attention` with `repeat_interleave` for GQA so autograd sums
      `dk`/`dv` across shared KV head groups).
    - TileGym's cuTile `tile_fmha` automatically dispatches to `_FlashAttentionFunction`
      (LSE-saving forward + backward) when grad is enabled and any of `q, k, v` requires grad.
    - TileGym tests bf16/fp16 (and fp8_e5m2 in fwd) with `atol=5e-2, rtol=1e-2`
      (fwd perf `rtol=2e-2`; LLM perf `atol=1e-2, rtol=1e-2`; bwd `atol=5e-2, rtol=1e-2`).
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


def fmha_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: Optional[float] = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Differentiable reference FMHA forward pass (supports MHA, GQA, MQA, and S_kv >= S_qo)."""
    _, num_heads_q, seq_len_q, head_dim = q.shape
    num_heads_kv, seq_len_kv = k.shape[1], k.shape[2]

    if scaling is None:
        scaling = 1.0 / math.sqrt(head_dim)

    if num_heads_q != num_heads_kv:
        if num_heads_q % num_heads_kv != 0:
            raise ValueError(
                f"Query heads ({num_heads_q}) must be divisible by KV heads ({num_heads_kv})."
            )
        group_size = num_heads_q // num_heads_kv
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)

    if is_causal and seq_len_q != seq_len_kv:
        if seq_len_kv < seq_len_q:
            raise ValueError(
                f"Causal FMHA requires S_kv ({seq_len_kv}) >= S_qo ({seq_len_q})."
            )
        input_pos = seq_len_kv - seq_len_q
        q_pos = torch.arange(seq_len_q, device=q.device).unsqueeze(1) + input_pos
        k_pos = torch.arange(seq_len_kv, device=q.device).unsqueeze(0)
        attn_mask = k_pos <= q_pos
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scaling
        )

    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=None, dropout_p=0.0, is_causal=is_causal, scale=scaling
    )


def fmha_bwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    scaling: Optional[float] = None,
    is_causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference FMHA backward pass via `torch.autograd.grad`. Returns `(dq, dk, dv)`."""
    q_req = q.detach().clone().requires_grad_(True)
    k_req = k.detach().clone().requires_grad_(True)
    v_req = v.detach().clone().requires_grad_(True)
    out = fmha_ref(q_req, k_req, v_req, scaling=scaling, is_causal=is_causal)
    dq, dk, dv = torch.autograd.grad(out, (q_req, k_req, v_req), grad_outputs=do)
    return dq, dk, dv


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, 2:1 GQA, irregular seq_len=127)."""
    torch.manual_seed(0)
    batch_size = 2
    num_heads_q = 8
    num_heads_kv = 4
    seq_len = 127
    head_dim = 64
    dtype = torch.bfloat16

    q = torch.empty(batch_size, num_heads_q, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.5)
    k = torch.empty(batch_size, num_heads_kv, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.5)
    v = torch.empty(batch_size, num_heads_kv, seq_len, head_dim, dtype=dtype).normal_(0.0, 0.5)
    scaling = 1.0 / math.sqrt(head_dim)
    return {
        "q": q,
        "k": k,
        "v": v,
        "scaling": scaling,
        "is_causal": True,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out = fmha_ref(**inputs)
    assert out.shape == inputs["q"].shape
    assert out.dtype == inputs["q"].dtype
    assert torch.isfinite(out).all(), "fmha_ref produced non-finite forward output"
    print(f"fmha_ref fwd: shape={tuple(out.shape)}, dtype={out.dtype}, max_abs={out.abs().max().item():.4f}")

    torch.manual_seed(1)
    do = torch.randn_like(out)
    dq, dk, dv = fmha_bwd_ref(
        inputs["q"], inputs["k"], inputs["v"], do, scaling=inputs["scaling"], is_causal=inputs["is_causal"]
    )
    for name, grad, orig in (("dq", dq, inputs["q"]), ("dk", dk, inputs["k"]), ("dv", dv, inputs["v"])):
        assert grad.shape == orig.shape, f"{name} shape mismatch"
        assert grad.dtype == orig.dtype, f"{name} dtype mismatch"
        assert torch.isfinite(grad).all(), f"{name} has non-finite values"
        assert grad.abs().max().item() > 0.0, f"{name} is all zero"
        print(f"fmha_bwd_ref {name}: shape={tuple(grad.shape)}, max_abs={grad.abs().max().item():.4f}")

    # Also verify non-causal MHA backward
    q_mha = inputs["q"][:, :4]
    k_mha = inputs["k"]
    v_mha = inputs["v"]
    out_nc = fmha_ref(q_mha, k_mha, v_mha, scaling=inputs["scaling"], is_causal=False)
    dq_nc, dk_nc, dv_nc = fmha_bwd_ref(
        q_mha, k_mha, v_mha, torch.randn_like(out_nc), scaling=inputs["scaling"], is_causal=False
    )
    assert all(torch.isfinite(t).all() and t.abs().max().item() > 0.0 for t in (out_nc, dq_nc, dk_nc, dv_nc))
    print(f"fmha_ref non-causal MHA: out.max_abs={out_nc.abs().max().item():.4f}")
