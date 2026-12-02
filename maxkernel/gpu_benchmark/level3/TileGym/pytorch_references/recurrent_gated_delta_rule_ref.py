"""PyTorch reference for TileGym recurrent Gated Delta Rule (`ops/cutile/recurrent_gated_delta_rule.py`).

Implements the sequential (decode/short-sequence) Gated Delta Rule recurrence (matching
`tests/ops/test_recurrent_gated_delta_rule.py`, adapted from Qwen3-Next):
    For t = 0, ..., T - 1:
        S_t = exp(g_t) * S_{t-1}
        kv_mem = sum_k S_t[k, :] * k_t[k]
        delta = (v_t - kv_mem) * beta_t
        S_t = S_t + k_t[:, None] * delta[None, :]
        o_t = sum_k S_t[k, :] * (q_t[k] / sqrt(K))

Tensor shapes:
    query:         (B, T, H, K)
    key:           (B, T, H, K)
    value:         (B, T, H, V)
    g:             (B, T, H)        negative log-decay
    beta:          (B, T, H)        step size in (0, 1)
    initial_state: (B, H, K, V)     optional fp32 initial state
    returns:       `(core_attn_out, last_recurrent_state)` where `core_attn_out` has
                   shape `(B, T, H, V)` in `query.dtype` and `last_recurrent_state` has
                   shape `(B, H, K, V)` in `float32` (or `None` if `output_final_state=False`).

Precision & TileGym notes:
    - Recurrence and state accumulation run in `float32`.
    - Optional `use_qk_l2norm_in_kernel=True` applies `x * rsqrt(sum(x^2) + 1e-6)`.
    - TileGym test tolerances (`tests/ops/test_recurrent_gated_delta_rule.py`):
      fp32: `atol=1e-4, rtol=1e-3`; bf16: `atol=2e-3, rtol=5e-3`.
"""

from typing import Optional

import torch


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def recurrent_gated_delta_rule_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference recurrent Gated Delta Rule forward pass in pure PyTorch."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query.float(), dim=-1, eps=1e-6)
        key = _l2norm(key.float(), dim=-1, eps=1e-6)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1.0 / (k_head_dim**0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, device=value.device, dtype=value.dtype
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, device=value.device, dtype=value.dtype)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, T=16 with initial/final state + L2 norm)."""
    torch.manual_seed(0)
    b, t, h, k, v = 2, 16, 4, 64, 64
    dtype = torch.bfloat16

    query = torch.randn(b, t, h, k, dtype=dtype) * 0.1
    key = torch.randn(b, t, h, k, dtype=dtype) * 0.1
    value = torch.randn(b, t, h, v, dtype=dtype) * 0.1
    g = -torch.abs(torch.randn(b, t, h, dtype=dtype)) * 0.5
    beta = torch.sigmoid(torch.randn(b, t, h, dtype=dtype))
    initial_state = torch.randn(b, h, k, v, dtype=torch.float32) * 0.01
    return {
        "query": query,
        "key": key,
        "value": value,
        "g": g,
        "beta": beta,
        "initial_state": initial_state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out, state = recurrent_gated_delta_rule_ref(**inputs)
    assert out.shape == inputs["value"].shape and out.dtype == inputs["query"].dtype
    assert state is not None and state.shape == inputs["initial_state"].shape and state.dtype == torch.float32
    assert torch.isfinite(out).all(), "recurrent_gated_delta_rule_ref output has non-finite values"
    assert torch.isfinite(state).all(), "recurrent_gated_delta_rule_ref state has non-finite values"
    print(
        f"recurrent_gated_delta_rule_ref (T=16): out.shape={tuple(out.shape)} ({out.dtype}), "
        f"max_abs={out.abs().max().item():.4f}; state.shape={tuple(state.shape)} ({state.dtype}), "
        f"max_abs={state.abs().max().item():.4f}"
    )

    # Also verify single-token cached decode (T=1)
    decode_inputs = {
        "query": inputs["query"][:, :1],
        "key": inputs["key"][:, :1],
        "value": inputs["value"][:, :1],
        "g": inputs["g"][:, :1],
        "beta": inputs["beta"][:, :1],
        "initial_state": inputs["initial_state"],
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    out_dec, state_dec = recurrent_gated_delta_rule_ref(**decode_inputs)
    assert out_dec.shape == decode_inputs["value"].shape
    assert torch.isfinite(out_dec).all() and torch.isfinite(state_dec).all()
    print(f"recurrent_gated_delta_rule_ref (T=1 decode): max_abs={out_dec.abs().max().item():.4f}")
