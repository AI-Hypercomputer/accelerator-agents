"""PyTorch reference for TileGym chunked Gated Delta Rule (`ops/cutile/chunk_gated_delta_rule.py`).

Implements the WY-representation chunkwise Gated Delta Rule forward pass (matching
`tests/ops/test_chunk_gated_delta_rule.py`, adapted from Qwen3-Next):
    For each timestep t (equivalent sequential recurrence):
        S_t = exp(g_t) * S_{t-1}
        S_t = S_t + k_t (beta_t * (v_t - S_t^T k_t))^T
        o_t = (q_t / sqrt(K))^T S_t

    In chunked form (chunk size C):
        g_cum = chunk_cumsum(g)
        A = (I + strict_tril(diag(beta) * (K @ K^T) * exp(g_cum_i - g_cum_j)))^{-1}
        U = A @ (beta * V),   W = A @ (beta * exp(g_cum) * K)
        For each chunk i:
            v_new = U_i - W_i @ S_{i-1}
            O_i = (Q_i * exp(g_cum_i)) @ S_{i-1} + tril((Q_i @ K_i^T) * decay_i) @ v_new
            S_i = exp(g_cum_i[-1]) * S_{i-1} + (K_i * exp(g_cum_i[-1] - g_cum_i))^T @ v_new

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
    - All chunked triangular-solve, attention, and state accumulation run in `float32`.
    - Optional `use_qk_l2norm_in_kernel=True` applies `x * rsqrt(sum(x^2) + 1e-6)`.
    - TileGym test tolerances (`tests/ops/test_chunk_gated_delta_rule.py`):
      bf16: `atol=2e-3, rtol=5e-3` (state `atol=3e-3` on correlated keys);
      fp32: `atol=1e-3, rtol=2e-3`.
"""

from typing import Optional

import torch
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def chunk_gated_delta_rule_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference chunked Gated Delta Rule forward pass in pure PyTorch."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query.float(), dim=-1, eps=1e-6)
        key = _l2norm(key.float(), dim=-1, eps=1e-6)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size

    scale = 1.0 / (k_head_dim**0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    num_chunks = total_sequence_length // chunk_size
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, num_chunks, chunk_size)

    mask_upper_incl = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    g = g.cumsum(dim=-1)
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float().tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_upper_incl, 0.0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value_wy = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    last_recurrent_state = (
        value_wy.new_zeros((batch_size, num_heads, k_head_dim, v_head_dim))
        if initial_state is None
        else initial_state.to(value_wy)
    )
    core_attn_out = torch.zeros_like(value_wy)
    mask_upper_strict = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1
    )

    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value_wy[:, :, i]
        attn_i = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill(mask_upper_strict, 0.0)
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_sequence_length, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16, unaligned T=100, chunk_size=64, with state)."""
    torch.manual_seed(0)
    b, t, h, k, v = 2, 100, 4, 64, 64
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
        "chunk_size": 64,
        "initial_state": initial_state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out, state = chunk_gated_delta_rule_ref(**inputs)
    assert out.shape == inputs["value"].shape and out.dtype == inputs["query"].dtype
    assert state is not None and state.shape == inputs["initial_state"].shape and state.dtype == torch.float32
    assert torch.isfinite(out).all(), "chunk_gated_delta_rule_ref output has non-finite values"
    assert torch.isfinite(state).all(), "chunk_gated_delta_rule_ref state has non-finite values"
    print(
        f"chunk_gated_delta_rule_ref: out.shape={tuple(out.shape)} ({out.dtype}), "
        f"max_abs={out.abs().max().item():.4f}; state.shape={tuple(state.shape)} ({state.dtype}), "
        f"max_abs={state.abs().max().item():.4f}"
    )

    out_nostate, state_none = chunk_gated_delta_rule_ref(
        **{**inputs, "initial_state": None, "output_final_state": False, "use_qk_l2norm_in_kernel": False}
    )
    assert state_none is None and torch.isfinite(out_nostate).all()
    print(f"chunk_gated_delta_rule_ref (no state / no l2norm): max_abs={out_nostate.abs().max().item():.4f}")
