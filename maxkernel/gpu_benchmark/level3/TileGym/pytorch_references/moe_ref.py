"""PyTorch reference for TileGym moe (fused_moe: top-k routed SwiGLU Mixture-of-Experts).

Computes the full inference MoE MLP pipeline for each token t and its top-k selected experts:
    gate[t, k] = hidden_states[t] @ w1_gate[e]^T
    up[t, k]   = hidden_states[t] @ w1_up[e]^T
    inter      = silu(gate[t, k]) * up[t, k]
    out[t]     = sum_k topk_weights[t, k] * (inter @ w2[e]^T)

where e = topk_ids[t, k] and w1 is concatenated as [w1_gate | w1_up] along dim 1.

Shapes:
    hidden_states: (num_tokens, hidden_size)
    w1:            (n_experts, 2 * intermediate_size, hidden_size)
    w2:            (n_experts, hidden_size, intermediate_size)
    topk_weights:  (num_tokens, top_k)
    topk_ids:      (num_tokens, top_k), integer expert indices in [0, n_experts)
    output:        (num_tokens, hidden_size), same dtype as hidden_states

Precision:
    Accumulates projections, SiLU gating, and weighted reduction in float32, then
    casts the final output back to hidden_states.dtype (matching cuTile/tilecpp
    float32 GEMM accumulation and silu_and_mul epilogue).
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def moe_ref(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch reference for TileGym fused_moe (inference, forward-only)."""
    num_tokens, hidden_size = hidden_states.shape
    n_experts, intermediate_size_x2, w1_k = w1.shape
    if intermediate_size_x2 % 2 != 0:
        raise ValueError(f"w1.shape[1] must be even (2 * intermediate_size), got {intermediate_size_x2}")
    intermediate_size = intermediate_size_x2 // 2
    if w1_k != hidden_size:
        raise ValueError(f"Hidden size mismatch: hidden_states has {hidden_size}, w1 has {w1_k}")
    output_size = w2.shape[1]

    w1_gate = w1[:, :intermediate_size, :].float()  # (E, I, H)
    w1_up = w1[:, intermediate_size:, :].float()  # (E, I, H)
    w2_f = w2.float()  # (E, H_out, I)
    x_f = hidden_states.float()  # (T, H)
    weights_f = topk_weights.float()  # (T, K)

    out_f = torch.zeros((num_tokens, output_size), dtype=torch.float32, device=hidden_states.device)

    for expert_idx in range(n_experts):
        token_idx, k_idx = (topk_ids == expert_idx).nonzero(as_tuple=True)
        if token_idx.numel() == 0:
            continue
        x_e = x_f[token_idx]  # (m, H)
        gate = x_e @ w1_gate[expert_idx].t()  # (m, I)
        up = x_e @ w1_up[expert_idx].t()  # (m, I)
        inter = F.silu(gate) * up  # (m, I)
        expert_out = inter @ w2_f[expert_idx].t()  # (m, H_out)
        w_e = weights_f[token_idx, k_idx].unsqueeze(-1)  # (m, 1)
        out_f.index_add_(0, token_idx, expert_out * w_e)

    return out_f.to(hidden_states.dtype)


def get_inputs(
    num_tokens: int = 32,
    hidden_size: int = 256,
    moe_intermediate_size: int = 128,
    n_experts: int = 8,
    top_k: int = 2,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic CPU inputs matching TileGym test_moe.py."""
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=dtype) * 0.5
    w1 = torch.randn(n_experts, moe_intermediate_size * 2, hidden_size, dtype=dtype) * 0.1
    w2 = torch.randn(n_experts, hidden_size, moe_intermediate_size, dtype=dtype) * 0.1
    topk_ids = torch.randint(0, n_experts, (num_tokens, top_k), dtype=torch.long)
    topk_weights = torch.softmax(torch.randn(num_tokens, top_k, dtype=torch.float32), dim=-1).to(dtype)
    return hidden_states, w1, w2, topk_weights, topk_ids


if __name__ == "__main__":
    hidden_states, w1, w2, topk_weights, topk_ids = get_inputs()
    out = moe_ref(hidden_states, w1, w2, topk_weights, topk_ids)
    assert out.shape == hidden_states.shape, f"Unexpected shape: {out.shape}"
    assert out.dtype == hidden_states.dtype, f"Unexpected dtype: {out.dtype}"
    assert torch.isfinite(out).all(), "Output contains non-finite values"
    assert out.abs().max().item() > 0.0, "Output is identically zero"

    # Cross-check against direct per-token reference loop from TileGym test_moe.py
    inter_dim = w1.shape[1] // 2
    ref_loop = torch.zeros_like(out, dtype=torch.float32)
    for t in range(hidden_states.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k].item())
            g = hidden_states[t].float() @ w1[e, :inter_dim].float().t()
            u = hidden_states[t].float() @ w1[e, inter_dim:].float().t()
            ref_loop[t] += (F.silu(g) * u) @ w2[e].float().t() * topk_weights[t, k].float()
    torch.testing.assert_close(out.float(), ref_loop.to(out.dtype).float(), rtol=1e-2, atol=1e-2)
    print(f"moe_ref OK: shape={tuple(out.shape)}, dtype={out.dtype}, max_abs={out.abs().max().item():.6f}")
