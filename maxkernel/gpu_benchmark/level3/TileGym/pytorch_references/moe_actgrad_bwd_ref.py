"""PyTorch reference for TileGym moe_actgrad_bwd (fused MoE down-proj + activation backward).

The kernel is backward-only. It corresponds to the forward pass:
    y1[m]      = act_fwd(h[m])
    a_prime[m] = y1[m] * s[m]
    out[t]     = sum_{m: x_gather_idx[m] == t} a_prime[m] @ w2[expert(m)]

where s[m] = topk_scores[s_scatter_idx[m]] and grouped token indices m in
[expert_frequency_offset[e], expert_frequency_offset[e+1]) belong to expert e.

Given upstream output gradient dout (T, H), moe_actgrad_bwd computes:
    1. dy1[m]     = dout[x_gather_idx[m]] @ w2[e]^T        (grouped GEMM, float32)
    2. dh[m]      = act_bwd(h[m], dy1[m]) * s[m]           (gradient w.r.t. h, cast to h.dtype)
    3. a_prime[m] = act_fwd(h[m]) * s[m]                   (score-weighted activation, cast to h.dtype)
    4. ds[m]      = sum_j(dy1[m, j] * act_fwd(h[m])[j])    (routing-score gradient, float32)

Supported activation_type values:
    GLU (h has shape (TK, 2*I), split [gate | up]): "swiglu", "geglu", "reglu"
    Non-GLU (h has shape (TK, I)):                  "silu", "relu", "gelu", "relu_sq"

Shapes:
    dout:                    (T, H)
    h:                       (T * K, 2 * I) for GLU or (T * K, I) for non-GLU
    w2:                      (E, I, H)
    topk_scores:             (T * K,), float32
    s_scatter_idx:           (T * K,), int32
    expert_frequency_offset: (E + 1,), int32
    x_gather_idx:            (T * K,), int32
    Returns:
        dh:      same shape and dtype as h
        a_prime: (T * K, I), dtype h.dtype
        ds:      (T * K,), dtype float32

Precision:
    All GEMM and activation arithmetic is performed in float32; dh and a_prime are cast
    back to h.dtype, while ds remains float32 (matching TileGym test_moe_actgrad_bwd.py).
"""

from typing import Tuple

import torch
import torch.nn.functional as F

_GLU_ACTIVATIONS = frozenset({"swiglu", "geglu", "reglu"})
_NON_GLU_ACTIVATIONS = frozenset({"silu", "relu", "gelu", "relu_sq"})
_ALL_ACTIVATIONS = _GLU_ACTIVATIONS | _NON_GLU_ACTIVATIONS

_INV_SQRT_2 = 0.7071067811865475
_INV_SQRT_2_PI = 0.3989422804014327
_SQRT_2_OVER_PI = 0.7978845608028654


def _gelu_tanh_with_derivative(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return tanh-approximate GELU and its derivative in float32."""
    tanh_arg = _SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)
    tanh_val = torch.tanh(tanh_arg)
    gelu = 0.5 * x * (1.0 + tanh_val)
    gelu_prime = 0.5 * (1.0 + tanh_val) + (
        0.5 * x * (1.0 - tanh_val * tanh_val) * _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x * x)
    )
    return gelu, gelu_prime


def _apply_activation_fwd(
    h_f: torch.Tensor,
    intermediate_dim: int,
    activation_type: str,
    geglu_tanh_approx: bool = False,
) -> torch.Tensor:
    """Compute forward activation y1 = act_fwd(h_f) in float32."""
    if activation_type in _GLU_ACTIVATIONS:
        g = h_f[:, :intermediate_dim]
        u = h_f[:, intermediate_dim:]
        if activation_type == "swiglu":
            return F.silu(g) * u
        if activation_type == "geglu":
            approx = "tanh" if geglu_tanh_approx else "none"
            return F.gelu(g, approximate=approx) * u
        return F.relu(g) * u  # reglu

    if activation_type == "silu":
        return F.silu(h_f)
    if activation_type == "relu":
        return F.relu(h_f)
    if activation_type == "gelu":
        return F.gelu(h_f, approximate="none")
    if activation_type == "relu_sq":
        r = F.relu(h_f)
        return r * r
    raise ValueError(f"Unsupported activation_type: {activation_type!r}")


def moe_actgrad_fwd_ref(
    h: torch.Tensor,
    w2: torch.Tensor,
    topk_scores: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    num_tokens: int,
    activation_type: str = "swiglu",
    geglu_tanh_approx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass corresponding to moe_actgrad_bwd.

    Returns:
        out:     (num_tokens, H), float32
        a_prime: (TK, I), float32
    """
    if activation_type not in _ALL_ACTIVATIONS:
        raise ValueError(f"Unsupported activation_type: {activation_type!r}")
    num_experts, intermediate_dim, hidden_dim = w2.shape
    s = topk_scores.float()[s_scatter_idx.long()]  # (TK,)
    y1 = _apply_activation_fwd(h.float(), intermediate_dim, activation_type, geglu_tanh_approx=geglu_tanh_approx)
    a_prime = y1 * s.unsqueeze(1)  # (TK, I)

    out = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=h.device)
    for e in range(num_experts):
        e_start = int(expert_frequency_offset[e].item())
        e_end = int(expert_frequency_offset[e + 1].item())
        if e_start >= e_end:
            continue
        orig = x_gather_idx[e_start:e_end].long()
        expert_out = a_prime[e_start:e_end] @ w2[e].float()  # (nm, H)
        out = out.index_add(0, orig, expert_out)
    return out, a_prime


def moe_actgrad_bwd_ref(
    dout: torch.Tensor,
    h: torch.Tensor,
    w2: torch.Tensor,
    topk_scores: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    activation_type: str = "swiglu",
    geglu_tanh_approx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for TileGym moe_actgrad_bwd.

    Returns:
        dh:      (TK, 2*I) for GLU or (TK, I) for non-GLU, dtype h.dtype
        a_prime: (TK, I), dtype h.dtype
        ds:      (TK,), dtype float32
    """
    if activation_type not in _ALL_ACTIVATIONS:
        raise ValueError(f"Unsupported activation_type: {activation_type!r}")

    num_experts, intermediate_dim, _ = w2.shape
    total_tokens = h.shape[0]
    dtype = h.dtype
    device = h.device
    is_glu = activation_type in _GLU_ACTIVATIONS
    actual_n_dim = intermediate_dim * 2 if is_glu else intermediate_dim

    s = topk_scores[s_scatter_idx.long()].float()  # (TK,)

    dh = torch.zeros((total_tokens, actual_n_dim), device=device, dtype=dtype)
    a_prime = torch.zeros((total_tokens, intermediate_dim), device=device, dtype=dtype)
    ds = torch.zeros((total_tokens,), device=device, dtype=torch.float32)

    for e in range(num_experts):
        e_start = int(expert_frequency_offset[e].item())
        e_end = int(expert_frequency_offset[e + 1].item())
        if e_start >= e_end:
            continue

        orig = x_gather_idx[e_start:e_end].long()
        dout_e = dout[orig].float()  # (nm, H)
        w2_e = w2[e].float()  # (I, H)
        dy1 = dout_e @ w2_e.t()  # (nm, I)
        s_e = s[e_start:e_end].unsqueeze(1)  # (nm, 1)

        if is_glu:
            g = h[e_start:e_end, :intermediate_dim].float()
            u = h[e_start:e_end, intermediate_dim:].float()

            if activation_type == "swiglu":
                sig_g = torch.sigmoid(g)
                silu_g = g * sig_g
                fwd = silu_g * u
                dg = dy1 * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
                du = dy1 * silu_g
            elif activation_type == "geglu":
                if geglu_tanh_approx:
                    gelu_g, gelu_prime = _gelu_tanh_with_derivative(g)
                else:
                    erf_val = torch.erf(g * _INV_SQRT_2)
                    gelu_g = 0.5 * g * (1.0 + erf_val)
                    pdf = _INV_SQRT_2_PI * torch.exp(-0.5 * g * g)
                    gelu_prime = 0.5 * (1.0 + erf_val) + g * pdf
                fwd = gelu_g * u
                dg = dy1 * u * gelu_prime
                du = dy1 * gelu_g
            else:  # reglu
                relu_g = torch.clamp(g, min=0.0)
                fwd = relu_g * u
                dg = dy1 * u * (g > 0).float()
                du = dy1 * relu_g

            ds[e_start:e_end] = (dy1 * fwd).sum(dim=1)
            dh[e_start:e_end, :intermediate_dim] = (dg * s_e).to(dtype)
            dh[e_start:e_end, intermediate_dim:] = (du * s_e).to(dtype)
            a_prime[e_start:e_end] = (fwd * s_e).to(dtype)
        else:
            h_e = h[e_start:e_end].float()

            if activation_type == "silu":
                sig_z = torch.sigmoid(h_e)
                fwd = h_e * sig_z
                dh_r = dy1 * (sig_z * (1.0 + h_e * (1.0 - sig_z)))
            elif activation_type == "relu":
                fwd = torch.clamp(h_e, min=0.0)
                dh_r = dy1 * (h_e > 0).float()
            elif activation_type == "gelu":
                erf_val = torch.erf(h_e * _INV_SQRT_2)
                fwd = 0.5 * h_e * (1.0 + erf_val)
                pdf = _INV_SQRT_2_PI * torch.exp(-0.5 * h_e * h_e)
                dh_r = dy1 * (0.5 * (1.0 + erf_val) + h_e * pdf)
            else:  # relu_sq
                relu_h = torch.clamp(h_e, min=0.0)
                fwd = relu_h * relu_h
                dh_r = dy1 * 2.0 * relu_h

            ds[e_start:e_end] = (dy1 * fwd).sum(dim=1)
            dh[e_start:e_end] = (dh_r * s_e).to(dtype)
            a_prime[e_start:e_end] = (fwd * s_e).to(dtype)

    return dh, a_prime, ds


def get_inputs(
    num_tokens: int = 32,
    hidden_dim: int = 128,
    intermediate_dim: int = 64,
    num_experts: int = 8,
    top_k: int = 2,
    activation_type: str = "swiglu",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic CPU inputs matching TileGym test_moe_actgrad_bwd.py."""
    torch.manual_seed(0)
    topk_indices = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
    flat_indices = topk_indices.view(-1)
    expert_freq = flat_indices.bincount(minlength=num_experts).int()
    expert_frequency_offset = torch.cat([torch.zeros(1, dtype=torch.int32), expert_freq.cumsum(0).int()])
    s_scatter_idx = flat_indices.argsort().int()
    x_gather_idx = (s_scatter_idx // top_k).int()
    topk_scores = torch.softmax(torch.randn(num_tokens, top_k, dtype=torch.float32), dim=-1).flatten().contiguous()

    total_tokens = num_tokens * top_k
    is_glu = activation_type in _GLU_ACTIVATIONS
    w2 = torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=dtype) * 0.1
    dout = torch.randn(num_tokens, hidden_dim, dtype=dtype)
    h = torch.randn(total_tokens, intermediate_dim * (2 if is_glu else 1), dtype=dtype)
    return dout, h, w2, topk_scores, s_scatter_idx, expert_frequency_offset, x_gather_idx


if __name__ == "__main__":
    dout, h, w2, topk_scores, s_scatter_idx, expert_frequency_offset, x_gather_idx = get_inputs()
    dh, a_prime, ds = moe_actgrad_bwd_ref(
        dout, h, w2, topk_scores, s_scatter_idx, expert_frequency_offset, x_gather_idx, activation_type="swiglu"
    )
    for name, t in (("dh", dh), ("a_prime", a_prime), ("ds", ds)):
        assert torch.isfinite(t).all(), f"{name} contains non-finite values"
        assert t.abs().max().item() > 0.0, f"{name} is identically zero"
    assert dh.shape == h.shape and dh.dtype == h.dtype
    assert a_prime.shape == (h.shape[0], w2.shape[1]) and a_prime.dtype == h.dtype
    assert ds.shape == (h.shape[0],) and ds.dtype == torch.float32

    # Verify all 7 activations against torch.autograd on moe_actgrad_fwd_ref in float32
    for act in ("swiglu", "geglu", "reglu", "silu", "relu", "gelu", "relu_sq"):
        inputs_f32 = get_inputs(activation_type=act, dtype=torch.float32)
        dout_a, h_a, w2_a, scores_a, s_idx_a, efo_a, x_idx_a = inputs_f32
        dh_c, a_prime_c, ds_c = moe_actgrad_bwd_ref(
            dout_a, h_a, w2_a, scores_a, s_idx_a, efo_a, x_idx_a, activation_type=act
        )
        h_p = h_a.detach().clone().requires_grad_(True)
        scores_p = scores_a.detach().clone().requires_grad_(True)
        out_p, a_prime_p = moe_actgrad_fwd_ref(
            h_p, w2_a, scores_p, s_idx_a, efo_a, x_idx_a, num_tokens=dout_a.shape[0], activation_type=act
        )
        dh_auto, dscores_auto = torch.autograd.grad(out_p, (h_p, scores_p), grad_outputs=dout_a)
        ds_auto = dscores_auto[s_idx_a.long()]
        torch.testing.assert_close(dh_c, dh_auto, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(a_prime_c, a_prime_p.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ds_c, ds_auto, rtol=1e-4, atol=1e-4)

    print(
        f"moe_actgrad_bwd_ref OK (all 7 activations verified vs autograd): "
        f"dh={tuple(dh.shape)} max_abs={dh.abs().max().item():.6f}, "
        f"a_prime={tuple(a_prime.shape)} max_abs={a_prime.abs().max().item():.6f}, "
        f"ds={tuple(ds.shape)} max_abs={ds.abs().max().item():.6f}"
    )
