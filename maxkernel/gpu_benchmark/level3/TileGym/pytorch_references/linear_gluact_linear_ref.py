"""PyTorch reference for TileGym linear_gluact_linear (fused Linear + GLU Activation + Linear).

Computes a gated MLP block with separate gate (activation) and up (non-activation) weights:
    act_in    = input @ weight_act^T    (+ bias_act)
    noact_out = input @ weight_noact^T  (+ bias_noact)
    mul_out   = act(act_in) * noact_out
    output    = mul_out @ weight2^T

Supported act_type values: "silu", "relu", "gelu", "gelu-tanh".

Shapes:
    input:        (*, K)
    weight_act:   (N1, K)
    weight_noact: (N1, K)
    weight2:      (N2, N1)
    bias_act:     optional (N1,)
    bias_noact:   optional (N1,)
    output:       (*, N2), dtype input.dtype

Precision:
    Accumulates linear projections and GLU activation in float32, then casts output back
    to input.dtype (matching cuTile float32 GEMM accumulation and activation math).
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def linear_gluact_linear_ref(
    input: torch.Tensor,
    weight_act: torch.Tensor,
    weight_noact: torch.Tensor,
    weight2: torch.Tensor,
    act_type: str = "silu",
    bias_act: Optional[torch.Tensor] = None,
    bias_noact: Optional[torch.Tensor] = None,
    dropout_prob: float = 0.0,
) -> torch.Tensor:
    """Pure-PyTorch reference for TileGym linear_gluact_linear (inference, forward-only)."""
    x_f = input.float()
    b_act = bias_act.float() if bias_act is not None else None
    b_noact = bias_noact.float() if bias_noact is not None else None

    noact_out = F.linear(x_f, weight_noact.float(), bias=b_noact)
    act_in = F.linear(x_f, weight_act.float(), bias=b_act)

    if act_type == "silu":
        act_out = F.silu(act_in)
    elif act_type == "relu":
        act_out = F.relu(act_in)
    elif act_type == "gelu":
        act_out = F.gelu(act_in, approximate="none")
    elif act_type == "gelu-tanh":
        act_out = F.gelu(act_in, approximate="tanh")
    else:
        raise ValueError(f"Unsupported act_type: {act_type!r}")

    mul_out = act_out * noact_out
    if dropout_prob > 0.0:
        mul_out = F.dropout(mul_out, p=dropout_prob)
    out = F.linear(mul_out, weight2.float())
    return out.to(input.dtype)


def get_inputs(
    m: int = 128,
    n: int = 256,
    k: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic CPU inputs matching TileGym test_linear_gluact_linear.py."""
    torch.manual_seed(0)
    scale = 0.1
    x = torch.randn(m, k, dtype=dtype) * scale
    weight_act = torch.randn(n, k, dtype=dtype) * scale
    weight_noact = torch.randn(n, k, dtype=dtype) * scale
    weight2 = torch.randn(k, n, dtype=dtype) * scale
    return x, weight_act, weight_noact, weight2


if __name__ == "__main__":
    x, w_act, w_noact, w2 = get_inputs()
    for act in ("silu", "relu", "gelu", "gelu-tanh"):
        out = linear_gluact_linear_ref(x, w_act, w_noact, w2, act_type=act)
        assert out.shape == (x.shape[0], w2.shape[0]), f"Unexpected shape for {act}: {out.shape}"
        assert out.dtype == x.dtype, f"Unexpected dtype for {act}: {out.dtype}"
        assert torch.isfinite(out).all(), f"Non-finite output for {act}"
        assert out.abs().max().item() > 0.0, f"Zero output for {act}"

    # Verify 3D input shape preservation
    x_3d = x.view(4, 32, x.shape[-1])
    out_3d = linear_gluact_linear_ref(x_3d, w_act, w_noact, w2, act_type="silu")
    assert out_3d.shape == (4, 32, w2.shape[0]) and torch.isfinite(out_3d).all()

    out_silu = linear_gluact_linear_ref(x, w_act, w_noact, w2, act_type="silu")
    print(
        f"linear_gluact_linear_ref OK (silu/relu/gelu/gelu-tanh): "
        f"shape={tuple(out_silu.shape)}, dtype={out_silu.dtype}, max_abs={out_silu.abs().max().item():.6f}"
    )
