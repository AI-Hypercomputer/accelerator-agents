"""PyTorch reference for TileGym Mamba-2 chunked SSD (`ops/cutile/mamba2.py`).

Implements the Mamba-2 Structured State Space Duality (SSD) chunked forward pass and
autograd-derived backward pass without any third-party dependencies (pure PyTorch only;
replaces `einops` calls in TileGym's test suite with native `reshape`/`repeat_interleave`).

Recurrence per chunk c (length C = chunk_size, with within-chunk cumulative log-decay
d_t = sum_{tau=0}^{t} a * dt_tau where a < 0 and dt > 0):
    Intra-chunk:  L[i, j] = exp(d_i - d_j) if i >= j else 0
                  CB[i, j] = (c_i . b_j) * L[i, j]
    Output:       y_i = exp(d_i) * (h_c @ c_i) + sum_{j<=i} CB[i, j] * (dt_j * x_j) + D * x_i
    State update: h_{c+1} = exp(d_{C-1}) * h_c + sum_{j=0}^{C-1} exp(d_{C-1} - d_j) * dt_j * (x_j outer b_j)

Tensor shapes:
    x:           (B, T, H, P)     input sequence (bf16; P = head_size)
    a:           (H,)             negative state transition parameter (fp32)
    b:           (B, T, G, N)     input projection (bf16; G = num_groups, H % G == 0, N = state_size)
    c:           (B, T, G, N)     output projection (bf16)
    d:           (H,)             skip-connection weight (fp32)
    dt:          (B, T, H)        positive discretization step (bf16)
    init_state:  (B, H, P, N)     initial hidden state (fp32)
    out:         (B, T, H, P)     output sequence (`x.dtype`)
    final_state: (B, H, P, N)     final hidden state (`init_state.dtype`, fp32)

Backward (`mamba2_chunk_backward`):
    Takes `(dout, dfinal_state)` and returns `(dx, da, db, dc, dd, ddt, dinit_state)`
    where `db` and `dc` are reduced across heads within each group to `(B, T, G, N)`.

Precision & TileGym notes:
    - All recurrence, exponential, and matmul math runs in `float32`.
    - Upper-triangular decay exponents are masked to `-inf` BEFORE `exp` so backward
      never encounters `0 * inf = NaN`.
    - TileGym test tolerances (`tests/ops/test_mamba2.py`, bf16):
      fwd: `out` atol=rtol=2e-2, `final_state` atol=rtol=1e-2;
      bwd: `dx` 4e-2, `da` 1e-2, `db` atol=5e-2/rtol=4e-2, `dc` atol=4e-2/rtol=4e-2,
           `dd` 1e-2, `ddt` 8e-2, `dinit_state` 1e-2.
"""

import torch
import torch.nn.functional as F


def _mamba2_fwd_fp32(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    dt: torch.Tensor,
    init_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable float32 Mamba-2 chunked SSD forward core."""
    batch_size, num_tokens, num_heads, _ = x.shape
    num_groups = b.shape[2]
    if num_heads % num_groups != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_groups ({num_groups}).")
    if num_tokens % chunk_size != 0:
        raise ValueError(f"num_tokens ({num_tokens}) must be divisible by chunk_size ({chunk_size}).")

    num_chunks = num_tokens // chunk_size
    heads_per_group = num_heads // num_groups

    xf = x.float()
    af = a.float()
    bf = b.float().repeat_interleave(heads_per_group, dim=2)
    cf = c.float().repeat_interleave(heads_per_group, dim=2)
    df = d.float()
    dtf = dt.float()
    hid = init_state.float()

    # Within-chunk cumulative log-decay: (B, num_chunks, chunk_size, H) -> (B, T, H)
    decay = (af * dtf).reshape(batch_size, num_chunks, chunk_size, num_heads)
    decay_cumsum = decay.cumsum(dim=2).reshape(batch_size, num_tokens, num_heads)

    tril_mask = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=x.device))
    out_chunks = []

    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = start + chunk_size

        x_chunk = xf[:, start:end].transpose(1, 2)       # (B, H, C, P)
        b_chunk = bf[:, start:end].transpose(1, 2)       # (B, H, C, N)
        c_chunk = cf[:, start:end].transpose(1, 2)       # (B, H, C, N)
        dt_chunk = dtf[:, start:end].transpose(1, 2)     # (B, H, C)
        d_chunk = decay_cumsum[:, start:end].transpose(1, 2)  # (B, H, C)

        # Intra-chunk causal decay matrix; mask before exp to keep backward NaN-free.
        segsum = (d_chunk[..., None] - d_chunk[..., None, :]).masked_fill(~tril_mask, float("-inf"))
        cb = (c_chunk @ b_chunk.transpose(-1, -2)) * torch.exp(segsum)

        c_d = c_chunk * torch.exp(d_chunk[..., None])
        out_chunk = c_d @ hid.transpose(-1, -2)
        out_chunk = out_chunk + cb @ (dt_chunk[..., None] * x_chunk)
        out_chunk = out_chunk + df[None, :, None, None] * x_chunk
        out_chunks.append(out_chunk.transpose(1, 2))

        g_last = d_chunk[..., -1]                        # (B, H)
        b_dt_d = b_chunk * (dt_chunk * torch.exp(g_last[..., None] - d_chunk))[..., None]
        hid = hid * torch.exp(g_last[..., None, None]) + x_chunk.transpose(-1, -2) @ b_dt_d

    out = torch.cat(out_chunks, dim=1)
    return out, hid


def mamba2_ref(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    dt: torch.Tensor,
    init_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable reference for `mamba2_chunk_forward`. Returns `(out, final_state)`."""
    out_f32, final_f32 = _mamba2_fwd_fp32(x, a, b, c, d, dt, init_state, chunk_size=chunk_size)
    return out_f32.to(x.dtype), final_f32.to(init_state.dtype)


def mamba2_bwd_ref(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    dt: torch.Tensor,
    init_state: torch.Tensor,
    dout: torch.Tensor,
    dfinal_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference for `mamba2_chunk_backward` via `torch.autograd.grad`.

    Returns `(dx, da, db, dc, dd, ddt, dinit_state)` with `db`/`dc` reduced over groups.
    """
    xf = x.detach().float().requires_grad_(True)
    af = a.detach().float().requires_grad_(True)
    bf = b.detach().float().requires_grad_(True)
    cf = c.detach().float().requires_grad_(True)
    df = d.detach().float().requires_grad_(True)
    dtf = dt.detach().float().requires_grad_(True)
    init_f = init_state.detach().float().requires_grad_(True)

    out_f32, final_f32 = _mamba2_fwd_fp32(xf, af, bf, cf, df, dtf, init_f, chunk_size=chunk_size)
    dx, da, db, dc, dd, ddt, dinit_state = torch.autograd.grad(
        (out_f32, final_f32),
        (xf, af, bf, cf, df, dtf, init_f),
        grad_outputs=(dout.float(), dfinal_state.float()),
    )
    return (
        dx.to(x.dtype),
        da.to(a.dtype),
        db.to(b.dtype),
        dc.to(c.dtype),
        dd.to(d.dtype),
        ddt.to(dt.dtype),
        dinit_state.to(init_state.dtype),
    )


def get_inputs() -> dict[str, object]:
    """Return deterministic CPU test inputs (bf16 activations, fp32 a/d/init_state, 2 groups)."""
    torch.manual_seed(0)
    batch_size = 2
    num_tokens = 128
    num_groups = 2
    num_heads = 4
    state_size = 16
    head_size = 32
    chunk_size = 64
    dtype = torch.bfloat16

    x = F.silu(torch.randn(batch_size, num_tokens, num_heads, head_size, dtype=dtype))
    a = -torch.empty(num_heads, dtype=torch.float32).uniform_(1.0, 16.0)
    b = F.silu(torch.randn(batch_size, num_tokens, num_groups, state_size, dtype=dtype))
    c = F.silu(torch.randn(batch_size, num_tokens, num_groups, state_size, dtype=dtype))
    d = torch.randn(num_heads, dtype=torch.float32)
    dt = F.softplus(torch.randn(batch_size, num_tokens, num_heads, dtype=dtype))
    init_state = torch.randn(batch_size, num_heads, head_size, state_size, dtype=torch.float32) * 0.1
    return {
        "x": x,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "dt": dt,
        "init_state": init_state,
        "chunk_size": chunk_size,
    }


if __name__ == "__main__":
    inputs = get_inputs()
    out, final_state = mamba2_ref(**inputs)
    assert out.shape == inputs["x"].shape and out.dtype == inputs["x"].dtype
    assert final_state.shape == inputs["init_state"].shape and final_state.dtype == inputs["init_state"].dtype
    assert torch.isfinite(out).all(), "mamba2_ref out has non-finite values"
    assert torch.isfinite(final_state).all(), "mamba2_ref final_state has non-finite values"
    print(
        f"mamba2_ref fwd: out.shape={tuple(out.shape)} ({out.dtype}), max_abs={out.abs().max().item():.4f}; "
        f"final_state.shape={tuple(final_state.shape)} ({final_state.dtype}), "
        f"max_abs={final_state.abs().max().item():.4f}"
    )

    torch.manual_seed(1)
    dout = torch.randn_like(out)
    dfinal_state = torch.randn_like(final_state) * 0.1
    grads = mamba2_bwd_ref(
        inputs["x"],
        inputs["a"],
        inputs["b"],
        inputs["c"],
        inputs["d"],
        inputs["dt"],
        inputs["init_state"],
        dout,
        dfinal_state,
        chunk_size=inputs["chunk_size"],
    )
    names = ("dx", "da", "db", "dc", "dd", "ddt", "dinit_state")
    origs = (inputs["x"], inputs["a"], inputs["b"], inputs["c"], inputs["d"], inputs["dt"], inputs["init_state"])
    for name, grad, orig in zip(names, grads, origs):
        assert grad.shape == orig.shape, f"{name} shape mismatch: {grad.shape} vs {orig.shape}"
        assert grad.dtype == orig.dtype, f"{name} dtype mismatch: {grad.dtype} vs {orig.dtype}"
        assert torch.isfinite(grad).all(), f"{name} has non-finite values"
        assert grad.abs().max().item() > 0.0, f"{name} is all zero"
        print(f"mamba2_bwd_ref {name}: shape={tuple(grad.shape)}, max_abs={grad.abs().max().item():.4f}")
