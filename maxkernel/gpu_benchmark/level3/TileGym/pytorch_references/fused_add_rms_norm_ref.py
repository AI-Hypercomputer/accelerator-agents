"""PyTorch reference for TileGym suites/liger fused_add_rms_norm (fwd + bwd).

Fuses residual addition with RMSNorm over the last dimension:
    S = X + R
    Y = (S / sqrt(mean(S^2, dim=-1, keepdim=True) + eps)) * (W + offset)

Backward (with upstream gradients dY and dS_out):
    dX = dR = d(Y)/d(S)^T dY + dS_out
    dW = sum_{batch_dims} dY * (S * rstd)

Shapes:
    X, R:   (*, H)
    W:      (H,)
    output: (Y, S), both with shape (*, H) and dtype X.dtype

Precision / casting_mode:
    - "llama": fp32 RMS normalization; (S * rstd) cast back to X.dtype before multiplying (W + offset)
    - "gemma": full fp32 computation, Y cast back to X.dtype at the end
    - "none":  no fp32 upcasting (computed in X.dtype)
    In all modes, S is returned in X.dtype.
"""

from typing import Optional, Tuple

import torch


def fused_add_rms_norm_ref(
    X: torch.Tensor,
    R: torch.Tensor,
    W: torch.Tensor,
    eps: float = 1e-6,
    offset: float = 0.0,
    casting_mode: str = "llama",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable pure-PyTorch reference for TileGym Liger fused_add_rms_norm."""
    orig_dtype = X.dtype
    if casting_mode == "llama":
        S = (X.float() + R.float()).to(orig_dtype)
        S_f = S.float()
        rstd = torch.rsqrt(S_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        S_normed = (S_f * rstd).to(orig_dtype)
        Y = S_normed * (W + offset)
        return Y.to(orig_dtype), S
    if casting_mode == "gemma":
        S_f = X.float() + R.float()
        rstd = torch.rsqrt(S_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        Y = (S_f * rstd * (W.float() + offset)).to(orig_dtype)
        return Y, S_f.to(orig_dtype)
    if casting_mode == "none":
        S = X + R
        rstd = torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + eps)
        Y = (S * rstd) * (W + offset)
        return Y.to(orig_dtype), S.to(orig_dtype)
    raise ValueError(f"Unsupported casting_mode: {casting_mode!r}. Expected 'llama', 'gemma', or 'none'.")


def fused_add_rms_norm_bwd_ref(
    dY: torch.Tensor,
    dS_out: Optional[torch.Tensor],
    X: torch.Tensor,
    R: torch.Tensor,
    W: torch.Tensor,
    eps: float = 1e-6,
    offset: float = 0.0,
    casting_mode: str = "gemma",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (dX, dR, dW) via torch.autograd in float32, cast back to input dtypes."""
    del casting_mode  # Float32 reference backward matching TileGym test_fused_add_rms_norm.py
    X_p = X.detach().float().requires_grad_(True)
    R_p = R.detach().float().requires_grad_(True)
    W_p = W.detach().float().requires_grad_(True)
    S = X_p + R_p
    rstd = torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + eps)
    Y = S * rstd * (W_p + offset)
    dS_f = torch.zeros_like(S) if dS_out is None else dS_out.float()
    dX, dR, dW = torch.autograd.grad((Y, S), (X_p, R_p, W_p), grad_outputs=(dY.float(), dS_f))
    return dX.to(X.dtype), dR.to(R.dtype), dW.to(W.dtype)


def get_inputs(
    shape: Tuple[int, ...] = (2, 16, 256),
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic CPU inputs matching TileGym test_fused_add_rms_norm.py."""
    torch.manual_seed(0)
    H = shape[-1]
    X = torch.randn(*shape, dtype=dtype)
    R = torch.randn(*shape, dtype=dtype)
    W = torch.randn(H, dtype=dtype)
    return X, R, W


if __name__ == "__main__":
    X, R, W = get_inputs()
    for offset in (0.0, 1.0):
        for mode in ("llama", "gemma", "none"):
            X_req = X.detach().clone().requires_grad_(True)
            R_req = R.detach().clone().requires_grad_(True)
            W_req = W.detach().clone().requires_grad_(True)
            Y, S = fused_add_rms_norm_ref(X_req, R_req, W_req, eps=1e-6, offset=offset, casting_mode=mode)
            assert Y.shape == X.shape and S.shape == X.shape
            assert Y.dtype == X.dtype and S.dtype == X.dtype
            assert torch.isfinite(Y).all() and torch.isfinite(S).all()

            torch.manual_seed(1)
            dY = torch.randn_like(Y)
            dS = torch.randn_like(S)
            torch.autograd.backward([Y, S], [dY, dS])
            for name, g in (("dX", X_req.grad), ("dR", R_req.grad), ("dW", W_req.grad)):
                assert g is not None, f"{name} is None ({mode}, offset={offset})"
                assert torch.isfinite(g).all(), f"{name} non-finite ({mode}, offset={offset})"
                assert g.abs().max().item() > 0.0, f"{name} is zero ({mode}, offset={offset})"
            torch.testing.assert_close(X_req.grad.float(), R_req.grad.float(), rtol=1e-5, atol=1e-5)

            dX_b, dR_b, dW_b = fused_add_rms_norm_bwd_ref(dY, dS, X, R, W, eps=1e-6, offset=offset)
            torch.testing.assert_close(X_req.grad.float(), dX_b.float(), rtol=1e-1, atol=1e-1)
            torch.testing.assert_close(R_req.grad.float(), dR_b.float(), rtol=1e-1, atol=1e-1)
            torch.testing.assert_close(W_req.grad.float(), dW_b.float(), rtol=1e-1, atol=1e-1)

    Y_out, S_out = fused_add_rms_norm_ref(X, R, W, eps=1e-6, offset=0.0, casting_mode="llama")
    dX_out, dR_out, dW_out = fused_add_rms_norm_bwd_ref(torch.ones_like(Y_out), torch.ones_like(S_out), X, R, W)
    print(
        f"fused_add_rms_norm_ref OK (llama/gemma/none, offset=0/1): "
        f"Y={tuple(Y_out.shape)} max_abs={Y_out.abs().max().item():.6f}, "
        f"dX max_abs={dX_out.abs().max().item():.6f}, dW max_abs={dW_out.abs().max().item():.6f}"
    )
