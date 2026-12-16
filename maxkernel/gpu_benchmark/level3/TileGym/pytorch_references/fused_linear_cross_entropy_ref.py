"""PyTorch reference for TileGym suites/liger fused_linear_cross_entropy (fwd + bwd).

Fuses the LM-head linear projection with cross-entropy loss (plus optional Liger extensions):
    logits = input @ weight^T (+ bias)
    if softcap is not None:
        logits = softcap * tanh(logits / softcap)
    loss   = cross_entropy(logits, target, weight=ce_weight, ignore_index=ignore_index,
                           label_smoothing=label_smoothing, reduction=reduction)
             + lse_square_scale * logsumexp(logits, dim=-1)^2   (on non-ignored rows)

When return_z_loss, return_token_accuracy, or return_predicted_tokens are enabled, returns
(loss, *requested_extras) in that order; otherwise returns scalar loss (or 1D loss for
reduction="none").

Shapes:
    input:     (BT, H)
    weight:    (V, H)
    target:    (BT,), int64 class indices (ignore_index marks ignored rows)
    bias:      optional (V,)
    ce_weight: optional (V,), per-class weights

Precision:
    Computes linear projection, softcap, logsumexp, cross-entropy, and z-loss in float32
    (matching TileGym test_fused_linear_cross_entropy.py float32 reference). Gradients w.r.t.
    input, weight, and bias are cast back to their original dtypes in fused_linear_cross_entropy_bwd_ref.
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F


def fused_linear_cross_entropy_ref(
    input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    ce_weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    return_z_loss: bool = False,
    use_token_scaling: bool = False,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Differentiable pure-PyTorch reference for TileGym Liger fused_linear_cross_entropy."""
    logits = input.float() @ weight.float().t()
    if bias is not None:
        logits = logits + bias.float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)

    target_long = target.long()
    valid_mask = target_long != ignore_index
    n_valid = valid_mask.sum().clamp(min=1).float()

    ce_weight_f = ce_weight.float() if ce_weight is not None else None
    ce_per_token = F.cross_entropy(
        logits,
        target_long,
        weight=ce_weight_f,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction="none",
    )

    if lse_square_scale != 0.0 or return_z_loss:
        lse = torch.logsumexp(logits, dim=-1)
        z_per_token = torch.where(valid_mask, lse_square_scale * (lse * lse), torch.zeros_like(lse))
    else:
        z_per_token = None

    if use_token_scaling:
        with torch.no_grad():
            probs = torch.softmax(logits.detach(), dim=-1)
            safe_target = torch.where(valid_mask, target_long, torch.zeros_like(target_long))
            gathered_probs = probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
            scaling_factors = torch.where(valid_mask, gathered_probs, torch.zeros_like(gathered_probs))
    else:
        scaling_factors = None

    if reduction == "mean":
        if ce_weight_f is not None:
            safe_target = torch.where(valid_mask, target_long, torch.zeros_like(target_long))
            valid_w = torch.where(valid_mask, ce_weight_f[safe_target], torch.zeros_like(ce_per_token))
            ce_denom = valid_w.sum().clamp(min=1.0) if not valid_mask.any() else valid_w.sum()
        else:
            ce_denom = n_valid
        loss_1d = ce_per_token / ce_denom
        z_1d = z_per_token / n_valid if z_per_token is not None else None
    elif reduction == "sum":
        loss_1d = ce_per_token
        z_1d = z_per_token
    elif reduction == "none":
        loss_1d = ce_per_token
        z_1d = z_per_token
    else:
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    if z_1d is not None:
        loss_1d = loss_1d + z_1d

    if scaling_factors is not None:
        loss_1d = loss_1d * scaling_factors
        if z_1d is not None:
            z_1d = z_1d * scaling_factors

    if reduction == "none":
        loss = loss_1d
        z_loss = z_1d if return_z_loss else None
    else:
        loss = loss_1d.sum()
        z_loss = z_1d.sum() if (return_z_loss and z_1d is not None) else None

    if not return_z_loss and not return_token_accuracy and not return_predicted_tokens:
        return loss

    extras = []
    if return_z_loss:
        extras.append(z_loss)
    if return_token_accuracy or return_predicted_tokens:
        pred = logits.detach().argmax(dim=-1)
        if return_token_accuracy:
            correct = ((pred == target_long) & valid_mask).float()
            token_acc = correct if reduction == "none" else correct.sum() / n_valid
            extras.append(token_acc)
        if return_predicted_tokens:
            pred_out = torch.where(valid_mask, pred, torch.full_like(pred, -1))
            extras.append(pred_out)

    return (loss, *extras)


def fused_linear_cross_entropy_bwd_ref(
    input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    grad_output: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute (dinput, dweight, dbias) via torch.autograd in float32, cast back to input dtypes."""
    x_p = input.detach().float().requires_grad_(True)
    w_p = weight.detach().float().requires_grad_(True)
    b_p = bias.detach().float().requires_grad_(True) if bias is not None else None
    out = fused_linear_cross_entropy_ref(x_p, w_p, target, bias=b_p, **kwargs)
    loss = out[0] if isinstance(out, tuple) else out
    if grad_output is None:
        grad_output = torch.ones_like(loss)
    wrt = [x_p, w_p] + ([b_p] if b_p is not None else [])
    grads = torch.autograd.grad(loss, wrt, grad_outputs=grad_output.float())
    dx = grads[0].to(input.dtype)
    dw = grads[1].to(weight.dtype)
    db = grads[2].to(bias.dtype) if b_p is not None else None
    return dx, dw, db


def get_inputs(
    bt: int = 64,
    hidden_dim: int = 128,
    vocab_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic CPU inputs matching TileGym test_fused_linear_cross_entropy.py."""
    torch.manual_seed(0)
    x = torch.randn(bt, hidden_dim, dtype=dtype) * 0.5
    w = torch.randn(vocab_size, hidden_dim, dtype=dtype) * 0.1
    b = torch.randn(vocab_size, dtype=dtype) * 0.1
    target = torch.randint(0, vocab_size, (bt,), dtype=torch.long)
    target[: bt // 4] = -100
    return x, w, target, b


if __name__ == "__main__":
    x, w, target, bias = get_inputs()
    x_req = x.detach().clone().requires_grad_(True)
    w_req = w.detach().clone().requires_grad_(True)
    b_req = bias.detach().clone().requires_grad_(True)

    loss = fused_linear_cross_entropy_ref(x_req, w_req, target, bias=b_req, ignore_index=-100)
    assert isinstance(loss, torch.Tensor) and loss.ndim == 0
    assert torch.isfinite(loss).all() and loss.item() > 0.0

    loss.backward()
    for name, g in (("dx", x_req.grad), ("dw", w_req.grad), ("dbias", b_req.grad)):
        assert g is not None, f"{name} is None"
        assert torch.isfinite(g).all(), f"{name} contains non-finite values"
        assert g.abs().max().item() > 0.0, f"{name} is identically zero"
    # Ignored rows must have zero input gradient
    assert (x_req.grad[: x.shape[0] // 4] == 0).all()

    dx_b, dw_b, db_b = fused_linear_cross_entropy_bwd_ref(x, w, target, bias=bias, ignore_index=-100)
    torch.testing.assert_close(x_req.grad.float(), dx_b.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_req.grad.float(), dw_b.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(b_req.grad.float(), db_b.float(), rtol=2e-2, atol=2e-2)

    # Verify extended features (z_loss, softcap, ce_weight, token_accuracy, predicted_tokens)
    cw = torch.rand(w.shape[0]) + 0.5
    loss_ext, z_loss, tok_acc, pred_tok = fused_linear_cross_entropy_ref(
        x,
        w,
        target,
        bias=bias,
        ce_weight=cw,
        lse_square_scale=1e-4,
        label_smoothing=0.1,
        softcap=30.0,
        return_z_loss=True,
        return_token_accuracy=True,
        return_predicted_tokens=True,
    )
    assert torch.isfinite(loss_ext).all() and torch.isfinite(z_loss).all() and torch.isfinite(tok_acc).all()
    assert pred_tok.shape == target.shape and (pred_tok[target == -100] == -1).all()

    print(
        f"fused_linear_cross_entropy_ref OK: loss={loss.item():.6f}, "
        f"dx max_abs={x_req.grad.abs().max().item():.6f}, "
        f"dw max_abs={w_req.grad.abs().max().item():.6f}, "
        f"dbias max_abs={b_req.grad.abs().max().item():.6f}"
    )
