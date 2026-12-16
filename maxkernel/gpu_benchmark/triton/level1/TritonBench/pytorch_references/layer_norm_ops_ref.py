"""PyTorch reference for TritonBench-G layer_norm_ops.py (_layer_norm_fwd / _layer_norm_bwd)."""
import torch
import torch.nn.functional as F


def layer_norm_fwd_ref(x, weight, bias, eps, residual=None, is_rms_norm=False):
  xin = x if residual is None else (x + residual)
  if is_rms_norm:
    xf = xin.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * rstd) * weight.float()
    if bias is not None:
      y = y + bias.float()
    return y.to(x.dtype), None, rstd.squeeze(-1), xin
  else:
    y = F.layer_norm(xin.float(), (x.shape[-1],), weight.float(), None if bias is None else bias.float(), eps)
    mean = xin.float().mean(dim=-1)
    var = xin.float().var(dim=-1, unbiased=False)
    rstd = torch.rsqrt(var + eps)
    return y.to(x.dtype), mean, rstd, xin


def layer_norm_bwd_ref(dy, x, weight, bias, eps, residual=None, dresidual=None, is_rms_norm=False):
  x_p = x.detach().clone().requires_grad_(True)
  w_p = weight.detach().clone().requires_grad_(True)
  b_p = None if bias is None else bias.detach().clone().requires_grad_(True)
  res_p = None if residual is None else residual.detach().clone().requires_grad_(True)
  y, _, _, res_out = layer_norm_fwd_ref(x_p, w_p, b_p, eps, residual=res_p, is_rms_norm=is_rms_norm)
  loss = (y.float() * dy.float()).sum()
  if dresidual is not None:
    loss = loss + (res_out.float() * dresidual.float()).sum()
  wrt = [x_p, w_p] + ([b_p] if b_p is not None else [])
  grads = torch.autograd.grad(loss, wrt)
  dx, dw = grads[0], grads[1]
  db = grads[2] if b_p is not None else None
  return dx, dw, db
