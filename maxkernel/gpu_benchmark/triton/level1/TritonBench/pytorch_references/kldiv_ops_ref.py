"""PyTorch reference for TritonBench-G kldiv_ops.py (kldiv_forward_triton / kldiv_backward_triton)."""
import torch
import torch.nn.functional as F


def kldiv_forward_ref(y_pred, y_true, log_target, reduction):
  return F.kl_div(y_pred, y_true, reduction=reduction, log_target=log_target)


def kldiv_grad_ref(y_pred, y_true, log_target, reduction, grad_output=None):
  """d loss / d y_pred by torch.autograd for the given reduction (grad_output = upstream cotangent)."""
  y = y_pred.detach().clone().requires_grad_(True)
  loss = F.kl_div(y, y_true, reduction=reduction, log_target=log_target)
  go = torch.ones_like(loss) if grad_output is None else grad_output
  return torch.autograd.grad(loss, y, grad_outputs=go)[0]
