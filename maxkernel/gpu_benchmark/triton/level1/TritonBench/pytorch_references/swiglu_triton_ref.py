"""PyTorch reference for TritonBench-G swiglu_triton.py (swiglu_forward / swiglu_backward)."""
import torch
import torch.nn.functional as F


def swiglu_forward_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """c = silu(a) * b."""
  return F.silu(a) * b


def swiglu_backward_ref(a: torch.Tensor, b: torch.Tensor, dc: torch.Tensor):
  """(da, db) = grad of sum(c * dc) w.r.t. (a, b), by torch.autograd (no closed form)."""
  a = a.detach().clone().requires_grad_(True)
  b = b.detach().clone().requires_grad_(True)
  c = F.silu(a) * b
  da, db = torch.autograd.grad(c, (a, b), grad_outputs=dc)
  return da, db
