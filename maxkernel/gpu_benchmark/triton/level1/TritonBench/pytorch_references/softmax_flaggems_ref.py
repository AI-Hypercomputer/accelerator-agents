"""PyTorch reference for TritonBench-G softmax_flaggems.py (softmax(x, dim=-1, dtype=None) + its autograd VJP)."""
import torch


def softmax_flaggems_ref(x: torch.Tensor, dim: int = -1, dtype=None) -> torch.Tensor:
  """Forward: torch.softmax along `dim`, optionally casting to `dtype` (same signature as the kernel wrapper)."""
  return torch.softmax(x, dim=dim, dtype=dtype)


def softmax_flaggems_vjp_ref(x: torch.Tensor, out_grad: torch.Tensor, dim: int = -1) -> torch.Tensor:
  """Backward: d/dx of sum(softmax(x, dim) * out_grad), obtained from torch.autograd (not from a closed form)."""
  xr = x.detach().clone().requires_grad_(True)
  y = torch.softmax(xr, dim=dim)
  (g,) = torch.autograd.grad(y, xr, grad_outputs=out_grad)
  return g
