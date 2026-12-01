"""PyTorch reference for TritonBench-G log_softmax.py (log_softmax)."""
import torch
import torch.nn.functional as F


def log_softmax_ref(x, dim=-1):
  return F.log_softmax(x, dim=dim)


def grad_ref(x, dim, g):
  x = x.detach().clone().requires_grad_(True)
  return torch.autograd.grad(F.log_softmax(x, dim=dim), x, grad_outputs=g)[0]
