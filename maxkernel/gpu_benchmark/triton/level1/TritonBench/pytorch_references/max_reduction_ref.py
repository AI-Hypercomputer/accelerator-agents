"""PyTorch reference for TritonBench-G max_reduction.py (max / max_dim)."""
import torch


def max_all_ref(inp):
  return torch.max(inp)


def max_dim_ref(inp, dim, keepdim=False):
  return torch.max(inp, dim=dim, keepdim=keepdim)
