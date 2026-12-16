"""PyTorch reference for TritonBench-G reversed_cumsum.py (chunk_global_reversed_cumsum_vector)."""
import torch


def reversed_cumsum_ref(s: torch.Tensor, dtype=None) -> torch.Tensor:
  """z[b, h, t, :] = sum_{t' >= t} s[b, h, t', :] for s [B, H, T, S]; accumulated in float32 like the kernel."""
  dtype = dtype or s.dtype
  return s.float().flip(2).cumsum(2).flip(2).to(dtype)
