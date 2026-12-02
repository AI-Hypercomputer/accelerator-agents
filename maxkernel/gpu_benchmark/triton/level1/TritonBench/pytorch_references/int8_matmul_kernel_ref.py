"""PyTorch reference for TritonBench-G int8_matmul_kernel.py (matmul)."""
import torch


def matmul_2bit_ref(a, b_packed):
  """b_packed uint8 (K//4, N) holds four 2-bit codes per byte; chunk i uses ((b >> 2i) & 3) - 1."""
  parts = [((b_packed >> (2 * i)) & 3).to(torch.int32) - 1 for i in range(4)]
  w = torch.cat(parts, dim=0)
  return a.to(torch.int8).to(torch.int32) @ w
