"""PyTorch reference for TritonBench-G bmm_optimized.py (FlagGems bmm)."""
import torch


def bmm_optimized_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """Batched matrix product: out[i] = a[i] @ b[i]; a (B,M,K), b (B,K,N) -> (B,M,N), dtype of a."""
  return torch.bmm(a, b)
