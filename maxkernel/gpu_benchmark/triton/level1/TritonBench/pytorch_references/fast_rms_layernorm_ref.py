"""PyTorch reference for TritonBench-G fast_rms_layernorm.py (unsloth Fast_RMS_Layernorm / fast_rms_layernorm)."""
import torch
import torch.nn.functional as F


def fast_rms_layernorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, gemma: bool = False) -> torch.Tensor:
  """RMSNorm over the last dim: x * rsqrt(mean(x^2) + eps) * w, with w = weight (+ 1 for the Gemma variant)."""
  w = weight + 1.0 if gemma else weight
  return F.rms_norm(x, (x.shape[-1],), w, eps)
