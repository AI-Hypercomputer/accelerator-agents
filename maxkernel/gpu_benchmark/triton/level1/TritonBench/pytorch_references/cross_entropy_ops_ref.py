"""PyTorch reference for TritonBench-G cross_entropy_ops.py (cross_entropy_loss -> (losses, z_losses))."""
import torch
import torch.nn.functional as F


def cross_entropy_ops_ref(logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float = 0.0, logit_scale: float = 1.0,
                          lse_square_scale: float = 0.0, ignored_index: int = -100):
  """Per-row CE of logits*logit_scale with label smoothing and ignore index, plus z-loss = lse_square_scale * logsumexp^2.

  Returns (losses, z_losses) with losses = ce + z_loss; both are 0 on ignored rows.
  """
  z = logits.float() * logit_scale
  ce = F.cross_entropy(z, labels, reduction="none", label_smoothing=label_smoothing, ignore_index=ignored_index)
  keep = (labels != ignored_index).to(z.dtype)
  z_losses = lse_square_scale * torch.logsumexp(z, dim=-1).square() * keep
  return ce + z_losses, z_losses
