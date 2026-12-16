"""PyTorch reference for TritonBench-G diag_ssm_triton.py (diag_ssm_forward_triton)."""
import torch


def diag_ssm_triton_ref(s: torch.Tensor, x: torch.Tensor, Lambda: torch.Tensor) -> torch.Tensor:
  """Diagonal linear state-space scan: y[t] = y[t-1] * Lambda + x[t], y[-1] = s.

  s: [batch, dim], x: [length, batch, dim], Lambda: [dim]; float or complex. Differentiable (torch.autograd).
  """
  state = s
  ys = []
  for t in range(x.shape[0]):
    state = state * Lambda + x[t]
    ys.append(state)
  return torch.stack(ys, dim=0)
