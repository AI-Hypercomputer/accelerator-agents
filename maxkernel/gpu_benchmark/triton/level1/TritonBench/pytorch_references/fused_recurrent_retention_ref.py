"""PyTorch reference for TritonBench-G fused_recurrent_retention.py (RetNet retention, recurrent form)."""
import torch


def fused_recurrent_retention_ref(q, k, v, initial_state=None):
  """S_t = gamma_h * S_{t-1} + k_t v_t^T ; o_t = (q_t / sqrt(d_k)) S_t, gamma_h = 1 - 2^(-5-h). Returns (o, S_T)."""
  B, H, T, K = q.shape
  V = v.shape[-1]
  gamma = (1 - 2.0 ** (-5 - torch.arange(H, dtype=torch.float64))).to(q.dtype).view(1, H, 1, 1)
  S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state
  outs = []
  for t in range(T):
    S = gamma * S + k[:, :, t, :, None] * v[:, :, t, None, :]
    outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t] * K ** -0.5, S))
  return torch.stack(outs, dim=2), S


def grads_ref(q, k, v, do, initial_state=None, d_final=None):
  """(dq, dk, dv) by torch.autograd; d_final (optional) is the cotangent of the final state."""
  q, k, v = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
  o, S = fused_recurrent_retention_ref(q, k, v, initial_state)
  loss = (o * do).sum() + (0 if d_final is None else (S * d_final).sum())
  return torch.autograd.grad(loss, (q, k, v))
