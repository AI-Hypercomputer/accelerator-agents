"""PyTorch reference for TritonBench-G fused_recurrent_hgrn.py."""
import torch


def fused_recurrent_hgrn_ref(x, g, initial_state=None):
  """h_t = g_t * h_{t-1} + x_t along T (dim 2). Returns (o, h_T)."""
  B, H, T, D = x.shape
  h = x.new_zeros(B, H, D) if initial_state is None else initial_state
  outs = []
  for t in range(T):
    h = g[:, :, t] * h + x[:, :, t]
    outs.append(h)
  return torch.stack(outs, dim=2), h


def grads_ref(x, g, do, initial_state=None, d_final=None):
  x, g = [t.detach().clone().requires_grad_(True) for t in (x, g)]
  o, hT = fused_recurrent_hgrn_ref(x, g, initial_state)
  loss = (o * do).sum() + (0 if d_final is None else (hT * d_final).sum())
  return torch.autograd.grad(loss, (x, g))
