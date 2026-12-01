"""PyTorch reference for TritonBench-G fused_rwkv6_kernel.py (fused_recurrent_rwkv6)."""
import torch


def fused_recurrent_rwkv6_ref(r, k, v, w, u, scale=None, initial_state=None):
  B, Hh, T, K = r.shape
  V = v.shape[-1]
  if scale is None or scale == -1:
    scale = K ** -0.5
  H = r.new_zeros(B, Hh, K, V) if initial_state is None else initial_state
  outs = []
  for t in range(T):
    kv = k[:, :, t, :, None] * v[:, :, t, None, :]
    rq = (r[:, :, t] * scale)[:, :, :, None]
    o_t = ((H + kv * u[None, :, :, None]) * rq).sum(dim=2)
    outs.append(o_t)
    H = H * torch.exp(w[:, :, t])[:, :, :, None] + kv
  return torch.stack(outs, dim=2), H
