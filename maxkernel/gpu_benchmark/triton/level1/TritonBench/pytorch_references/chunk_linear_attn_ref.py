"""PyTorch reference for TritonBench-G chunk_linear_attn.py (causal, unnormalised linear attention).

Written from the recurrent definition, not from the chunked kernel:
  S_t = S_{t-1} + k_t^T v_t   (S_{-1} = initial_state or 0, shape K x V)
  o_t = scale * q_t @ S_t
"""
import torch


def chunk_linear_attn_ref(q, k, v, scale=None, initial_state=None):
  """q, k: (B, H, T, K); v: (B, H, T, V); initial_state: (B, H, K, V) or None. Returns (o, final_state)."""
  b, h, t, kd = q.shape
  if scale is None:
    scale = kd ** -0.5
  state = torch.zeros(b, h, kd, v.shape[-1], dtype=q.dtype) if initial_state is None else initial_state
  outs = []
  for i in range(t):
    state = state + k[:, :, i, :, None] * v[:, :, i, None, :]
    outs.append(scale * torch.einsum('bhk,bhkv->bhv', q[:, :, i], state))
  return torch.stack(outs, dim=2), state
