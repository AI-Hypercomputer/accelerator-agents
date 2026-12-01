"""PyTorch reference for TritonBench-G chunk_gate_recurrence.py (ChunkGateRecurrent / chunk_gate_recurrent)."""
import torch


def chunk_gate_recurrence_ref(kv: torch.Tensor, cross_decay: torch.Tensor, last_kv=None) -> torch.Tensor:
  """Gated cross-chunk state recurrence (RetNet-style chunked retention state).

  kv: [B, H, N, D_k, D_v], cross_decay: [B, H, N], last_kv: [B, H, D_k, D_v] or None.
  out[:, :, 0] = last_kv (zeros if None); out[:, :, n+1] = out[:, :, n] * cross_decay[:, :, n] + kv[:, :, n].
  kv[:, :, N-1] and cross_decay[:, :, N-1] do not enter the output. Differentiable (use torch.autograd).
  """
  B, H, N, Dk, Dv = kv.shape
  state = last_kv if last_kv is not None else torch.zeros(B, H, Dk, Dv, dtype=kv.dtype)
  outs = [state]
  for n in range(N - 1):
    state = state * cross_decay[:, :, n, None, None] + kv[:, :, n]
    outs.append(state)
  return torch.stack(outs, dim=2)
