"""PyTorch reference for TritonBench-G bmm_chunk_bwd.py (Mamba-2 _bmm_chunk_bwd).

The kernel is backward-only. Its claimed meaning: gradient with respect to `b` of the chunked batched matmul

    out[b, c, m, n] = sum_k a[b, c*cs + m, k] * b[b, c*cs + n, k]          (no groups;  a, b: (B, L, K))
    out[b, c, g, m, n] = sum_k a[b, c*cs + m, g, k] * b[b, c*cs + n, g, k]  (groups;     a, b: (B, L, G, K))

given the cotangent dout (same shape as out), plus an optional residual added to the result. The reference
writes that forward in torch and differentiates it with torch.autograd.
"""
import math

import torch


def bmm_chunk_fwd_ref(a: torch.Tensor, b: torch.Tensor, chunk_size: int) -> torch.Tensor:
  """a, b: (B, L, K) or (B, L, G, K) -> (B, C, cs, cs) or (B, C, G, cs, cs), C = ceil(L / cs); the tail is zero padded."""
  seqlen = a.shape[1]
  nchunks = math.ceil(seqlen / chunk_size)
  pad = nchunks * chunk_size - seqlen
  if pad:
    zeros = lambda t: torch.zeros(t.shape[0], pad, *t.shape[2:], dtype=t.dtype)
    a = torch.cat([a, zeros(a)], dim=1)
    b = torch.cat([b, zeros(b)], dim=1)
  a = a.reshape(a.shape[0], nchunks, chunk_size, *a.shape[2:])
  b = b.reshape(b.shape[0], nchunks, chunk_size, *b.shape[2:])
  if a.dim() == 4:
    return torch.einsum("bcmk,bcnk->bcmn", a, b)
  return torch.einsum("bcmgk,bcngk->bcgmn", a, b)


def bmm_chunk_bwd_ref(a: torch.Tensor, dout: torch.Tensor, residual: torch.Tensor = None) -> torch.Tensor:
  """d/db of sum(bmm_chunk_fwd_ref(a, b) * dout) (+ residual). Computed in float64, returned in a.dtype."""
  chunk_size = dout.shape[-1]
  b = torch.zeros(a.shape, dtype=torch.float64, requires_grad=True)  # fwd is linear in b: the grad does not depend on b
  out = bmm_chunk_fwd_ref(a.double(), b, chunk_size)
  (db,) = torch.autograd.grad(out, b, grad_outputs=dout.double())
  if residual is not None:
    db = db + residual.double()
  return db.to(a.dtype)
