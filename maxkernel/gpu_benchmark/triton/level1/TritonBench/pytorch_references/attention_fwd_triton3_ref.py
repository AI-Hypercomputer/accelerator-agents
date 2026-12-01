"""PyTorch reference for TritonBench-G attention_fwd_triton3.py (flash attention with grouped KV heads and a
sliding-window band mask, returning the output and the per-query log2-domain log-normaliser).

Written from the definition of masked scaled dot-product attention, not from the kernel:
  logits[i, j] = sm_scale * q_i . k_j
  window (offset, size): key j is visible to query i iff 0 <= i - j + offset < size   (complement: i - j + offset >= size)
  o_i = softmax over visible j (logits) @ v,      m_i = logsumexp over visible j (logits) / ln 2
Queries with no visible key are returned as NaN / -inf here (F.softmax of an all -inf row).
"""
import math

import torch


def attention_fwd_triton3_ref(q, k, v, sm_scale, sliding_window=None, complement=False):
  """q: (B,H,N,D); k,v: (B,H_KV,NKV,D). Returns (o [B,H,N,D], m [B,H,N], visible [N,NKV] bool)."""
  b, h, n, d = q.shape
  hkv, nkv = k.shape[1], k.shape[2]
  g = h // hkv
  kf = k.float().repeat_interleave(g, dim=1)
  vf = v.float().repeat_interleave(g, dim=1)
  logits = sm_scale * q.float() @ kf.transpose(-1, -2)
  if sliding_window is not None:
    off, size = sliding_window
    dist = torch.arange(n)[:, None] - torch.arange(nkv)[None, :] + off
    vis = (dist >= size) if complement else ((dist >= 0) & (dist < size))
  else:
    vis = torch.ones(n, nkv, dtype=torch.bool)
  logits = logits.masked_fill(~vis, float("-inf"))
  o = torch.softmax(logits, dim=-1) @ vf
  m = torch.logsumexp(logits, dim=-1) / math.log(2.0)
  return o.to(q.dtype), m, vis
