"""PyTorch reference for TritonBench-G rope_embedding.py (_rope_embedding_forward_impl / _rope_embedding_backward_impl)."""
import torch


def rotate_half(x):
  x1, x2 = x.chunk(2, dim=-1)
  return torch.cat((-x2, x1), dim=-1)


def rope_embedding_ref(Q, cos, sin):
  """Kernel docstring: "RoPE is Q * cos + rotate_half(Q) * sin". Q [batch, n_heads, seq, head_dim].

  cos/sin: anything that squeezes to [seq, head_dim] (cat(freqs, freqs) tables) or [seq, head_dim//2].
  """
  hd = Q.shape[-1]
  cos, sin = cos.squeeze(), sin.squeeze()
  if cos.shape[-1] == hd // 2:
    cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
  seq = Q.shape[2]
  cos, sin = cos[:seq, :hd].to(Q.dtype), sin[:seq, :hd].to(Q.dtype)
  return Q * cos[None, None] + rotate_half(Q) * sin[None, None]


def rope_embedding_backward_ref(dY, cos, sin):
  """VJP of rope_embedding_ref w.r.t. Q with cotangent dY, by torch.autograd."""
  Q = torch.zeros_like(dY, requires_grad=True)
  (g,) = torch.autograd.grad(rope_embedding_ref(Q, cos, sin), Q, grad_outputs=dY)
  return g
