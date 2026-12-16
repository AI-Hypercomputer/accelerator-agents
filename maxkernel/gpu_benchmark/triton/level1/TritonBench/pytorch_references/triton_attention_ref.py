"""PyTorch reference for TritonBench-G triton_attention.py (causal flash attention with backward)."""
import torch


def triton_attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
  """softmax(q @ k^T * sm_scale + causal_mask) @ v over (Z, H, N_CTX, D) tensors, computed in float32.

  Equals F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=sm_scale). The kernel is fp16-in/fp16-out
  with float32 internals; this reference upcasts the fp16 inputs to float32 and returns float32 (differentiable,
  so torch.autograd on it gives the dq/dk/dv goldens).
  """
  q, k, v = q.float(), k.float(), v.float()
  n = q.shape[-2]
  s = torch.matmul(q, k.transpose(-1, -2)) * sm_scale
  causal = torch.ones(n, n, dtype=torch.bool).tril()
  s = s.masked_fill(~causal, float("-inf"))
  return torch.matmul(torch.softmax(s, dim=-1), v)
