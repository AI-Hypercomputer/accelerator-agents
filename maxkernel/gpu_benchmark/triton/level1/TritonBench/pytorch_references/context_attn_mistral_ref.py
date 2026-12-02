"""PyTorch reference for TritonBench-G context_attn_mistral.py (lightllm packed-batch causal sliding-window attention, GQA)."""
import torch
import torch.nn.functional as F


def context_attn_mistral_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o_prev: torch.Tensor,
                             b_start_loc: torch.Tensor, b_seq_len: torch.Tensor, max_input_len: int,
                             sliding_window: int, block: int = 128) -> torch.Tensor:
  """Returns the expected content of `o` after context_attention_fwd(..., max_input_len, sliding_window).

  q, o: (total_tokens, H, D); k, v: (total_tokens, H_kv, D) with H = H_kv * group; query head h uses kv head h // group.
  Request b owns rows [b_start_loc[b], b_start_loc[b] + b_seq_len[b]) and is attended on its own: token i attends to
  tokens j of the same request with i - sliding_window < j <= i, scale 1/sqrt(D). Only the first
  ceil(max_input_len / block) * block rows of each request are written; all other rows keep their previous content.
  Computed in float32 from the given (fp16) values and cast to o's dtype.
  """
  out = o_prev.clone()
  group = q.shape[1] // k.shape[1]
  covered = -(-max_input_len // block) * block
  for start, length in zip(b_start_loc.tolist(), b_seq_len.tolist()):
    s = slice(start, start + length)
    qb = q[s].float().transpose(0, 1)  # (H, L, D)
    kb = k[s].float().repeat_interleave(group, dim=1).transpose(0, 1)
    vb = v[s].float().repeat_interleave(group, dim=1).transpose(0, 1)
    i = torch.arange(length)[:, None]
    j = torch.arange(length)[None, :]
    allowed = (j <= i) & (j > i - sliding_window)  # True = may attend
    ob = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=allowed).transpose(0, 1)  # (L, H, D)
    n = min(length, covered)
    out[start:start + n] = ob[:n].to(out.dtype)
  return out
