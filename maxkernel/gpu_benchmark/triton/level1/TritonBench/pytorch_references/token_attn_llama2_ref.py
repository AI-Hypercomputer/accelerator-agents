"""PyTorch reference for TritonBench-G token_attn_llama2.py (token_att_fwd): decode-step attention scores."""
import torch


def token_att_fwd_ref(q, k, att_out, B_Loc, B_Start_Loc, B_Seqlen, max_input_len):
  """Returns a copy of att_out with, for each request b, head h, n < L_b:

    att[h, s_b + n] = D**-0.5 * dot(q[b, h], k[B_Loc[b, max_input_len - L_b + n], h // g])

  q (batch, H, D); k (total_tokens, H_kv, D); att_out (H, total_att); B_Loc (batch, max_input_len) right-aligned
  token indices; g = H // H_kv. Positions not covered by any request keep their previous value.
  Math in float32, result cast to att_out dtype.
  """
  H, D = q.shape[1], q.shape[2]
  g = H // k.shape[1]
  out = att_out.clone()
  for b in range(B_Loc.shape[0]):
    L, s = int(B_Seqlen[b]), int(B_Start_Loc[b])
    idx = B_Loc[b, max_input_len - L:max_input_len].long()
    kb = k[idx].float().repeat_interleave(g, dim=1)  # (L, H, D)
    att = (kb * q[b].float()[None]).sum(-1).T * (1.0 / (D ** 0.5))  # (H, L)
    out[:, s:s + L] = att.to(out.dtype)
  return out
