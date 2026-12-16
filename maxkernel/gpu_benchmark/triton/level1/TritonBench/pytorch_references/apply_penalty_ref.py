"""PyTorch reference for TritonBench-G apply_penalty.py (apply_penalty). Functional: returns the new logits."""
import torch


def apply_penalty_ref(logits, presence_penalty, frequency_penalty, repetition_penalty, p_token_ids, p_token_counts,
                      p_cumsum_seq_len):
  """Sampling penalties on the logits of previously generated tokens (ragged CSR layout).

  For row b, the seen tokens are ids = p_token_ids[c[b]:c[b+1]] (unique within the row) with counts
  p_token_counts[c[b]:c[b+1]]. For those entries: repetition penalty (l / r if l > 0 else l * r), then
  minus count * frequency_penalty[b], minus presence_penalty[b]. Other logits unchanged.
  Arithmetic in float32, result cast back to logits.dtype.
  """
  out = logits.clone()
  for b in range(logits.shape[0]):
    lo, hi = int(p_cumsum_seq_len[b]), int(p_cumsum_seq_len[b + 1])
    ids = p_token_ids[lo:hi].long()
    cnt = p_token_counts[lo:hi].float()
    l = logits[b, ids].float()
    r = float(repetition_penalty[b])
    l = torch.where(l > 0, l / r, l * r)
    l = l - cnt * float(frequency_penalty[b]) - float(presence_penalty[b])
    out[b, ids] = l.to(logits.dtype)
  return out
