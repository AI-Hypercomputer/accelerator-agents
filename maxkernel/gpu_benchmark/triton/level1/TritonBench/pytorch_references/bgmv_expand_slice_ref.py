"""PyTorch reference for TritonBench-G bgmv_expand_slice.py (vLLM multi-LoRA batched GEMV, 'expand' into a column slice)."""
import torch


def bgmv_expand_slice_ref(inputs: torch.Tensor, lora_b_weights: torch.Tensor, output_tensor: torch.Tensor,
                          lora_indices: torch.Tensor, slice_offset: int, slice_size: int,
                          add_inputs: bool = True) -> torch.Tensor:
  """Returns the expected content of output_tensor after the call (the kernel works in place).

  For every batch row b with adapter idx = lora_indices[b] != -1:
      y = lora_b_weights[idx] (N, K) @ inputs[b] (K)
      output[b, slice_offset:slice_offset + N] = y (+ previous content if add_inputs)
  Rows with idx == -1 and columns outside the slice keep their previous content.
  The product is computed in float32 from the given (half) values and cast to the output dtype.
  """
  w = lora_b_weights
  if w.dim() == 4:
    w = w.squeeze(1)
  n = w.shape[-2]
  assert n == slice_size
  out = output_tensor.clone()
  sel = lora_indices != -1
  y = torch.einsum("bnk,bk->bn", w[lora_indices[sel].long()].float(), inputs[sel].float())
  cols = slice(slice_offset, slice_offset + n)
  if add_inputs:
    y = y + output_tensor[sel, cols].float()
  out[sel, cols] = y.to(out.dtype)
  return out
