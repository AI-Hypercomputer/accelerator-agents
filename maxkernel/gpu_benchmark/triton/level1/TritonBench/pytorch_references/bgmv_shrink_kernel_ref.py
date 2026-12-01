"""PyTorch reference for TritonBench-G bgmv_shrink_kernel.py (vLLM multi-LoRA batched GEMV, 'shrink')."""
import torch


def bgmv_shrink_ref(inputs: torch.Tensor, lora_a_weights: torch.Tensor, output_tensor: torch.Tensor,
                    lora_indices: torch.Tensor, scaling: float = 1.0) -> torch.Tensor:
  """Returns the expected content of output_tensor after the call (the kernel works in place).

  For every batch row b with adapter idx = lora_indices[b] != -1:
      output[b, :N] += scaling * lora_a_weights[idx] (N, K) @ inputs[b] (K)
  (the file hard-codes SPLIT_K=64, so the kernel always ACCUMULATES into the existing output). Rows with idx == -1
  keep their previous content. Computed in float32 from the given (half) values and cast to the output dtype.
  """
  w = lora_a_weights
  if w.dim() == 4:
    w = w.squeeze(1)
  n = w.shape[-2]
  out = output_tensor.clone()
  sel = lora_indices != -1
  y = scaling * torch.einsum("bnk,bk->bn", w[lora_indices[sel].long()].float(), inputs[sel].float())
  out[sel, :n] = (output_tensor[sel, :n].float() + y).to(out.dtype)
  return out
