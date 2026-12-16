"""PyTorch reference for TritonBench-G triton_conv2d_fwd.py (attorch conv2d_forward)."""
import torch
import torch.nn.functional as F


def triton_conv2d_fwd_ref(x: torch.Tensor, weight: torch.Tensor, stride_height: int, stride_width: int,
                          padding_height: int, padding_width: int, groups: int, fp16: bool = False) -> torch.Tensor:
  """Zero-padded, bias-free, dilation-1 grouped conv2d; NCHW input, weight [out, in/groups, kh, kw]; float32 output.

  fp16=True mirrors the kernel flag: input and weight are rounded to float16 first, the products are still
  accumulated in float32.
  """
  if fp16:
    x, weight = x.half(), weight.half()
  return F.conv2d(x.float(), weight.float(), bias=None, stride=(stride_height, stride_width),
                  padding=(padding_height, padding_width), dilation=1, groups=groups)
