"""PyTorch reference for TritonBench-G fp4_to_bf16.py (triton_f4_to_bf16)."""
import torch


def fp4_e2m1_decode(nib: torch.Tensor) -> torch.Tensor:
  """Decodes 4-bit e2m1 codes (int tensor, values 0..15) to float32 from the format definition.

  Bits [s e1 e0 m]: 1 sign, 2 exponent, 1 mantissa bit, exponent bias 1.
  Normal (e > 0): (-1)^s * 2^(e - 1) * (1 + m/2). Subnormal (e == 0): (-1)^s * 2^(1 - 1) * (m/2), i.e. 0 or 0.5.
  """
  nib = nib.long()
  s = (nib >> 3) & 1
  e = (nib >> 1) & 3
  m = (nib & 1).float()
  normal = torch.pow(torch.tensor(2.0), (e - 1).float()) * (1.0 + m / 2.0)
  sub = m / 2.0
  mag = torch.where(e > 0, normal, sub)
  return torch.where(s == 1, -mag, mag)


def fp4_to_bf16_ref(x: torch.Tensor, high_nibble_first: bool = True) -> torch.Tensor:
  """x: uint8 [..., N], two fp4 codes per byte -> bfloat16 [..., 2N].

  high_nibble_first=True: out[..., 2i] comes from bits 7:4 of byte i, out[..., 2i+1] from bits 3:0.
  """
  hi = (x >> 4) & 0xF
  lo = x & 0xF
  pair = (hi, lo) if high_nibble_first else (lo, hi)
  codes = torch.stack(pair, dim=-1).flatten(-2)
  return fp4_e2m1_decode(codes).to(torch.bfloat16)
