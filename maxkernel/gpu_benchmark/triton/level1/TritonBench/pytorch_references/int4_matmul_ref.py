"""PyTorch reference for TritonBench-G int4_matmul.py (matmul_dequantize_int4_s2)."""
import torch


def pack_int4(w4, zp4):
  """Packs int4 codes the way the kernel reads them.

  w4: (K, N) ints in [0, 15] -> qweight int32 (K//8, N), nibble (k % 8) of row k//8.
  zp4: (G, N) ints in [0, 15] -> qzeros int32 (G, N//8), nibble (n % 8) of column n//8.
  """
  K, N = w4.shape
  G = zp4.shape[0]
  qw = torch.zeros(K // 8, N, dtype=torch.int64)
  for i in range(8):
    qw |= w4[i::8].to(torch.int64) << (4 * i)
  qz = torch.zeros(G, N // 8, dtype=torch.int64)
  for i in range(8):
    qz |= zp4[:, i::8].to(torch.int64) << (4 * i)
  to32 = lambda t: torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
  return to32(qw), to32(qz)


def dequant_weight_ref(w4, zp4, scales, group_size):
  """W[k, n] = (w4[k, n] - zp4[k // group, n]) * scales[k // group, n], float64."""
  g = torch.arange(w4.shape[0]) // group_size
  return (w4.double() - zp4.double()[g]) * scales.double()[g]


def matmul_dequantize_int4_ref(x, w4, zp4, scales, group_size):
  return x.double() @ dequant_weight_ref(w4, zp4, scales, group_size)
