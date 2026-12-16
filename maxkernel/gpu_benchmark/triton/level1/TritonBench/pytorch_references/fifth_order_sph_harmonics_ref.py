"""PyTorch reference for TritonBench-G fifth_order_sph_harmonics.py (degree-5 real spherical harmonics).

Derived from the textbook definition, NOT from the kernel's polynomial constants:
  Y_{l,m}(theta, phi) = sqrt(2) N_l^m P_l^m(cos theta) cos(m phi)      m > 0
  Y_{l,0}             =         N_l^0 P_l(cos theta)
  Y_{l,-m}            = sqrt(2) N_l^m P_l^m(cos theta) sin(m phi)      m > 0
with P_l^m(u) = (1-u^2)^(m/2) d^m/du^m P_l(u) (no Condon-Shortley phase), the 'component' normalisation
N_l^m = sqrt((2l+1) (l-m)!/(l+m)!) (so that sum_m Y_lm^2 = 2l+1 on the unit sphere), multiplied by r^l so the
result is a homogeneous polynomial of degree l in the (un-normalised) coordinates. The frame is e3nn's: the input's
y axis is the polar axis, i.e. standard (x_s, y_s, z_s) = (z, x, y), and outputs are ordered m = -l .. l.
Whether this convention (frame, phase, normalisation) is the one the kernel implements is exactly what the
execution check measures; a per-component sign or scale difference would show up as a mismatch.
"""
import math

import numpy as np
import torch

L = 5


def fifth_order_sph_harmonics_ref(coords: torch.Tensor) -> torch.Tensor:
  """coords (..., 3) -> (..., 11), computed in float64 and cast back to coords.dtype."""
  c = coords.double()
  x, y, z = c[..., 0], c[..., 1], c[..., 2]
  xs, ys, zs = z, x, y  # standard frame with zs polar
  r = torch.sqrt(x * x + y * y + z * z)
  u = zs / r
  leg = np.polynomial.legendre.Legendre.basis(L)
  out = [None] * (2 * L + 1)
  w = torch.complex(xs, ys)
  for m in range(0, L + 1):
    coef = leg.deriv(m).convert(kind=np.polynomial.Polynomial).coef if m > 0 else leg.convert(kind=np.polynomial.Polynomial).coef
    pm = torch.zeros_like(u)
    for a in reversed(list(coef)):  # Horner
      pm = pm * u + float(a)
    radial = r ** (L - m) * pm  # r^(l-m) * d^m P_l/du^m (u)
    norm = math.sqrt((2 * L + 1) * math.factorial(L - m) / math.factorial(L + m))
    if m == 0:
      out[L] = norm * radial
    else:
      wm = w ** m  # (xs + i ys)^m = rho^m e^{i m phi}
      out[L + m] = math.sqrt(2.0) * norm * radial * wm.real
      out[L - m] = math.sqrt(2.0) * norm * radial * wm.imag
  return torch.stack(out, dim=-1).to(coords.dtype)
