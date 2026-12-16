# NVIDIA CUDA Samples Benchmark (Tier 1B — 16 Ops)

16 standalone CUDA benchmarks curated for non-ML domain generalization across computational finance, image/signal processing, PDE/CV stencils, N-body physics, parallel primitives, and row-wise normalization.

## Sources & Licenses

- **15 benchmarks** from [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) at commit `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878` (BSD-3-Clause).
- **`vector_norm`** from [pytorch/pytorch](https://github.com/pytorch/pytorch) at commit `f18c9c7811cfd7e5d9558e3f0df8e01e2e8d8a3b` (`aten/src/ATen/native/cuda/layer_norm_kernel.cu`, BSD-3-Clause), implementing `RowwiseMomentsCUDAKernel<rms_norm=true>`.

## Layout & Isolation Rule

Each benchmark folder contains **only** the CUDA kernel source (`.cu` / `.cuh`) and its directly required non-CPU local headers (`.h` / `.cuh`). All CPU reference implementations (`*_gold.cpp`, `*_cpu.cpp`, `*_Reference.*`, `bodysystemcpu*.h`, `main.cpp`) are excluded so coding agents must port from the CUDA kernel alone.

## Benchmarks

| # | Benchmark | Category | CUDA Kernel | Primary File | Description |
| --- | --- | --- | --- | --- | --- |
| 1 | `asian_option_mc` | Computational Finance | `computeValue` | `asian_option_mc/src/pricingengine.cu` | Monte Carlo simulation of arithmetic-average Asian call option price over geometric Brownian motion paths with present-value discounting. |
| 2 | `binomial_options` | Computational Finance | `binomialOptionsKernel` | `binomial_options/binomialOptions_kernel.cu` | American/European call option valuation using a recombining binomial tree lattice with 2,048-step backward induction dynamic programming. |
| 3 | `sobol_qrng` | Computational Finance / Bitwise | `sobolGPU_kernel` | `sobol_qrng/sobol_gpu.cu` | Sobol quasi-random number sequence generator using Gray code bitwise XOR operations across 32 direction numbers per dimension. |
| 4 | `bilateral_filter` | Image Processing | `d_bilateral_filter` | `bilateral_filter/bilateral_kernel.cu` | 2D non-linear edge-preserving bilateral filter combining spatial Gaussian domain weights and intensity Euclidean range weights with clamped (edge) boundaries. |
| 5 | `image_denoising_nlm` | Image Processing | `NLM` | `image_denoising_nlm/imageDenoising_nlm_kernel.cuh` | 2D Non-Local Means (NLM) adaptive image denoising computing patch similarity distances across a search window with threshold counting and LERP blending. |
| 6 | `separable_convolution` | Image Processing | `convolutionRowsKernel` | `separable_convolution/convolutionSeparable.cu` | 2D separable spatial convolution performing sequential 17-tap horizontal row filtering and vertical column filtering with zero-padded halos. |
| 7 | `dct8x8` | Signal & Image Processing | `CUDAkernel2DCT` | `dct8x8/dct8x8_kernel2.cuh` | Blocked 8x8 2D Discrete Cosine Transform (DCT-II) separating each spatial block via orthogonal cosine basis matrix multiplications. |
| 8 | `dwt_haar_1d` | Signal Processing | `dwtHaar1D` | `dwt_haar_1d/dwtHaar1D_kernel.cuh` | Multi-level 1D Discrete Wavelet Transform (DWT) using the Haar basis across batched 1D signals, decomposing into hierarchical approximation and detail coefficients. |
| 9 | `fast_walsh_transform` | Signal Processing | `fwtBatch1Kernel` | `fast_walsh_transform/fastWalshTransform_kernel.cuh` | Batched 1D Fast Walsh-Hadamard Transform (FWHT) executing butterfly stages of radix-2 additions and subtractions without twiddle multiplications. |
| 10 | `fdtd3d_stencil` | Stencil / PDE Solvers | `FiniteDifferencesKernel` | `fdtd3d_stencil/FDTD3dGPUKernel.cuh` | 3D 25-point star acoustic wave finite-difference time-domain (FDTD) stencil of radius 4 updating interior volume elements while preserving boundary halos. |
| 11 | `optical_flow_jacobi` | Stencil / Computer Vision | `JacobiIteration` | `optical_flow_jacobi/solverKernel.cuh` | Horn-Schunck variational optical flow Jacobi relaxation step updating horizontal and vertical displacement fields via 4-neighbor spatial averages coupled with image derivatives. |
| 12 | `nbody_simulation` | Physics Simulation | `integrateBodies` | `nbody_simulation/bodysystemcuda.cu` | All-pairs gravitational N-body simulation computing pairwise softening-regularized inverse-square forces and leapfrog Euler integration. |
| 13 | `bitonic_sort` | Parallel Primitives | `bitonicSortShared` | `bitonic_sort/bitonicSort.cu` | Batched parallel Bitonic sorting network sorting key-value pairs in ascending order along the last axis across comparator stages. |
| 14 | `histogram_256` | Parallel Primitives | `histogram256Kernel` | `histogram_256/histogram256.cu` | 256-bin byte histogram unpacking four 8-bit unsigned bytes ([7:0], [15:8], [23:16], [31:24]) from each 32-bit word and accumulating exact bin counts. |
| 15 | `prefix_scan` | Parallel Primitives | `scanExclusiveShared` | `prefix_scan/scan.cu` | Batched exclusive parallel prefix sum (scan) across 2,048-element rows using a work-efficient tree reduction (upsweep + downsweep). |
| 16 | `vector_norm` | ML Primitives / Reduction | `RowwiseMomentsCUDAKernel<rms_norm=true>` | `vector_norm/layer_norm_kernel.cu` | Row-wise Root Mean Square Layer Normalization (RMSNorm). |

## Notes

- **`prefix_scan`**: In `NVIDIA/cuda-samples`, `scanExclusiveShared` is defined in `cpp/2_Concepts_and_Techniques/scan/scan.cu` (there is no `scan_kernel.cuh`); `scan.cu` and `scan_common.h` are included.
- **`vector_norm`**: Includes PyTorch ATen's `layer_norm_kernel.cu`, which implements `RowwiseMomentsCUDAKernel<T, T_ACC, rms_norm>` for RMSNorm.
