# SakanaAI CUDA Benchmark (33 Level-2 Ops)

33 CUDA kernels extracted from [SakanaAI/AI-CUDA-Engineer-Archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive) (`level_2` split, license: CC-BY-4.0), corresponding to the 33 KernelBench Level-2 operators used in JaxBench (`18p`–`50p`).

## Selection Criteria

For each of the 33 `Task_ID`s in the `level_2` split:
1. Filter to rows with `Correct == True` and a `__global__` CUDA device kernel in `CUDA_Code`.
2. Select the kernel with the highest `CUDA_Speedup_Native` (ties broken by lowest `CUDA_Runtime`, lowest `Max_Diff`, then `Kernel_Name`). For all 33 ops, maximizing `CUDA_Speedup_Native` selects the same kernel as minimizing `CUDA_Runtime`.

## Layout

Each operator lives in `<Op_Name>/cuda_code.cu` with no accompanying PyTorch reference inside the operator directory, so agents given an operator directory see only the CUDA source. Full provenance and timing metadata are recorded in `metadata.json`.

## Notes & Caveats

- **KernelBench v0 differences (`Task_ID` 41, 45, 66):** SakanaAI's archive was built on KernelBench v0, where tasks `41`, `45`, and `66` have different names and `forward()` computations from current `KernelBench/level2` (`41_Gemm_BatchNorm_GELU_ReLU`, `45_Gemm_Sigmoid_LogSumExp`, `66_Matmul_Dropout_Softmax`). All three are included under their SakanaAI `Op_Name` so the full 33-op set is present.
- **Task 41 (`41_Gemm_BatchNorm_GELU_GroupNorm_Mean_ReLU`):** The fastest overall row (`1.01x`, `41_Gemm_BatchNorm_GELU_GroupNorm_Mean_ReLU`) is a LibTorch C++ wrapper (`torch::linear`, `torch::batch_norm`, etc.) with no `__global__` CUDA kernel. Requiring `__global__` selects the fastest actual CUDA kernel (`41_gemm_bn_gelu_gn_mean_relu_atomic_optimized_base_base`, `0.48x`).
- **Task 23 (`23_Conv3d_GroupNorm_Mean`):** In KernelBench v0 the reference output is degenerate, allowing the top SakanaAI kernel (`128.51x`) to shortcut the computation. Treat its speedup accordingly.
- **v0 input shapes:** All runtimes and speedups below are SakanaAI's measurements on KernelBench v0 GPU shapes (not JaxBench TPU-saturated shapes).

## Summary Table

| JaxBench ID | Task ID | Op Name | Selected Kernel | CUDA (ms) | Speedup (Native) | Speedup (Compile) | Correct Kernels | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 18p | 1 | `1_Conv2D_ReLU_BiasAdd` | `block_size_optimized_base` | 0.038 | 1.17x | 1.49x | 67 |  |
| 19p | 9 | `9_Matmul_Subtract_Multiply_ReLU` | `2d_grid_stride_loops_base` | 0.006 | 4.05x | 2.63x | 277 |  |
| 20p | 12 | `12_Gemm_Multiply_LeakyReLU` | `12_gemm_warp_primitives_base` | 0.032 | 1.30x | 2.32x | 79 |  |
| 21p | 14 | `14_Gemm_Divide_Sum_Scaling` | `14_Gemm_Divide_Sum_Scaling` | 0.008 | 2.52x | 6.31x | 66 |  |
| 22p | 17 | `17_Conv2d_InstanceNorm_Divide` | `unrolled_fused_conv_instnorm_base_base` | 0.035 | 1.79x | 1.62x | 55 |  |
| 23p | 18 | `18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp` | `adaptive_batch_sequence_ops_edit_1` | 0.006 | 14.42x | 2.64x | 61 |  |
| 24p | 22 | `22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish` | `22_matmul_scale_residualadd_clamp_logsumexp_mish_even_workload_edit_1` | 0.029 | 2.19x | 1.49x | 52 |  |
| 25p | 23 | `23_Conv3d_GroupNorm_Mean` | `fused_ops_combined_base` | 0.007 | 128.51x | 82.34x | 72 | KernelBench v0 reference output is degenerate (mean(group_norm.bias)); verify before trusting speedup |
| 26p | 28 | `28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply` | `28_bmm_instancenorm_ldg_aligned_base` | 0.010 | 3.50x | 2.39x | 47 |  |
| 27p | 29 | `29_Matmul_Mish_Mish` | `29_Matmul_Mish_Mish` | 0.006 | 3.65x | 9.33x | 61 |  |
| 28p | 34 | `34_ConvTranspose3d_LayerNorm_GELU_Scaling` | `balanced_load_kernel_base` | 42.488 | 1.07x | 0.21x | 78 |  |
| 29p | 37 | `37_Matmul_Swish_Sum_GroupNorm` | `fused_swish_bias_groupnorm_aligned_base` | 0.029 | 1.50x | 1.53x | 81 |  |
| 30p | 40 | `40_Matmul_Scaling_ResidualAdd` | `warp_level_matmul_base` | 0.007 | 3.92x | 3.10x | 71 |  |
| 31p | 41 | `41_Gemm_BatchNorm_GELU_GroupNorm_Mean_ReLU` | `41_gemm_bn_gelu_gn_mean_relu_atomic_optimized_base_base` | 0.119 | 0.48x | 0.31x | 14 | KernelBench v0 op name/computation differs from current KernelBench/level2 (41_Gemm_BatchNorm_GELU_ReLU); Skipped faster LibTorch-only wrapper (1.01x, no __global__) in favor of fastest __global__ CUDA kernel |
| 32p | 45 | `45_Gemm_Sigmoid_Sum_LogSumExp` | `fused_gemm_sigmoid_logsumexp_base` | 0.008 | 5.98x | 2.74x | 56 | KernelBench v0 op name/computation differs from current KernelBench/level2 (45_Gemm_Sigmoid_LogSumExp) |
| 33p | 47 | `47_Conv3d_Mish_Tanh` | `modular_fused_mish_tanh_base` | 0.102 | 1.09x | 0.95x | 76 |  |
| 34p | 52 | `52_Conv2d_Activation_BatchNorm` | `blocksize_fused_opt_base` | 0.059 | 1.70x | 1.14x | 66 |  |
| 35p | 53 | `53_Gemm_Scaling_Hardtanh_GELU` | `ldg_and_alignment_optimization_base` | 0.025 | 1.81x | 1.78x | 79 |  |
| 36p | 57 | `57_Conv2d_ReLU_HardSwish` | `balanced_workload_conv2d_base` | 0.037 | 1.63x | 1.46x | 72 |  |
| 37p | 59 | `59_Matmul_Swish_Scaling` | `59_matmul_swish_scaling_2d_blocks_base` | 0.023 | 1.91x | 1.94x | 88 |  |
| 38p | 66 | `66_Matmul_Dropout_Mean_Softmax` | `66_Matmul_Dropout_Mean_Softmax` | 0.005 | 6.47x | 11.33x | 69 | KernelBench v0 op name/computation differs from current KernelBench/level2 (66_Matmul_Dropout_Softmax) |
| 39p | 67 | `67_Conv2d_GELU_GlobalAvgPool` | `balanced_workload_distribution_base` | 0.026 | 1.63x | 2.28x | 66 |  |
| 40p | 75 | `75_Gemm_GroupNorm_Min_BiasAdd` | `fused_groupnorm_min_base` | 0.021 | 1.51x | 2.10x | 51 |  |
| 41p | 76 | `76_Gemm_Add_ReLU` | `combined_warp_tile_base` | 0.029 | 0.93x | 1.54x | 82 |  |
| 42p | 80 | `80_Gemm_Max_Subtract_GELU` | `warp_aligned_gemm_base_edit_1` | 0.025 | 1.70x | 1.81x | 59 |  |
| 43p | 84 | `84_Gemm_BatchNorm_Scaling_Softmax` | `fused_gemm_bn_softmax_streams_edit_1` | 0.038 | 1.50x | 0.81x | 39 |  |
| 44p | 86 | `86_Matmul_Divide_GELU` | `block_size_optimized_fused_kernel_base_base` | 0.032 | 0.92x | 1.63x | 81 |  |
| 45p | 88 | `88_Gemm_GroupNorm_Swish_Multiply_Swish` | `fused_multistream_base` | 0.024 | 1.95x | 1.98x | 59 |  |
| 46p | 92 | `92_Conv2d_GroupNorm_Tanh_HardSwish_ResidualAdd_LogSumExp` | `optimal_block_size_kernel_base` | 0.061 | 1.86x | 1.06x | 43 |  |
| 47p | 95 | `95_Matmul_Add_Swish_Tanh_GELU_Hardtanh` | `warp_level_vec_ldg_opt_edit_1` | 0.009 | 5.91x | 8.85x | 80 |  |
| 48p | 97 | `97_Matmul_BatchNorm_BiasAdd_Divide_Swish` | `block_experiment_fused_bn_swish_base` | 0.026 | 2.28x | 1.94x | 65 |  |
| 49p | 98 | `98_Matmul_AvgPool_GELU_Scale_Max` | `fused_pipeline_base` | 0.030 | 1.04x | 1.50x | 70 |  |
| 50p | 99 | `99_Matmul_GELU_Softmax` | `balanced_workload_fused_kernel_base` | 0.010 | 2.78x | 2.26x | 63 |  |
