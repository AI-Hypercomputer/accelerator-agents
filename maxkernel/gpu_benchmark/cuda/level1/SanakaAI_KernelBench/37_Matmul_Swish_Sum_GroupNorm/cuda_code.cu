#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

#ifndef warpSize
#define warpSize 32
#endif

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)


// Fused kernel that applies Swish activation, bias addition, and group normalization
// using optimized global memory loads/stores with __ldg() for read-only data and
// vectorized float4 accesses aligned to 128-bit boundaries.

// Each block processes one (sample, group) from a 2D tensor x of shape (N, C), where C is divided
// evenly into num_groups. This kernel assumes that x, bias, gamma, and beta are contiguous and
// 16-byte aligned.

__global__ void fused_swish_bias_groupnorm_aligned_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int N,
    int C,
    int num_groups,
    float epsilon) {

    // Determine which (sample, group) this block is processing
    int blockId = blockIdx.x; // one block per (sample, group)
    int sample = blockId / num_groups;
    int group = blockId % num_groups;
    int group_channels = C / num_groups;  // assume even division
    int base = sample * C + group * group_channels;  // starting index for this group in x

    // Use vectorized processing if possible (processing 4 floats at a time)
    int vec_count = group_channels / 4;  // number of complete float4 vectors
    int rem = group_channels % 4;          // remaining elements

    // Cast pointers for vectorized accesses
    float4* x_vec = reinterpret_cast<float4*>(x + base);
    // For read-only arrays, use __ldg() with vectorized loads
    const float4* bias_vec = reinterpret_cast<const float4*>(bias + group * group_channels);
    const float4* gamma_vec = reinterpret_cast<const float4*>(gamma + group * group_channels);
    const float4* beta_vec = reinterpret_cast<const float4*>(beta + group * group_channels);

    float local_sum = 0.0f;
    float local_sumsq = 0.0f;

    // Step 1: Fused Swish activation and bias addition
    // Process elements in vectorized (float4) manner
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        // Load x vector; cannot use __ldg() here since x is updated
        float4 in_val = x_vec[i];
        
        // Compute Swish activation: v * sigmoid(v)
        float a0 = in_val.x, a1 = in_val.y, a2 = in_val.z, a3 = in_val.w;
        float s0 = a0 * (1.0f / (1.0f + __expf(-a0)));
        float s1 = a1 * (1.0f / (1.0f + __expf(-a1)));
        float s2 = a2 * (1.0f / (1.0f + __expf(-a2)));
        float s3 = a3 * (1.0f / (1.0f + __expf(-a3)));
        
        // Load bias using __ldg() to optimize read-only access
        float4 b_val = __ldg(bias_vec + i);
        s0 += b_val.x;
        s1 += b_val.y;
        s2 += b_val.z;
        s3 += b_val.w;
        
        // Write back the activated value
        float4 out_val = make_float4(s0, s1, s2, s3);
        x_vec[i] = out_val;  // aligned 128-bit store

        // Accumulate for group normalization reduction
        local_sum += (s0 + s1 + s2 + s3);
        local_sumsq += (s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3);
    }
    
    // Process remaining elements that don't fit into a float4
    int offset = vec_count * 4;
    for (int i = threadIdx.x; i < rem; i += blockDim.x) {
        int idx = base + offset + i;
        float val = x[idx];
        float activated = val * (1.0f / (1.0f + __expf(-val))) + __ldg(bias + group * group_channels + offset + i);
        x[idx] = activated;
        local_sum += activated;
        local_sumsq += activated * activated;
    }
    
    // Step 2: Block-level reduction to compute the mean and variance for the group
    extern __shared__ float shared_mem[]; // shared memory for reduction
    float* ssum = shared_mem;              // size: blockDim.x floats
    float* ssumsq = shared_mem + blockDim.x; // size: blockDim.x floats

    unsigned int mask = 0xffffffff;
    // Use warp-level reduction with shuffle operations
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(mask, local_sum, offset);
        local_sumsq += __shfl_down_sync(mask, local_sumsq, offset);
    }
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    if (lane == 0) {
        ssum[warp_id] = local_sum;
        ssumsq[warp_id] = local_sumsq;
    }
    __syncthreads();

    float group_sum = 0.0f;
    float group_sumsq = 0.0f;
    if (threadIdx.x == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 0; i < num_warps; i++) {
            group_sum += ssum[i];
            group_sumsq += ssumsq[i];
        }
        float mean = group_sum / group_channels;
        float var = group_sumsq / group_channels - mean * mean;
        ssum[0] = mean;                // store mean in shared memory
        ssumsq[0] = rsqrtf(var + epsilon); // store inv_std
    }
    __syncthreads();
    
    float group_mean = ssum[0];
    float inv_std = ssumsq[0];

    // Step 3: Second pass - Normalize the values and apply gamma and beta scaling
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float4 val = x_vec[i];
        // Load gamma and beta with aligned __ldg() accesses
        float4 gamma_val = __ldg(gamma_vec + i);
        float4 beta_val = __ldg(beta_vec + i);
        val.x = ((val.x - group_mean) * inv_std) * gamma_val.x + beta_val.x;
        val.y = ((val.y - group_mean) * inv_std) * gamma_val.y + beta_val.y;
        val.z = ((val.z - group_mean) * inv_std) * gamma_val.z + beta_val.z;
        val.w = ((val.w - group_mean) * inv_std) * gamma_val.w + beta_val.w;
        x_vec[i] = val;
    }
    for (int i = threadIdx.x; i < rem; i += blockDim.x) {
        int idx = base + offset + i;
        float g = __ldg(gamma + group * group_channels + offset + i);
        float b = __ldg(beta + group * group_channels + offset + i);
        float val = x[idx];
        x[idx] = ((val - group_mean) * inv_std) * g + b;
    }
}


// Forward function: applies a linear transformation followed by the fused kernel
// that performs Swish activation, bias addition, and group normalization.
// The kernel launch ensures that global memory accesses for bias, gamma, and beta are
// optimized via __ldg() and vectorized (float4) operations on 128-bit aligned data.

torch::Tensor forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor weight_bias,
    torch::Tensor bias,
    torch::Tensor group_norm_weight,
    torch::Tensor group_norm_bias,
    int num_groups) {

    CHECK_INPUT(x);
    CHECK_INPUT(weight);
    CHECK_INPUT(weight_bias);
    CHECK_INPUT(bias);
    CHECK_INPUT(group_norm_weight);
    CHECK_INPUT(group_norm_bias);

    // Perform matrix multiplication (linear layer)
    auto x_linear = torch::linear(x, weight, weight_bias);
    
    int N = x_linear.size(0);
    int C = x_linear.size(1);

    // Launch configuration: one block per (sample, group)
    int blocks = N * num_groups;
    int threads = 128;  // tunable block size
    int group_channels = C / num_groups;  // assume divisible

    // Shared memory for reduction: 2 * threads * sizeof(float)
    size_t shared_mem_size = threads * 2 * sizeof(float);

    fused_swish_bias_groupnorm_aligned_kernel<<<blocks, threads, shared_mem_size>>>(
        x_linear.data_ptr<float>(),
        bias.data_ptr<float>(),
        group_norm_weight.data_ptr<float>(),
        group_norm_bias.data_ptr<float>(),
        N, C, num_groups, 1e-5f);

    return x_linear;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Fused Swish, Bias Addition, and Group Normalization with aligned __ldg() accesses");
}
