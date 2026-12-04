#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

namespace py = pybind11;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ void load_vector4(const float* addr, float4& v) {
    float4 tmp = *reinterpret_cast<const float4*>(addr);
    v = tmp;
}

__global__ void fused_kernel(
    const float* __restrict__ x,                    // [N, K]
    const float* __restrict__ gemm_weight,          // [M, K]
    const float* __restrict__ gemm_bias,            // [M]
    const float* __restrict__ batch_norm_weight,    // [M]
    const float* __restrict__ batch_norm_bias,      // [M]
    const float* __restrict__ bn_running_mean,      // [M]
    const float* __restrict__ bn_running_var,       // [M]
    const float* __restrict__ group_norm_weight,    // [M]
    const float* __restrict__ group_norm_bias,      // [M]
    int num_groups,
    int N,                                          // batch size
    int K,                                          // input feature dimension
    int M,                                          // output feature dimension
    float* __restrict__ output                      // [N, 1]
) {
    extern __shared__ float shared_mem[];
    float* s_data = shared_mem;                     // size = M floats
    float* s_group_stats = &shared_mem[M];          // size = num_groups * 2 floats

    const int tid = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const int n = blockIdx.x;

    // Step 1: GEMM + BatchNorm + GELU using vectorized loads where possible
    for (int m_start = warp_id * 32; m_start < M; m_start += n_warps * 32) {
        const int m = m_start + lane_id;
        if (m < M) {
            float dot = 0.0f;
            
            // Use vectorized loads for aligned memory access
            const int k_vec4 = K / 4;
            const int k_rem = K % 4;
            
            float4 x_vec, w_vec;
            for (int k = 0; k < k_vec4; k++) {
                load_vector4(&x[n * K + k * 4], x_vec);
                load_vector4(&gemm_weight[m * K + k * 4], w_vec);
                dot += x_vec.x * w_vec.x + x_vec.y * w_vec.y + 
                       x_vec.z * w_vec.z + x_vec.w * w_vec.w;
            }
            
            // Handle remaining elements
            for (int k = k_vec4 * 4; k < K; k++) {
                dot += x[n * K + k] * gemm_weight[m * K + k];
            }
            
            float val = dot + gemm_bias[m];
            val = (val - bn_running_mean[m]) / sqrtf(bn_running_var[m] + 1e-5f);
            val = val * batch_norm_weight[m] + batch_norm_bias[m];
            val = 0.5f * val * (1.0f + erff(val / 1.41421356f));
            s_data[m] = val;
        }
    }
    __syncthreads();

    // Step 2: Group Normalization with minimal synchronization
    const int group_size = M / num_groups;
    
    for (int g = warp_id; g < num_groups; g += n_warps) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        
        // Vectorized loads for group statistics
        for (int i = lane_id; i < group_size; i += 32) {
            const int idx = g * group_size + i;
            if (idx < M) {
                const float val = s_data[idx];
                sum += val;
                sum_sq += val * val;
            }
        }
        
        sum = warp_reduce_sum(sum);
        sum_sq = warp_reduce_sum(sum_sq);
        
        if (lane_id == 0) {
            const float mean = sum / group_size;
            const float var = fmaxf((sum_sq / group_size) - (mean * mean), 0.0f);
            s_group_stats[g * 2] = mean;
            s_group_stats[g * 2 + 1] = var;
        }
    }
    __syncthreads();

    // Apply group normalization with vectorized processing
    for (int m_start = warp_id * 32; m_start < M; m_start += n_warps * 32) {
        const int m = m_start + lane_id;
        if (m < M) {
            const int g = m / group_size;
            const float mean = s_group_stats[g * 2];
            const float var = s_group_stats[g * 2 + 1];
            float val = (s_data[m] - mean) / sqrtf(var + 1e-5f);
            val = val * group_norm_weight[m] + group_norm_bias[m];
            s_data[m] = val;
        }
    }
    __syncthreads();

    // Step 3: Final reduction using warp-level primitives
    float local_sum = 0.0f;
    
    // Vectorized final reduction
    for (int m = tid; m < M; m += blockDim.x) {
        local_sum += s_data[m];
    }
    
    local_sum = warp_reduce_sum(local_sum);
    
    if (lane_id == 0) {
        s_data[warp_id] = local_sum;
    }
    __syncthreads();
    
    if (tid == 0) {
        float final_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_warps; i++) {
            final_sum += s_data[i];
        }
        float mean = final_sum / M;
        output[n] = mean > 0.0f ? mean : 0.0f;
    }
}

torch::Tensor forward(
    const torch::Tensor& x,
    const torch::Tensor& gemm_weight,
    const torch::Tensor& gemm_bias,
    const torch::Tensor& batch_norm_weight,
    const torch::Tensor& batch_norm_bias,
    const torch::Tensor& batch_norm_running_mean,
    const torch::Tensor& batch_norm_running_var,
    const torch::Tensor& group_norm_weight,
    const torch::Tensor& group_norm_bias,
    const int64_t num_groups
) {
    const int N = x.size(0);
    const int K = x.size(1);
    const int M = gemm_weight.size(0);

    auto output = torch::empty({N, 1}, x.options());

    const int threads_per_block = 256;
    const int blocks = N;
    const size_t shared_mem_size = (M + num_groups * 2) * sizeof(float);

    fused_kernel<<<blocks, threads_per_block, shared_mem_size>>>(
        x.data_ptr<float>(),
        gemm_weight.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        batch_norm_weight.data_ptr<float>(),
        batch_norm_bias.data_ptr<float>(),
        batch_norm_running_mean.data_ptr<float>(),
        batch_norm_running_var.data_ptr<float>(),
        group_norm_weight.data_ptr<float>(),
        group_norm_bias.data_ptr<float>(),
        num_groups,
        N,
        K,
        M,
        output.data_ptr<float>()
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Fused GEMM-BatchNorm-GELU-GroupNorm-Mean-ReLU forward (CUDA)");
}
