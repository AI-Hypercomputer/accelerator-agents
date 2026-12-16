#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 256
#define MAX_BLOCKS 128

template <typename scalar_t>
__global__ void adaptive_sequence_ops_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ output,
    const int batch_size,
    const int in_features,
    const int out_features) {

    __shared__ scalar_t shared_sum[BLOCK_SIZE];
    
    // Adaptive batch processing - use grid stride for large batches
    for (int batch_idx = blockIdx.x; batch_idx < batch_size; batch_idx += gridDim.x) {
        const int tid = threadIdx.x;
        scalar_t thread_sum = 0.0f;

        // Coalesced memory access pattern for output features
        #pragma unroll 4
        for (int o = tid; o < out_features; o += blockDim.x) {
            scalar_t val = bias[o];
            // Vectorized load for better memory throughput
            #pragma unroll 2
            for (int i = 0; i < in_features; i++) {
                val += x[batch_idx * in_features + i] * 
                       weight[o * in_features + i];
            }
            thread_sum += val;
        }

        // Store in shared memory
        shared_sum[tid] = thread_sum;
        __syncthreads();

        // Warp-level reduction first
        #pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                shared_sum[tid] += shared_sum[tid + offset];
            }
            __syncwarp();
        }

        // Block-level reduction for remaining warps
        if (tid < WARP_SIZE) {
            for (int stride = BLOCK_SIZE/2/WARP_SIZE; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    shared_sum[tid] += shared_sum[tid + stride * WARP_SIZE];
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            scalar_t sum_val = shared_sum[0];
            scalar_t max_val = sum_val;
            scalar_t mean_val = max_val;
            scalar_t logsumexp1 = mean_val;
            scalar_t logsumexp2 = logsumexp1;
            output[batch_idx] = logsumexp2;
        }
        __syncthreads();
    }
}

torch::Tensor sequence_ops_cuda_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    
    const auto batch_size = x.size(0);
    const auto in_features = x.size(1);
    const auto out_features = weight.size(0);
    
    auto output = torch::empty({batch_size, 1}, x.options());
    
    const int threads = BLOCK_SIZE;
    // Adaptive grid size based on batch size
    const int blocks = std::min(MAX_BLOCKS, static_cast<int>(batch_size));
    
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "sequence_ops_cuda", ([&] {
        adaptive_sequence_ops_kernel<scalar_t><<<blocks, threads>>>(
            x.data_ptr<scalar_t>(),
            weight.data_ptr<scalar_t>(),
            bias.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            batch_size,
            in_features,
            out_features
        );
    }));
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &sequence_ops_cuda_forward, "Adaptive sequence ops forward (CUDA)");
}
