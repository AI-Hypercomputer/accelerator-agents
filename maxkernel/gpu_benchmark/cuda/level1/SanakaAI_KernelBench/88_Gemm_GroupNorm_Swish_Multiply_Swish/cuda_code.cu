#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>
#include <c10/cuda/CUDAStream.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

// Warp reduction: sums values within a warp
template <typename scalar_t>
__inline__ __device__ scalar_t warpReduceSum(scalar_t val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// Block reduction: sums values from all threads in a block
template <typename scalar_t>
__inline__ __device__ scalar_t blockReduceSum(scalar_t val) {
    __shared__ scalar_t shared[32]; // One per warp
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = warpReduceSum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    // Only first warp participates in final reduction
    val = (threadIdx.x < blockDim.x / warpSize) ? shared[lane] : static_cast<scalar_t>(0);
    if (wid == 0) {
        val = warpReduceSum(val);
    }
    return val;
}

// Fused kernel: performs group normalization, two swish activations and a multiplication
// The kernel is designed to work on a chunk of the batch where the host code shifts the pointer
// so that base_n can be set to 0.

template <typename scalar_t>
__global__ void fused_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ group_norm_weight,
    const scalar_t* __restrict__ group_norm_bias,
    const scalar_t* __restrict__ multiply_weight,
    const int C,
    const int channels_per_group,
    const int base_n  // batch offset, pointer shifted by host so typically 0
) {
    // Each block in x-direction corresponds to one sample in the chunk,
    // y-direction corresponds to one group
    int n = base_n + blockIdx.x; // sample index
    int g = blockIdx.y;           // group index
    int tid = threadIdx.x;

    __shared__ scalar_t mean_shared;
    __shared__ scalar_t var_shared;

    scalar_t sum = 0;
    scalar_t sumsq = 0;

    // Reduction: compute mean and variance for this group
    for (int c = tid; c < channels_per_group; c += blockDim.x) {
        int channel_idx = g * channels_per_group + c;
        int idx = n * C + channel_idx;
        // Use __ldg to leverage read-only cache
        scalar_t val = __ldg(&x[idx]);
        sum += val;
        sumsq += val * val;
    }

    sum = blockReduceSum(sum);
    sumsq = blockReduceSum(sumsq);

    if (threadIdx.x == 0) {
        mean_shared = sum / static_cast<scalar_t>(channels_per_group);
        var_shared = sumsq / static_cast<scalar_t>(channels_per_group) - mean_shared * mean_shared + static_cast<scalar_t>(1e-5);
    }
    __syncthreads();

    scalar_t mean = mean_shared;
    scalar_t inv_std = rsqrtf(var_shared);

    // For all channels in this group, normalize and apply swish activations
    for (int c = tid; c < channels_per_group; c += blockDim.x) {
        int channel_idx = g * channels_per_group + c;
        int idx = n * C + channel_idx;

        scalar_t v = x[idx];
        scalar_t gamma = group_norm_weight[channel_idx];
        scalar_t beta = group_norm_bias[channel_idx];
        scalar_t w = multiply_weight[channel_idx];

        // Group normalization: scale and shift
        scalar_t y = (v - mean) * inv_std;
        y = y * gamma + beta;

        // First Swish activation
        scalar_t sigmoid_y = 1.0f / (1.0f + expf(-y));
        y = y * sigmoid_y;

        // Multiply by additional weight
        y = y * w;

        // Second Swish activation
        sigmoid_y = 1.0f / (1.0f + expf(-y));
        y = y * sigmoid_y;

        output[idx] = y;
    }
}

// Host function: fused CUDA operator
// It first performs the gemm (using torch::addmm) and then launches the fused kernel
// across multiple CUDA streams to process the batch concurrently

torch::Tensor module_fn_cuda_forward(
    torch::Tensor x,
    torch::Tensor gemm_weight,
    torch::Tensor gemm_bias,
    torch::Tensor group_norm_weight,
    torch::Tensor group_norm_bias,
    torch::Tensor multiply_weight,
    int64_t num_groups
) {
    // Validate inputs
    CHECK_INPUT(x);
    CHECK_INPUT(gemm_weight);
    CHECK_INPUT(gemm_bias);
    CHECK_INPUT(group_norm_weight);
    CHECK_INPUT(group_norm_bias);
    CHECK_INPUT(multiply_weight);

    // Linear transformation using gemm
    auto x_linear = torch::addmm(gemm_bias, x, gemm_weight.t());
    auto output = torch::empty_like(x_linear);

    auto N = x_linear.size(0);
    auto C = x_linear.size(1);
    int channels_per_group = C / num_groups;

    // Use multiple CUDA streams to hide kernel launch latency
    const int NUM_STREAMS = 4;
    std::vector<at::cuda::CUDAStream> streams;
    for (int i = 0; i < NUM_STREAMS; i++) {
        streams.push_back(at::cuda::getStreamFromPool());
    }

    // Divide the batch into chunks to be processed concurrently
    int chunk_size = (N + NUM_STREAMS - 1) / NUM_STREAMS;
    for (int i = 0; i < NUM_STREAMS; i++) {
        int start_n = i * chunk_size;
        int end_n = std::min((i + 1) * chunk_size, (int)N);
        if (start_n >= end_n) continue;

        // Launch configuration: each block processes one sample in the chunk and one group
        dim3 blocks(end_n - start_n, num_groups);
        int threads = std::min(channels_per_group, 1024);
        auto stream = streams[i];

        AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "module_fn_cuda_forward", ([&] {
            // Shift pointer by start_n * C; we set base_n to 0 since pointer shifting handles the offset
            fused_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                x_linear.data_ptr<scalar_t>() + start_n * C,
                output.data_ptr<scalar_t>() + start_n * C,
                group_norm_weight.data_ptr<scalar_t>(),
                group_norm_bias.data_ptr<scalar_t>(),
                multiply_weight.data_ptr<scalar_t>(),
                C,
                channels_per_group,
                0
            );
        }));
    }

    // Ensure all streams have completed execution before returning
    for (auto &stream : streams) {
        stream.synchronize();
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &module_fn_cuda_forward, "Fused MultiStream Kernel Forward");
}
