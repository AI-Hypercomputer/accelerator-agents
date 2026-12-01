#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

// Modular device function to compute softplus
__device__ __forceinline__ float compute_softplus(float x) {
    return logf(1.0f + expf(x));
}

// Modular device function to perform the fused activation: Mish then Tanh
// Mish(x) = x * tanhf(softplus(x)) and final output = tanhf(mish(x))
__device__ __forceinline__ float fused_activation(float x) {
    float sp = compute_softplus(x);
    return tanhf(x * tanhf(sp));
}

// Modular device function to process a float4 vector using fused_activation
__device__ __forceinline__ float4 process_vector4(const float4 in_val) {
    float4 out_val;
    out_val.x = fused_activation(in_val.x);
    out_val.y = fused_activation(in_val.y);
    out_val.z = fused_activation(in_val.z);
    out_val.w = fused_activation(in_val.w);
    return out_val;
}

// Kernel that applies the fused activation in a modular fashion
// It processes most data in vectorized float4 chunks, then handles any remaining elements.
__global__ void modular_fused_mish_tanh_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    int total_elements,
    int total_vec4
) {
    const int global_tid = blockDim.x * blockIdx.x + threadIdx.x;
    const int global_threads = blockDim.x * gridDim.x;
    
    // Process vectorized loads using float4 operations
    for (int i = global_tid; i < total_vec4; i += global_threads) {
        float4 in_val = __ldg(reinterpret_cast<const float4*>(input) + i);
        float4 out_val = process_vector4(in_val);
        reinterpret_cast<float4*>(output)[i] = out_val;
    }
    
    // Process any leftover elements individually
    int vec4_total = total_vec4 * 4;
    for (int i = global_tid + vec4_total; i < total_elements; i += global_threads) {
        float in_val = __ldg(input + i);
        output[i] = fused_activation(in_val);
    }
}

// The module function applies a 3D convolution via PyTorch's conv3d and then the custom activation kernel
torch::Tensor module_fn_forward(
    torch::Tensor x,
    int64_t stride,
    int64_t padding,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias
) {
    TORCH_CHECK(x.is_cuda(), "Input tensor x must be a CUDA tensor");
    TORCH_CHECK(conv_weight.is_cuda(), "Convolution weight must be a CUDA tensor");
    TORCH_CHECK(conv_bias.is_cuda(), "Convolution bias must be a CUDA tensor");
    
    // Perform 3D convolution using PyTorch's optimized conv3d
    auto x_conv = at::conv3d(
        x,
        conv_weight,
        conv_bias,
        {stride, stride, stride},
        {padding, padding, padding}
    );
    
    auto output = torch::empty_like(x_conv);
    int total_elements = x_conv.numel();
    int total_vec4 = total_elements / 4;  // Number of complete float4 groups
    
    int block_size = 256;
    int num_blocks = (total_vec4 + block_size - 1) / block_size;
    
    modular_fused_mish_tanh_kernel<<<num_blocks, block_size>>>(
        output.data_ptr<float>(),
        x_conv.data_ptr<float>(),
        total_elements,
        total_vec4
    );
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &module_fn_forward, "Modular fused Mish-Tanh activation via modular device functions (CUDA)");
}
