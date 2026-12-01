#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

// Templated kernel that uses a compile-time block size for reduction and elementwise operations
// Each block processes one output feature (i.e., one column of the x_linear matrix with shape [batch_size, out_features]).
// The kernel computes the mean and variance across the batch for that feature, updates the running statistics, and then applies batch normalization, bias addition, division, and swish activation.

template <typename scalar_t, int BLOCK_SIZE>
__global__ void block_experiment_kernel(
    const scalar_t* __restrict__ x_linear,   // [batch_size, out_features]
    scalar_t* __restrict__ output,             // [batch_size, out_features]
    const scalar_t* __restrict__ bn_weight,      // [out_features]
    const scalar_t* __restrict__ bn_bias,        // [out_features]
    scalar_t* __restrict__ bn_running_mean,      // [out_features]
    scalar_t* __restrict__ bn_running_var,       // [out_features]
    const scalar_t* __restrict__ add_bias,       // single element tensor
    const float bn_eps,
    const float bn_momentum,
    const float divide_value,
    const int batch_size,
    const int out_features) {

    // Each block is responsible for a single feature (column) f.
    int f = blockIdx.x;
    if (f >= out_features) return;
    const int tid = threadIdx.x;

    // Allocate shared memory for reduction: two arrays of BLOCK_SIZE floats: one for sum and one for sumsq
    extern __shared__ float shared_data[]; // size = 2 * BLOCK_SIZE * sizeof(float)
    float* s_sum = shared_data;            // indices [0, BLOCK_SIZE-1]
    float* s_sumsq = shared_data + BLOCK_SIZE; // indices [BLOCK_SIZE, 2*BLOCK_SIZE-1]

    // Each thread computes a partial sum and partial sum of squares over the batch dimension
    float local_sum = 0.0f;
    float local_sumsq = 0.0f;
    for (int i = tid; i < batch_size; i += BLOCK_SIZE) {
        int idx = i * out_features + f;
        float val = static_cast<float>(x_linear[idx]);
        local_sum += val;
        local_sumsq += val * val;
    }
    s_sum[tid] = local_sum;
    s_sumsq[tid] = local_sumsq;
    __syncthreads();

    // Reduction in shared memory to sum up partial sums and sumsq
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sumsq[tid] += s_sumsq[tid + stride];
        }
        __syncthreads();
    }

    // After reduction, thread 0 has the total sum and sumsq
    if (tid == 0) {
        float mean = s_sum[0] / batch_size;
        float var = s_sumsq[0] / batch_size - mean * mean;
        // Update running statistics
        bn_running_mean[f] = bn_running_mean[f] * (1.0f - bn_momentum) + mean * bn_momentum;
        bn_running_var[f]  = bn_running_var[f]  * (1.0f - bn_momentum) + var * bn_momentum;
        // Store computed mean and variance into shared memory for use by all threads
        s_sum[0] = mean;
        s_sumsq[0] = var;
    }
    __syncthreads();

    float mean = s_sum[0];
    float var  = s_sumsq[0];
    float inv_std = rsqrtf(var + bn_eps);
    float gamma = static_cast<float>(bn_weight[f]);
    float beta  = static_cast<float>(bn_bias[f]);
    float extra_bias = static_cast<float>(add_bias[0]);

    // Second pass: Apply BN, add extra bias, divide and apply Swish activation for each element in the feature column
    for (int i = tid; i < batch_size; i += BLOCK_SIZE) {
        int idx = i * out_features + f;
        float val = static_cast<float>(x_linear[idx]);
        float x_hat = (val - mean) * inv_std;
        float x_bn = x_hat * gamma + beta;
        float x_add = x_bn + extra_bias;
        float x_div = x_add / divide_value;
        // Swish: x * sigmoid(x) -> here computed as x_div * (1 / (1 + exp(-x_div)))
        float x_swish = x_div / (1.0f + expf(-x_div));
        output[idx] = static_cast<scalar_t>(x_swish);
    }
}

// Host function that selects a block size based on the batch_size and launches the templated kernel accordingly

torch::Tensor module_fn_cuda(
    torch::Tensor x,
    float bn_eps,
    float bn_momentum,
    float divide_value,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    torch::Tensor add_bias) {

    const auto batch_size = x.size(0);
    const auto in_features = x.size(1);
    const auto out_features = weight.size(0);

    // Ensure that the inputs are contiguous
    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Perform the linear transformation: x_linear = x @ weight.T + bias
    auto x_linear = torch::addmm(bias, x, weight.t());
    auto output = torch::empty_like(x_linear);

    // Each block handles one output feature
    const int blocks = out_features;

    // Experiment with block sizes based on the batch_size (tuning parameter)
    int block_size = 32;
    if (batch_size >= 512) {
        block_size = 512;
    } else if (batch_size >= 256) {
        block_size = 256;
    } else if (batch_size >= 128) {
        block_size = 128;
    } else if (batch_size >= 64) {
        block_size = 64;
    } else {
        block_size = 32;
    }

    // Launch the kernel with the selected block size by switching through supported sizes
    switch (block_size) {
        case 32:
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 32><<<blocks, 32, 2 * 32 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
        case 64:
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 64><<<blocks, 64, 2 * 64 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
        case 128:
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 128><<<blocks, 128, 2 * 128 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
        case 256:
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 256><<<blocks, 256, 2 * 256 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
        case 512:
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 512><<<blocks, 512, 2 * 512 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
        default:
            // Default to 128 if none matched
            AT_DISPATCH_FLOATING_TYPES(x_linear.scalar_type(), "block_experiment_kernel", ([&] {
                block_experiment_kernel<scalar_t, 128><<<blocks, 128, 2 * 128 * sizeof(float)>>>(
                    x_linear.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    bn_weight.data_ptr<scalar_t>(),
                    bn_bias.data_ptr<scalar_t>(),
                    bn_running_mean.data_ptr<scalar_t>(),
                    bn_running_var.data_ptr<scalar_t>(),
                    add_bias.data_ptr<scalar_t>(),
                    bn_eps,
                    bn_momentum,
                    divide_value,
                    batch_size,
                    out_features);
            }));
            break;
    }

    return output;
}

// PyBind11 module definition
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &module_fn_cuda, "Fused BN, bias add, division and Swish with block size tuning (CUDA)");
}
