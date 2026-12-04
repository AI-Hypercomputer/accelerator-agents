#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define TILE_SIZE 16

__global__ void conv2d_relu_hardswish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int N,
    int C_in,
    int H,
    int W,
    int C_out,
    int K,
    int H_out,
    int W_out
) {
    // 2D block for better spatial locality
    const int tile_row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int tile_col = blockIdx.x * TILE_SIZE + threadIdx.x;
    const int batch_id = blockIdx.z / C_out;
    const int out_channel = blockIdx.z % C_out;
    
    if (tile_row >= H_out || tile_col >= W_out || batch_id >= N) {
        return;
    }

    float val = 0.0f;
    const int xNBase = batch_id * C_in * H * W;
    const int wOCBase = out_channel * C_in * K * K;

    // Compute convolution for this output pixel
    for (int ic = 0; ic < C_in; ic++) {
        const int xICBase = xNBase + ic * H * W;
        const int wICBase = wOCBase + ic * K * K;
        
        #pragma unroll
        for (int kh = 0; kh < K; kh++) {
            #pragma unroll
            for (int kw = 0; kw < K; kw++) {
                float x_val = x[xICBase + (tile_row + kh) * W + (tile_col + kw)];
                float w_val = w[wICBase + kh * K + kw];
                val += x_val * w_val;
            }
        }
    }
    
    // Add bias
    val += b[out_channel];

    // ReLU
    val = fmaxf(val, 0.0f);

    // HardSwish
    float hs = (val + 3.0f) / 6.0f;
    hs = fminf(fmaxf(hs, 0.0f), 1.0f);
    val *= hs;

    // Store result
    const int out_idx = batch_id * (C_out * H_out * W_out) +
                        out_channel * (H_out * W_out) +
                        tile_row * W_out +
                        tile_col;
    out[out_idx] = val;
}

torch::Tensor forward(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b
) {
    TORCH_CHECK(x.ndimension() == 4, "x must be 4D");
    TORCH_CHECK(w.ndimension() == 4, "w must be 4D");
    TORCH_CHECK(b.ndimension() == 1, "bias must be 1D");
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();

    const int N = x.size(0);
    const int C_in = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);
    const int C_out = w.size(0);
    const int K = w.size(2);
    const int H_out = H - K + 1;
    const int W_out = W - K + 1;

    TORCH_CHECK(H_out > 0 && W_out > 0, "Kernel size too large for input dimensions");

    auto opts = x.options();
    torch::Tensor out = torch::empty({N, C_out, H_out, W_out}, opts);

    // 2D grid and block configuration
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks(
        (W_out + TILE_SIZE - 1) / TILE_SIZE,
        (H_out + TILE_SIZE - 1) / TILE_SIZE,
        N * C_out
    );

    conv2d_relu_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        C_in,
        H,
        W,
        C_out,
        K,
        H_out,
        W_out
    );

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Balanced Conv2D + ReLU + HardSwish forward (CUDA)");
}
