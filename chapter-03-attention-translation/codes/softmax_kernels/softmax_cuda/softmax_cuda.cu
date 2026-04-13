#ifdef _WIN32
namespace std {}
#pragma warning(disable: 2872)
#endif

#include <cuda_runtime.h>
#include <cmath>
#include <torch/extension.h>

template <typename scalar_t>
__global__ void softmax_forward_kernel(
    const scalar_t* input,
    scalar_t* output,
    int rows, int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const scalar_t* row_in = input + row * cols;
    scalar_t* row_out = output + row * cols;
    scalar_t max_val = row_in[0];
    for (int i = 1; i < cols; i++) max_val = fmaxf(max_val, row_in[i]);
    scalar_t sum = 0;
    for (int i = 0; i < cols; i++) {
        row_out[i] = expf(row_in[i] - max_val);
        sum += row_out[i];
    }
    for (int i = 0; i < cols; i++) row_out[i] /= sum;
}

template <typename scalar_t>
__global__ void softmax_backward_kernel(
    const scalar_t* grad_out,
    const scalar_t* output,
    scalar_t* grad_in,
    int rows, int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const scalar_t* row_grad_out = grad_out + row * cols;
    const scalar_t* row_out = output + row * cols;
    scalar_t* row_grad_in = grad_in + row * cols;
    scalar_t dot = 0;
    for (int i = 0; i < cols; i++) dot += row_out[i] * row_grad_out[i];
    for (int i = 0; i < cols; i++) row_grad_in[i] = row_out[i] * (row_grad_out[i] - dot);
}

torch::Tensor softmax_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);
    int rows = input_contig.numel() / input_contig.size(-1);
    int cols = input_contig.size(-1);
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(input_contig.scalar_type(), "softmax_forward", ([&] {
        softmax_forward_kernel<scalar_t><<<blocks, threads>>>(
            input_contig.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), rows, cols);
    }));
    return output;
}

torch::Tensor softmax_backward(torch::Tensor grad_out, torch::Tensor output) {
    TORCH_CHECK(grad_out.is_cuda() && output.is_cuda(), "Tensors must be on CUDA");
    auto grad_out_contig = grad_out.contiguous();
    auto output_contig = output.contiguous();
    auto grad_in = torch::empty_like(output_contig);
    int rows = output_contig.numel() / output_contig.size(-1);
    int cols = output_contig.size(-1);
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(output_contig.scalar_type(), "softmax_backward", ([&] {
        softmax_backward_kernel<scalar_t><<<blocks, threads>>>(
            grad_out_contig.data_ptr<scalar_t>(), output_contig.data_ptr<scalar_t>(), grad_in.data_ptr<scalar_t>(), rows, cols);
    }));
    return grad_in;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_forward", &softmax_forward, "Universal CUDA Softmax Single File Forward");
    m.def("softmax_backward", &softmax_backward, "Universal CUDA Softmax Single File Backward");
}
