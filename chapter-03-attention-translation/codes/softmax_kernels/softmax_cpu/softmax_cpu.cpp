#include <torch/extension.h>
#include <vector>

// 前向传播的 Softmax 计算
torch::Tensor softmax_cpu_forward(torch::Tensor input) {
    auto last_dim = input.dim() - 1;
    auto max_vals = std::get<0>(input.max(last_dim, /*keepdim=*/true));
    auto exp_input = torch::exp(input - max_vals);
    auto sum_exp = exp_input.sum(last_dim, /*keepdim=*/true);
    return exp_input / sum_exp;
}

// 反向传播的梯度计算
torch::Tensor softmax_cpu_backward(torch::Tensor grad_output, torch::Tensor output) {
    auto grad_input = output * (grad_output - (output * grad_output).sum(-1, true));
    return grad_input;
}

// 封装接口
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_forward", &softmax_cpu_forward, "CPU Softmax Forward");
    m.def("softmax_backward", &softmax_cpu_backward, "CPU Softmax Backward");
}
