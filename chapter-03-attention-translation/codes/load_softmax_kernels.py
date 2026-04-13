import sys
import os
import torch
from torch.utils.cpp_extension import load

current_dir = os.path.dirname(os.path.abspath(__file__))
cpu_src_dir = os.path.join(current_dir, 'softmax_kernels', 'softmax_cpu')
cuda_src_dir = os.path.join(current_dir, 'softmax_kernels', 'softmax_cuda')

# 方式一：提前编译加载 (.pyd)
def load_ahead_of_time():
    sys.path.insert(0, cpu_src_dir)
    sys.path.insert(0, cuda_src_dir)
    import softmax_cpu  # type: ignore
    import softmax_cuda # type: ignore
    return softmax_cpu, softmax_cuda

# 方式二：即时编译加载 (JIT - Just-In-Time)
def load_just_in_time():
    cpu_module = load(
        name="softmax_cpu",
        sources=[os.path.join(cpu_src_dir, "softmax_cpu.cpp")],
        verbose=False
    )
    cuda_module = load(
        name="softmax_cuda",
        sources=[os.path.join(cuda_src_dir, "softmax_cuda.cu")],
        verbose=False
    )
    return cpu_module, cuda_module

# 这里展示基于 JIT 加载的 Python 封装！
cpu_mod, cuda_mod = load_just_in_time()

class Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # 兼容性处理，防止 CUDA 内存不连续
        x_contig = x.contiguous()
        if x_contig.is_cuda:
            ctx.cuda = True
            # 因为我们在 C++ 中直接导出了 raw forward
            out = cuda_mod.softmax_forward(x_contig)
        else:
            ctx.cuda = False
            out = cpu_mod.softmax_forward(x_contig)
        
        ctx.save_for_backward(out)
        return out
    
    @staticmethod
    def backward(ctx, grad_out):
        out = ctx.saved_tensors[0]
        grad_out_contig = grad_out.contiguous()
        
        if ctx.cuda:
            # 因为我们在 C++ 中直接导出了 raw backward
            return cuda_mod.softmax_backward(grad_out_contig, out)
        else:
            return cpu_mod.softmax_backward(grad_out_contig, out)


# 方式1：直接调用 apply
x = torch.randn(3, 5, requires_grad=True)
y = Softmax.apply(x)

# 方式2：包装成普通函数
def my_softmax(x_input):
    return Softmax.apply(x_input)

y2 = my_softmax(x)

# 方式3：直接赋值给变量
softmax = Softmax.apply
y3 = softmax(x)

if __name__ == "__main__":
    print("输出:\n", y)
    loss = y.sum()
    loss.backward()
    print("梯度:\n", x.grad)
