import torch
from torch.utils.cpp_extension import load
import os

# 获取 C++ 文件的绝对路径
curr_dir = os.path.dirname(os.path.abspath(__file__))
cpp_src = os.path.join(curr_dir, "softmax_cpp", "softmax_cpp.cpp")

# 使用 JIT (Just-In-Time) 编译加载
print("Compiling and loading C++ extension...")
softmax_cpp = load(
    name="softmax_cpp_jit",
    sources=[cpp_src],
    verbose=True
)
print("Compilation successful!\n")

# 测试数据
x = torch.randn(2, 4, requires_grad=True)
print(f"Input x:\n{x}\n")

# 调用 C++ 编写的 Softmax
y_custom = softmax_cpp.softmax(x)
print(f"Custom Softmax Output:\n{y_custom}\n")

# 与 PyTorch 原生 Softmax 对比
y_pt = torch.softmax(x, dim=-1)
print(f"PyTorch Softmax Output:\n{y_pt}\n")

# 检查结果一致性
diff = (y_custom - y_pt).abs().max().item()
print(f"Max difference: {diff}")

# 测试反向传播
y_custom.sum().backward()
print(f"Gradient x.grad:\n{x.grad}")
