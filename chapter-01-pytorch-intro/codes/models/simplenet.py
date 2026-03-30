"""
SimpleNet模型定义。
一个简单的全连接神经网络，用于MNIST分类。
"""

import torch
import torch.nn as nn


class SimpleNet(nn.Module):
    """全连接神经网络示例"""

    def __init__(self):
        super(SimpleNet, self).__init__()
        # 定义网络层
        self.fc1 = nn.Linear(28*28, 128)  # 输入层 (784) -> 第一隐藏层 (128)
        self.fc2 = nn.Linear(128, 64)     # 第一隐藏层 (128) -> 第二隐藏层 (64)
        self.fc3 = nn.Linear(64, 10)      # 第二隐藏层 (64) -> 输出层 (10)
        self.relu = nn.ReLU()             # 激活函数

    def forward(self, x):
        # 定义数据前向传播的路径
        x = x.view(-1, 28*28)   # 将输入图片展平为向量
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)         # 输出层通常不加ReLU，因为后续的CrossEntropyLoss内部会做Softmax
        return x

    def forward_debug(self, x):
        """带有调试信息的forward方法"""
        print(f"输入形状: {x.shape}")  # 应为 [batch_size, 1, 28, 28]
        x = x.view(-1, 28*28)
        print(f"展平后形状: {x.shape}")  # 应为 [batch_size, 784]
        x = self.relu(self.fc1(x))
        print(f"fc1后形状: {x.shape}")  # 应为 [batch_size, 128]
        x = self.relu(self.fc2(x))
        print(f"fc2后形状: {x.shape}")  # 应为 [batch_size, 64]
        x = self.fc3(x)
        print(f"fc3后形状: {x.shape}")  # 应为 [batch_size, 10]
        return x


def test_simplenet():
    """测试SimpleNet模型"""
    print("测试SimpleNet模型...")
    model = SimpleNet()

    # 测试前向传播
    test_input = torch.randn(4, 1, 28, 28)  # batch_size=4
    output = model(test_input)
    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")

    # 测试参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 测试调试模式
    print("\n调试模式:")
    model.forward_debug(test_input)

    return model


if __name__ == "__main__":
    test_simplenet()