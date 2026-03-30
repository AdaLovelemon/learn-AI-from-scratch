"""
AdaNAG: Adaptive Nesterov Momentum Optimizer
结合了自适应学习率（Adam风格）和Nesterov动量的优化器。
"""

import torch
import math


class AdaNAG(torch.optim.Optimizer):
    """AdaNAG: Adaptive Nesterov Momentum Optimizer"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        """
        初始化AdaNAG优化器。

        参数:
            params: 需要优化的参数（iterable）或参数组
            lr: 学习率（默认：1e-3）
            betas: 用于计算梯度及其平方的移动平均的系数（默认：(0.9, 0.999)）
            eps: 添加到分母以提高数值稳定性的项（默认：1e-8）
            weight_decay: 权重衰减（L2惩罚）（默认：0）
        """
        if not 0.0 <= lr:
            raise ValueError(f"无效的学习率: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"无效的epsilon值: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"无效的beta参数: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"无效的beta参数: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"无效的权重衰减值: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        执行单步优化。

        参数:
            closure: 一个重新计算损失的闭包，可选
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdaNAG不支持稀疏梯度')

                # 应用权重衰减
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                state = self.state[p]

                # 初始化状态
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                # 更新一阶矩和二阶矩
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 偏差校正
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1

                # Nesterov动量更新
                denom = exp_avg_sq.sqrt().add_(group['eps'])
                p.addcdiv_(exp_avg.mul(beta1).add(grad, alpha=1 - beta1),
                          denom,
                          value=-step_size)

        return loss

    def get_lr(self):
        """获取当前学习率"""
        return [group['lr'] for group in self.param_groups]


def test_adana_g():
    """测试AdaNAG优化器"""
    print("测试AdaNAG优化器...")

    # 创建简单的线性模型
    model = torch.nn.Linear(10, 1)
    optimizer = AdaNAG(model.parameters(), lr=0.01)

    # 创建虚拟数据
    x = torch.randn(32, 10)
    y = torch.randn(32, 1)
    criterion = torch.nn.MSELoss()

    # 训练几步
    losses = []
    for i in range(5):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f"Step {i+1}: loss = {loss.item():.4f}")

    # 检查优化器状态
    for param in model.parameters():
        state = optimizer.state[param]
        print(f"Parameter shape: {param.shape}")
        print(f"Step count: {state['step']}")
        print(f"Exp avg shape: {state['exp_avg'].shape}")
        print(f"Exp avg sq shape: {state['exp_avg_sq'].shape}")
        break  # 只打印第一个参数

    print("AdaNAG测试完成!")
    return model, optimizer


if __name__ == "__main__":
    test_adana_g()