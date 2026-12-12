"""
Neural network tự viết, chỉ dùng tensor + autograd của PyTorch.

Không dùng torch.nn (nn.Linear, nn.Module, F.relu, F.smooth_l1_loss, ...):
mọi lớp ở đây đều là phép toán ma trận viết tay. Torch chỉ làm 2 việc:
    1. nhân ma trận nhanh,
    2. tự tính đạo hàm khi gọi loss.backward().
"""

import math

import torch


class Linear:
    """
    Lớp tuyến tính: y = x @ W + b
        x: (batch, in_features)   W: (in_features, out_features)   b: (out_features,)

    Khởi tạo W, b ~ U(-1/√fan_in, 1/√fan_in), giống mặc định của PyTorch.
    Lý do chia cho √fan_in: giữ phương sai của đầu ra cỡ bằng đầu vào, để tín hiệu
    không phình to hay tắt dần khi đi qua nhiều lớp.
    """

    def __init__(self, in_features, out_features, generator=None, device="cpu"):
        bound = 1.0 / math.sqrt(in_features)
        self.W = (torch.rand(in_features, out_features, generator=generator) * 2 - 1) * bound
        self.b = (torch.rand(out_features, generator=generator) * 2 - 1) * bound
        self.W = self.W.to(device).requires_grad_(True)
        self.b = self.b.to(device).requires_grad_(True)

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


def relu(x):
    """ReLU(x) = max(0, x)."""
    return x.clamp(min=0.0)


class MLP:
    """
    Mạng nhiều lớp: Linear -> ReLU -> Linear -> ReLU -> ... -> Linear
    Lớp cuối KHÔNG có ReLU, vì đầu ra (ví dụ giá trị Q) có thể âm.
        sizes = [6, 128, 128, 5]  nghĩa là vào 6, hai lớp ẩn 128, ra 5.
    """

    def __init__(self, sizes, seed=None, device="cpu"):
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.layers = [
            Linear(sizes[i], sizes[i + 1], generator=gen, device=device) for i in range(len(sizes) - 1)
        ]

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = relu(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def copy_from(self, other):
        """Chép trọng số của mạng khác vào mạng này (dùng để cập nhật target network)."""
        with torch.no_grad():
            for p, q in zip(self.parameters(), other.parameters()):
                p.copy_(q)


def huber_loss(pred, target, delta=1.0):
    """
    Huber loss (smooth L1), lấy trung bình trên batch:
        |e| <= δ :  0.5 · e²            (giống MSE khi sai số nhỏ)
        |e| >  δ :  δ · (|e| − 0.5·δ)   (tuyến tính khi sai số lớn)
    Đạo hàm theo e bị chặn trong [−δ, δ] -> một TD error rất lớn (thường gặp lúc đầu
    huấn luyện DQN) không tạo ra bước cập nhật khổng lồ làm mạng mất ổn định.
    """
    err = pred - target
    abs_err = err.abs()
    quadratic = 0.5 * err**2
    linear = delta * (abs_err - 0.5 * delta)
    return torch.where(abs_err <= delta, quadratic, linear).mean()
