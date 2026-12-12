import math

import torch


class Linear:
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
    return x.clamp(min=0.0)


class MLP:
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
        with torch.no_grad():
            for p, q in zip(self.parameters(), other.parameters()):
                p.copy_(q)


def log_softmax(x):
    m = x.max(dim=-1, keepdim=True).values.detach()
    return x - m - (x - m).exp().sum(dim=-1, keepdim=True).log()


def huber_loss(pred, target, delta=1.0):
    err = pred - target
    abs_err = err.abs()
    quadratic = 0.5 * err**2
    linear = delta * (abs_err - 0.5 * delta)
    return torch.where(abs_err <= delta, quadratic, linear).mean()
