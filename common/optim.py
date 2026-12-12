import torch


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]  # moment bậc 1 (trung bình gradient)
        self.v = [torch.zeros_like(p) for p in self.params]  # moment bậc 2 (trung bình gradient²)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1 - self.beta1**self.t  # hệ số hiệu chỉnh độ lệch (bias correction) của m
        bc2 = 1 - self.beta2**self.t  # hệ số hiệu chỉnh độ lệch của v
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.beta1).add_((1 - self.beta1) * g)
            v.mul_(self.beta2).add_((1 - self.beta2) * g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    total_norm = torch.sqrt(sum((g**2).sum() for g in grads))
    scale = max_norm / (total_norm + 1e-6)
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return float(total_norm)
