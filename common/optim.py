"""
Optimizer tự viết (thay cho torch.optim).
"""

import torch


class Adam:
    """
    Adam (Kingma & Ba, 2015). Với mỗi tham số θ có đạo hàm g:
        m ← β1·m + (1 − β1)·g          trung bình động của gradient   (quán tính / momentum)
        v ← β2·v + (1 − β2)·g²         trung bình động của gradient²  (độ lớn gradient)
        m̂ = m / (1 − β1^t)             hiệu chỉnh độ lệch: m, v khởi tạo = 0 nên
        v̂ = v / (1 − β2^t)             những bước đầu bị kéo về 0, chia để bù lại
        θ ← θ − lr · m̂ / (√v̂ + ε)

    Ý nghĩa: mỗi tham số có một "learning rate riêng" lr/√v̂. Tham số có gradient
    lớn thì bước nhỏ lại, tham số có gradient nhỏ thì bước lớn hơn.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        # autograd CỘNG DỒN gradient vào p.grad -> phải xoá trước mỗi lần backward
        for p in self.params:
            p.grad = None

    @torch.no_grad()  # bản thân bước cập nhật không cần tính đạo hàm
    def step(self):
        self.t += 1
        bc1 = 1 - self.beta1**self.t
        bc2 = 1 - self.beta2**self.t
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
    """
    Nếu chuẩn L2 của TOÀN BỘ gradient > max_norm thì co gradient lại cho chuẩn = max_norm
    (giữ nguyên hướng, chỉ giảm độ dài). Chặn các bước cập nhật quá lớn bất thường.
    Trả về chuẩn gốc để ghi log.
    """
    grads = [p.grad for p in params if p.grad is not None]
    total_norm = torch.sqrt(sum((g**2).sum() for g in grads))
    scale = max_norm / (total_norm + 1e-6)
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return float(total_norm)
