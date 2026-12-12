import torch

from common.nn import MLP, Linear, huber_loss, log_softmax
from common.optim import Adam, clip_grad_norm


def test_linear_matches_torch():
    torch.manual_seed(0)
    ours = Linear(4, 3)
    ref = torch.nn.Linear(4, 3)
    with torch.no_grad():
        ref.weight.copy_(ours.W.T)  # nn.Linear lưu W dạng (out, in)
        ref.bias.copy_(ours.b)
    x = torch.randn(8, 4)
    ours(x).sum().backward()
    ref(x).sum().backward()
    torch.testing.assert_close(ours(x), ref(x))
    torch.testing.assert_close(ours.W.grad, ref.weight.grad.T)
    torch.testing.assert_close(ours.b.grad, ref.bias.grad)


def test_huber_matches_smooth_l1():
    pred = torch.randn(100) * 3
    target = torch.randn(100)
    ref = torch.nn.functional.smooth_l1_loss(pred, target, beta=1.0)
    torch.testing.assert_close(huber_loss(pred, target, delta=1.0), ref)


def test_adam_matches_torch():
    torch.manual_seed(0)
    ours = MLP([3, 16, 2], seed=0)
    ref = MLP([3, 16, 2], seed=0)
    opt_ours = Adam(ours.parameters(), lr=1e-2)
    opt_ref = torch.optim.Adam(ref.parameters(), lr=1e-2)
    for _ in range(20):
        x, y = torch.randn(32, 3), torch.randn(32, 2)
        for net, opt in [(ours, opt_ours), (ref, opt_ref)]:
            opt.zero_grad()
            ((net(x) - y) ** 2).mean().backward()
            opt.step()
    for p, q in zip(ours.parameters(), ref.parameters()):
        torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)


def test_clip_grad_norm_matches_torch():
    a = torch.randn(10, requires_grad=True)
    b = torch.randn(10, requires_grad=True)
    (a * 100).sum().backward()
    a2, b2 = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    (a2 * 100).sum().backward()
    n_ours = clip_grad_norm([a, b], 1.0)
    n_ref = torch.nn.utils.clip_grad_norm_([a2, b2], 1.0)
    assert abs(n_ours - float(n_ref)) < 1e-4
    torch.testing.assert_close(a.grad, a2.grad)


def test_copy_from():
    a, b = MLP([3, 8, 2], seed=0), MLP([3, 8, 2], seed=1)
    b.copy_from(a)
    x = torch.randn(5, 3)
    torch.testing.assert_close(a(x), b(x))


def test_log_softmax_matches_torch():
    x = (torch.randn(16, 5) * 50).requires_grad_()
    x2 = x.detach().clone().requires_grad_()
    ours, ref = log_softmax(x), torch.log_softmax(x2, dim=-1)
    torch.testing.assert_close(ours, ref)
    (ours * torch.arange(5)).sum().backward()
    (ref * torch.arange(5)).sum().backward()
    torch.testing.assert_close(x.grad, x2.grad)
