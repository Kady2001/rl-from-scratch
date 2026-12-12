# 01b. DQN / Double DQN (CartPole)

```bash
python lessons/01_dqn_cartpole/dqn.py --algo dqn ddqn --seeds 0 1 2
python lessons/01_dqn_cartpole/plot.py
```

Cùng thuật toán với [01_dqn](../01_dqn/), chạy trên `rl_envs/cartpole.py`
(khớp từng bước với Gymnasium `CartPole-v1`, xem `tests/test_cartpole.py`).

Mạng 4 → 128 → 128 → 2, γ = 0.99, Adam lr = 5e-4, batch 128, buffer 50k,
target update mỗi 500 bước, ε 1.0 → 0.05 trong 20k bước, 100k bước.

![learning curve](learning_curve.png)

| | Seed | Lần đầu đạt 500 (cả 10 episode) | Eval cuối | Q(s₀) dự đoán | Return thật (chiết khấu) |
|---|---|---|---|---|---|
| DQN | 0 | 65k bước | 183.8 | 97.20 | 81.49 |
| DQN | 1 | không đạt | 89.0 | **102.55** | 59.11 |
| DQN | 2 | 65k bước | 484.0 | 91.90 | 99.08 |
| Double DQN | 0 | 60k bước | 460.9 | 93.11 | 96.06 |
| Double DQN | 1 | 45k bước | 500.0 | 99.62 | 99.34 |
| Double DQN | 2 | 80k bước | 500.0 | 91.72 | 99.34 |

Giá trị chiết khấu tối đa có thể đạt được trên CartPole là `Σ 0.99ᵗ (t < 500) = 99.34`.
DQN seed 1 dự đoán 102.55, vượt cả mức tối đa này, trong khi return thật chỉ 59.11: overestimation rõ ràng.
Với Double DQN, Q dự đoán vượt return thật nhiều nhất chỉ +0.28 (seed 1), và cả 3 seed giữ được ~500 ở cuối.
