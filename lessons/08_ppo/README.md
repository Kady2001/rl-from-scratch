# 08. PPO-Clip (CartPole)

```bash
python lessons/08_ppo/ppo_clip_cartpole.py
```

Actor 4-32-2 (Tanh), 35 vòng × 12 ván, 8 epoch, ε 0.2, lr 0.01, γ 0.99. Đánh giá 10 ván:

| Seed | Trước khi học | PPO |
|---|---|---|
| 42 | 22.4 / 500 | 429.2 / 500 |
| 0 | 21.3 / 500 | 500.0 / 500 |
| 1 | 19.4 / 500 | 333.1 / 500 |
| 2 | 27.8 / 500 | 495.3 / 500 |
| 3 | 19.6 / 500 | 471.4 / 500 |
| 4 | 19.6 / 500 | 500.0 / 500 |
