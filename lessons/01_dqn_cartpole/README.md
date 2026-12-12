# 01b. DQN / Double DQN (CartPole)

```bash
python lessons/01_dqn_cartpole/dqn.py --algo dqn ddqn --seeds 0 1 2
python lessons/01_dqn_cartpole/plot.py
```

![learning curve](learning_curve.png)

100k bước, đánh giá greedy trên 10 episode:

| | Seed | Lần đầu đạt 500 (cả 10 episode) | Eval cuối | Q(s₀) dự đoán | Return thật (chiết khấu, tối đa 99.34) |
|---|---|---|---|---|---|
| DQN | 0 | 65k bước | 183.8 | 97.20 | 81.49 |
| DQN | 1 | không đạt | 89.0 | 102.55 | 59.11 |
| DQN | 2 | 65k bước | 484.0 | 91.90 | 99.08 |
| Double DQN | 0 | 60k bước | 460.9 | 93.11 | 96.06 |
| Double DQN | 1 | 45k bước | 500.0 | 99.62 | 99.34 |
| Double DQN | 2 | 80k bước | 500.0 | 91.72 | 99.34 |
