# 01. DQN / Double DQN (PointNav)

```bash
python lessons/01_dqn/dqn.py --algo dqn ddqn --seeds 0 1 2
python lessons/01_dqn/plot.py
```

![learning curve](learning_curve.png)

3 seed, 100k bước, đánh giá greedy trên 20 đích cố định:

| | Tới đích | Return | Số bước | Q(s₀) dự đoán | Return thật (chiết khấu) |
|---|---|---|---|---|---|
| Bộ điều khiển viết tay | 100% | 19.24 | 22.5 | | 16.24 |
| DQN | 100% | 19.50 | 20.3 | 16.71 | 16.64 |
| Double DQN | 100% | 19.44 | 20.8 | 16.63 | 16.55 |
