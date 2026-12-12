# 02. REINFORCE (CartPole)

```bash
python lessons/02_reinforce/reinforce.py --seeds 0 1 2
python lessons/02_reinforce/plot.py
```

![learning curve](learning_curve.png)

1000 episode, đánh giá greedy trên 10 episode:

| Seed | Lần đầu đạt 500 (cả 10 episode) | Eval cuối |
|---|---|---|
| 0 | ep 350 (42 514 bước) | 500.0 |
| 1 | ep 150 (17 296 bước) | 144.5 |
| 2 | ep 125 (5 226 bước) | 500.0 |
