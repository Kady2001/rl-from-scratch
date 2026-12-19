# 07. TRPO (CartPole)

```bash
python lessons/07_trpo/trpo_cartpole.py
```

Policy sigmoid tuyến tính (4 tham số), 12 lần cập nhật × 20 ván, γ 0.99, KL ≤ 0.01. Đánh giá 100 ván:

| Seed | Policy ngẫu nhiên | TRPO |
|---|---|---|
| 42 | 21.0 / 500 | 444.3 / 500 |
| 0 | 21.0 / 500 | 494.6 / 500 |
| 1 | 21.0 / 500 | 431.1 / 500 |
| 2 | 21.0 / 500 | 442.9 / 500 |
| 3 | 21.0 / 500 | 494.2 / 500 |
| 4 | 21.0 / 500 | 122.8 / 500 |
