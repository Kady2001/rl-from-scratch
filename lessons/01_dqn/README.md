# 01. DQN / Double DQN (CartPole)

```bash
python lessons/01_dqn/dqn.py
```

Đổi `DOUBLE = True` để chạy Double DQN. Mạng 4-128-128-2, 100 000 bước, buffer 50 000, batch 128, lr 5e-4, γ 0.99, ε 1 → 0.05 trong 20 000 bước, target cập nhật mỗi 500 bước, Huber loss, clip gradient 10. Đánh giá greedy trên 10 ván mỗi 5 000 bước:

| | Seed | Lần đầu đạt 500 | Điểm cuối | Q(s₀) dự đoán lớn nhất (tối đa thật 99.34) |
|---|---|---|---|---|
| DQN | 0 | 70k bước | 500.0 | 95.86 |
| DQN | 1 | 65k bước | 93.6 | 94.07 |
| DQN | 2 | 50k bước | 500.0 | 142.22 |
| Double DQN | 0 | 65k bước | 348.4 | 92.53 |
| Double DQN | 1 | 75k bước | 115.8 | 95.12 |
| Double DQN | 2 | 65k bước | 500.0 | 93.56 |
