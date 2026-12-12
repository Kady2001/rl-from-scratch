# 02. REINFORCE (CartPole)

```bash
python lessons/02_reinforce/reinforce.py --seeds 0 1 2
python lessons/02_reinforce/plot.py
```

Policy softmax 4 → 128 → 128 → 2, 1 episode / cập nhật, return-to-go chuẩn hoá theo episode,
γ = 0.99, Adam lr = 1e-3, 1000 episode.

![learning curve](learning_curve.png)

| Seed | Lần đầu đạt 500 trên cả 10 episode đánh giá | Eval cuối (ep 1000) |
|---|---|---|
| 0 | ep 350 (42 514 bước) | 500.0 |
| 1 | ep 150 (17 296 bước) | 144.5 |
| 2 | ep 125 (5 226 bước) | 500.0 |

Cả 3 seed đều đạt 500 nhưng không giữ ổn định: gradient chỉ ước lượng từ 1 episode nên phương sai lớn,
và một bước cập nhật xấu có thể làm chính sách đang tốt sụp xuống ~140.
