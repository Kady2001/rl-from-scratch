# 02. REINFORCE (CartPole)

```bash
python lessons/02_reinforce/reinforce.py
```

Đổi `SEED` đầu file để chạy seed khác. Policy 4-128-128-2, 1000 ván, mỗi ván một lần cập nhật, lr 1e-3, γ 0.99, return chuẩn hoá. Đánh giá greedy trên 10 ván mỗi 50 ván:

| Seed | Trước khi học | Lần đầu đạt 500 | Điểm cuối |
|---|---|---|---|
| 0 | 87.7 | ván 150 | 500.0 |
| 1 | 9.2 | ván 250 | 500.0 |
| 2 | 9.2 | ván 300 | 500.0 |
