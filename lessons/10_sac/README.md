# 10. SAC (Pendulum)

```bash
python lessons/10_sac/sac_pendulum.py
```

Actor Gaussian + tanh 3-128-128-2, 2 critic 4-128-128-1, 20 000 bước (1 000 bước đầu ngẫu nhiên), batch 64, lr 3e-4, γ 0.99, τ 0.005, α 0.2. Đánh giá 10 ván, action tanh(μ) (tối đa 0):

| Seed | Trước khi học | Bước 5 000 | Bước 10 000 | Bước 20 000 |
|---|---|---|---|---|
| 42 | −1340.1 | −844.1 | −123.2 | −110.2 |
| 0 | −1115.3 | −246.9 | −123.4 | −109.2 |
| 1 | −1427.1 | −330.4 | −111.4 | −109.5 |
| 2 | −1435.8 | −666.9 | −110.3 | −108.6 |
