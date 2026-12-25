# 06. MaxEnt IRL (GridWorld)

```bash
python lessons/06_maxent_irl/maxent.py
```

Đổi `SEED` đầu file để chạy seed khác.

GridWorld 3×4, 200 quỹ đạo chuyên gia (π* từ Value Iteration), horizon 20, 500 vòng, lr 0.5:

| Seed | Σ\|μ_expert − μ\| | π từ reward học được trùng chuyên gia |
|---|---|---|
| 0 | 0.159 | 8/9 ô |
| 1 | 0.072 | 9/9 ô |
| 2 | 0.115 | 9/9 ô |
