# 03. Value Iteration (GridWorld)

```bash
python lessons/03_value_iteration/value_iteration.py
python lessons/03_value_iteration/value_iteration.py --noise 0.2 --gamma 0.9 --living-reward -0.04
```

GridWorld 3×4, dừng khi max|ΔV| < 1e-8:

| noise | γ | living reward | Số vòng lặp | V*(S) |
|---|---|---|---|---|
| 0.2 | 0.9 | 0 | 30 | 0.491 |
| 0.2 | 0.9 | −0.04 | 27 | 0.296 |
| 0.0 | 0.9 | 0 | 7 | 0.590 |
| 0.2 | 0.99 | 0 | 146 | 0.927 |
