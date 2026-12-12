# 05. Linear Programming (GridWorld)

```bash
python lessons/05_linear_programming/linear_programming.py
python lessons/05_linear_programming/linear_programming.py --noise 0.2 --gamma 0.9 --living-reward -0.04
```

GridWorld 3×4 (12 biến, 48 ràng buộc, HiGHS), so với Value Iteration:

| noise | γ | living reward | V*(S) | max\|V − V_VI\| | π trùng VI |
|---|---|---|---|---|---|
| 0.2 | 0.9 | 0 | 0.491 | 3.3e-09 | ✓ |
| 0.2 | 0.9 | −0.04 | 0.296 | 4.8e-09 | ✓ |
| 0.0 | 0.9 | 0 | 0.590 | 0 | ✓ |
| 0.2 | 0.99 | 0 | 0.927 | 7.6e-08 | ✓ |
