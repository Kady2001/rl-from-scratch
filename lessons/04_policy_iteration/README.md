# 04. Policy Iteration (GridWorld)

```bash
python lessons/04_policy_iteration/policy_iteration.py
python lessons/04_policy_iteration/policy_iteration.py --noise 0.2 --gamma 0.9 --living-reward -0.04
```

GridWorld 3×4, so với Value Iteration:

| noise | γ | living reward | Số vòng lặp | V*(S) | max\|V − V_VI\| | π trùng VI |
|---|---|---|---|---|---|---|
| 0.2 | 0.9 | 0 | 3 | 0.491 | 3.3e-09 | ✓ |
| 0.2 | 0.9 | −0.04 | 3 | 0.296 | 4.8e-09 | ✓ |
| 0.0 | 0.9 | 0 | 5 | 0.590 | 0 | ✓ |
| 0.2 | 0.99 | 0 | 3 | 0.927 | 7.6e-08 | ✓ |
