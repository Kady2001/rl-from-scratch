# RL from scratch

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy

```bash
python lessons/01_dqn/dqn.py

python lessons/02_reinforce/reinforce.py --seeds 0 1 2
python lessons/02_reinforce/plot.py

python lessons/03_value_iteration/value_iteration.py
python lessons/04_policy_iteration/policy_iteration.py
python lessons/05_linear_programming/linear_programming.py
python lessons/06_maxent_irl/maxent.py --seed 0

python lessons/07_trpo/trpo_cartpole.py
python lessons/08_ppo/ppo_clip_cartpole.py

python lessons/09_ddpg/ddpg_pendulum.py
python lessons/10_sac/sac_pendulum.py
```

## Kết quả (trung bình 3 seed)

| Bài | Thuật toán | Env | Return đánh giá cuối | Số seed đạt mức tối đa |
|---|---|---|---|---|
| [01](lessons/01_dqn/) | DQN | CartPole | 364.5 / 500 (10 ván; trước khi học: 35.4) | 2/3 |
| [01](lessons/01_dqn/) | Double DQN | CartPole | 321.4 / 500 (10 ván; trước khi học: 35.4) | 1/3 |
| [02](lessons/02_reinforce/) | REINFORCE | CartPole | 381.5 / 500 | 3/3 |
| [07](lessons/07_trpo/) | TRPO (policy tuyến tính) | CartPole | 456.2 / 500 (ngẫu nhiên: 21.0) | 2/3 |
| [08](lessons/08_ppo/) | PPO-Clip | CartPole | 442.8 / 500 (10 ván; trước khi học: 22.8) | 2/3 |
| [09](lessons/09_ddpg/) | DDPG | Pendulum | −109.7 / 0 (10 ván; trước khi học: −1333.6) | 3/3 (≥ −150) |
| [10](lessons/10_sac/) | SAC | Pendulum | −109.1 / 0 (10 ván; trước khi học: −1326.1) | 3/3 (≥ −150) |

## Kết quả dạng bảng (GridWorld 3×4, noise 0.2, γ 0.9)

| Bài | Thuật toán | Kết quả |
|---|---|---|
| [03](lessons/03_value_iteration/) | Value Iteration | 30 vòng, V*(S) = 0.491 |
| [04](lessons/04_policy_iteration/) | Policy Iteration | 3 vòng, V và π khớp Value Iteration |
| [05](lessons/05_linear_programming/) | Linear Programming | 1 LP (48 ràng buộc), V và π khớp Value Iteration |
| [06](lessons/06_maxent_irl/) | MaxEnt IRL | π từ reward học được trùng chuyên gia 26/27 ô (3 seed) |
