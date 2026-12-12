# RL from scratch

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
```

## Chạy

```bash
python lessons/01_dqn/dqn.py --algo dqn ddqn --seeds 0 1 2
python lessons/01_dqn/plot.py

python lessons/01_dqn_cartpole/dqn.py --algo dqn ddqn --seeds 0 1 2
python lessons/01_dqn_cartpole/plot.py

python lessons/02_reinforce/reinforce.py --seeds 0 1 2
python lessons/02_reinforce/plot.py
```

## Kết quả (trung bình 3 seed)

| Bài | Thuật toán | Env | Return đánh giá cuối | Số seed đạt mức tối đa |
|---|---|---|---|---|
| [01](lessons/01_dqn/) | DQN | PointNav | 19.50 (tới đích 100%) | 3/3 |
| [01](lessons/01_dqn/) | Double DQN | PointNav | 19.44 (tới đích 100%) | 3/3 |
| [01b](lessons/01_dqn_cartpole/) | DQN | CartPole | 252.3 / 500 | 2/3 |
| [01b](lessons/01_dqn_cartpole/) | Double DQN | CartPole | 487.0 / 500 | 3/3 |
| [02](lessons/02_reinforce/) | REINFORCE | CartPole | 381.5 / 500 | 3/3 |
