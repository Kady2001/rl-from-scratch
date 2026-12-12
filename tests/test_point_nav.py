"""Kiểm tra env PointNav: đúng API, tái lập được theo seed, cờ kết thúc đúng."""

import numpy as np

from rl_envs import PointNav


def test_api_and_shapes():
    env = PointNav()
    obs, info = env.reset(seed=0)
    assert obs.shape == (6,) and obs.dtype == np.float32
    assert isinstance(info, dict)
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert obs.shape == (6,)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
    assert env.observation_space.contains(obs)


def _rollout(seed):
    env = PointNav()
    obs, _ = env.reset(seed=seed)
    traj = [obs]
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
        traj.append(obs)
    return np.array(traj)


def test_same_seed_same_episode():
    np.testing.assert_array_equal(_rollout(42), _rollout(42))
    assert not np.array_equal(_rollout(42), _rollout(43))


def test_truncated_at_max_steps():
    env = PointNav(max_steps=10, goal_radius=0.0)  # bán kính 0 -> không bao giờ tới đích
    env.reset(seed=0)
    for t in range(10):
        _, _, term, trunc, _ = env.step(0)
        assert not term
        assert trunc == (t == 9)  # chỉ truncated ở đúng bước thứ 10


def test_terminated_when_reaching_goal():
    env = PointNav()
    env.reset(seed=0)
    env.goal = env.pos + np.array([0.15, 0.0], dtype=np.float32)  # đặt đích ngay bên phải
    for _ in range(20):
        _, r, term, trunc, info = env.step(1)  # đẩy +x
        if term:
            break
    assert term and info["is_success"] and not trunc
    assert r > env.goal_reward - 1  # bước cuối nhận thưởng tới đích


def test_standing_still_gives_no_free_reward():
    # Đứng yên thì chỉ bị phạt bước: không "ăn điểm" nhờ shaping (lỗi đã gặp khi thiết kế)
    env = PointNav()
    env.reset(seed=0)
    _, r, *_ = env.step(0)
    assert abs(r - (-env.step_penalty)) < 1e-6
