import gymnasium as gym
import numpy as np

from rl_envs import CartPole


def test_matches_gymnasium_cartpole_v1():
    ours = CartPole()
    ref = gym.make("CartPole-v1")
    rng = np.random.default_rng(0)
    for episode in range(20):
        obs, _ = ours.reset(seed=episode)
        ref.reset(seed=episode)
        ref.unwrapped.state = ours.state.copy()
        while True:
            a = int(rng.integers(2))
            o1, r1, te1, tr1, _ = ours.step(a)
            o2, r2, te2, tr2, _ = ref.step(a)
            np.testing.assert_array_equal(o1, o2)
            assert (r1, te1, tr1) == (r2, te2, tr2)
            if te1 or tr1:
                break


def test_truncated_at_500():
    env = CartPole()
    env.reset(seed=0)
    for t in range(500):
        env.state = np.zeros(4)
        _, _, term, trunc, _ = env.step(t % 2)
        assert not term
    assert trunc
