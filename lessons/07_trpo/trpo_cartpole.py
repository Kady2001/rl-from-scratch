import gymnasium as gym
import numpy as np

GAMMA = 0.99
MAX_KL = 0.01
N_EPISODES = 20
N_UPDATES = 12
SEED = 42
CG_ITERS = 10
BACKTRACK_STEPS = 10
N_EVAL = 100


def policy(states, theta):
    z = np.clip(states @ theta, -30, 30)
    return 1 / (1 + np.exp(-z))


def play(env, theta, rng, seed=None):
    state, _ = env.reset(seed=seed)
    states, actions, rewards = [], [], []
    while True:
        p_right = policy(state, theta)
        action = int(rng.random() < p_right)
        next_state, reward, terminated, truncated, _ = env.step(action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        state = next_state
        if terminated or truncated:
            return states, actions, rewards


def discounted_returns(rewards):
    returns = np.zeros(len(rewards))
    G = 0.0
    for t in reversed(range(len(rewards))):
        G = rewards[t] + GAMMA * G
        returns[t] = G
    return returns


def collect(env, theta, rng):
    all_states, all_actions, all_returns, lengths = [], [], [], []
    for _ in range(N_EPISODES):
        states, actions, rewards = play(env, theta, rng)
        all_states += states
        all_actions += actions
        all_returns.append(discounted_returns(rewards))
        lengths.append(len(rewards))
    return np.array(all_states), np.array(all_actions), np.concatenate(all_returns), np.mean(lengths)


def advantages(returns):
    return (returns - returns.mean()) / (returns.std() + 1e-8)


def surrogate(theta, theta_old, states, actions, adv):
    p, p_old = policy(states, theta), policy(states, theta_old)
    ratio = np.where(actions == 1, p / p_old, (1 - p) / (1 - p_old))
    return np.mean(ratio * adv)


def surrogate_grad(theta, states, actions, adv):
    p = policy(states, theta)
    return states.T @ ((actions - p) * adv) / len(states)


def mean_kl(theta_old, theta, states):
    p, q = policy(states, theta_old), policy(states, theta)
    return np.mean(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))


def fisher(theta, states):
    p = policy(states, theta)
    return states.T @ (states * (p * (1 - p))[:, None]) / len(states)


def conjugate_gradient(F, g):
    x = np.zeros_like(g)
    r = g.copy()
    d = g.copy()
    rr = r @ r
    for _ in range(CG_ITERS):
        Fd = F @ d
        alpha = rr / (d @ Fd)
        x += alpha * d
        r -= alpha * Fd
        rr_new = r @ r
        if rr_new < 1e-10:
            break
        d = r + rr_new / rr * d
        rr = rr_new
    return x


def trpo_step(theta, states, actions, adv):
    g = surrogate_grad(theta, states, actions, adv)
    F = fisher(theta, states)
    x = conjugate_gradient(F, g)
    full_step = np.sqrt(2 * MAX_KL / (x @ F @ x)) * x
    old_value = surrogate(theta, theta, states, actions, adv)
    for k in range(BACKTRACK_STEPS):
        new_theta = theta + 0.5**k * full_step
        kl = mean_kl(theta, new_theta, states)
        if kl <= MAX_KL and surrogate(new_theta, theta, states, actions, adv) > old_value:
            return new_theta, kl
    return theta, 0.0


def evaluate(env, theta, rng):
    return np.mean([len(play(env, theta, rng, seed=10_000 + i)[2]) for i in range(N_EVAL)])


def main():
    rng = np.random.default_rng(SEED)
    env = gym.make("CartPole-v1")
    env.reset(seed=SEED)
    theta = np.zeros(4)
    for update in range(1, N_UPDATES + 1):
        states, actions, returns, mean_len = collect(env, theta, rng)
        theta, kl = trpo_step(theta, states, actions, advantages(returns))
        print(f"update {update:2d} | mean length {mean_len:6.1f} | KL {kl:.4f} | theta {np.round(theta, 2)}")
    random_score = evaluate(env, np.zeros(4), np.random.default_rng(0))
    trpo_score = evaluate(env, theta, np.random.default_rng(0))
    print(f"random policy: {random_score:.1f} / 500")
    print(f"TRPO policy:   {trpo_score:.1f} / 500")


if __name__ == "__main__":
    main()
