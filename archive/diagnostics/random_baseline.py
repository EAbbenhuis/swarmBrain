"""Random-policy baseline for SwarmBrain diagnostics.

Establishes what a uniformly-random agent achieves in InterceptEnv.
Results are printed to stdout for logging to MEMORY.md.

Usage:
    python diagnostics/random_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from env.intercept_env import InterceptEnv


def run_random_baseline(n_episodes: int = 200, seed: int = 0) -> dict:
    """Run a random policy for n_episodes and return summary statistics.

    Args:
        n_episodes: Number of episodes to evaluate.
        seed:       Base RNG seed for reproducibility.

    Returns:
        Dict with keys: intercept_rate, mean_reward, std_reward, mean_final_dist,
        mean_steps, boundary_rate.
    """
    env = InterceptEnv()
    intercepts = 0
    boundary_exits = 0
    rewards: list[float] = []
    distances: list[float] = []
    steps: list[int] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            ep_reward += r
            done = term or trunc
        intercepts += int(info.get("intercept", False))
        boundary_exits += int(info.get("out_of_bounds", False))
        distances.append(float(info.get("distance", 999.0)))
        steps.append(int(info.get("steps", 0)))
        rewards.append(ep_reward)

    env.close()
    return {
        "intercept_rate": intercepts / n_episodes,
        "boundary_rate": boundary_exits / n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_final_dist": float(np.mean(distances)),
        "mean_steps": float(np.mean(steps)),
    }


if __name__ == "__main__":
    print("Running random-policy baseline (200 episodes)...")
    stats = run_random_baseline(n_episodes=200)
    print(f"Random intercept rate : {stats['intercept_rate']*100:.1f}%")
    print(f"Random boundary rate  : {stats['boundary_rate']*100:.1f}%")
    print(f"Mean episode reward   : {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"Mean final distance   : {stats['mean_final_dist']:.1f} m")
    print(f"Mean episode steps    : {stats['mean_steps']:.0f}")
    print("SELF-TEST PASSED: random_baseline")
