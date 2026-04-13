"""Visualize trained PPO agent trajectories for SwarmBrain diagnostics.

Loads a saved model and renders 3 episodes as trajectory plots.
Saves PNG files to RESULTS_DIR for visual failure-mode analysis.

Usage:
    python diagnostics/visualize_trained.py [--model <path>] [--version <v1|v2>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from config import MODELS_DIR, RESULTS_DIR
from env.intercept_env import InterceptEnv


def visualize_model(model_path: str, version_tag: str = "v1", n_episodes: int = 3) -> None:
    """Load a PPO model and save trajectory plots for n_episodes.

    Args:
        model_path:  Path to the .zip model file.
        version_tag: Label string appended to output filenames.
        n_episodes:  Number of episodes to visualize.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = PPO.load(model_path)
    env = InterceptEnv()

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        i_traj: list[np.ndarray] = [env.interceptor_pos.copy()]
        e_traj: list[np.ndarray] = [env.intruder_pos.copy()]
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            i_traj.append(env.interceptor_pos.copy())
            e_traj.append(env.intruder_pos.copy())
            done = term or trunc

        i_arr = np.array(i_traj)
        e_arr = np.array(e_traj)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(i_arr[:, 0], i_arr[:, 1], "b-", linewidth=1.2, label="Interceptor")
        ax.plot(e_arr[:, 0], e_arr[:, 1], "r-", linewidth=1.2, label="Intruder")
        ax.scatter(*i_arr[0], c="blue", marker="o", s=80, zorder=5)
        ax.scatter(*e_arr[0], c="red",  marker="o", s=80, zorder=5)
        ax.scatter(*i_arr[-1], c="cyan",   marker="x", s=80, zorder=5)
        ax.scatter(*e_arr[-1], c="orange", marker="x", s=80, zorder=5)
        ax.set_xlim(-500, 500)
        ax.set_ylim(-500, 500)
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        ax.set_title(
            f"Episode {ep} [{version_tag}] | Intercept: {info.get('intercept')} "
            f"| Steps: {info.get('steps')} | Final dist: {info.get('distance', 0):.1f} m"
        )
        out_path = RESULTS_DIR / f"trained_ep_{version_tag}_{ep}.png"
        fig.savefig(str(out_path), dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(
            f"Episode {ep}: intercept={info.get('intercept')}, "
            f"steps={info.get('steps')}, final_dist={info.get('distance', 0):.1f} m | "
            f"Saved: {out_path}"
        )

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize trained PPO agent trajectories.")
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODELS_DIR / "ppo_interceptor_final.zip"),
        help="Path to PPO model .zip file.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Version tag for output filenames.",
    )
    args = parser.parse_args()

    visualize_model(model_path=args.model, version_tag=args.version)
    print("SELF-TEST PASSED: visualize_trained")
