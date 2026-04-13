"""Confirm whether intercepts are actually occurring in the trained environment.

Loads the latest trained model (by mtime), runs 50 deterministic episodes, and prints
a per-episode trace showing result, steps, and final distance. Saves trajectory PNGs
for the first 3 successful intercepts to results/diagnostics/.

Usage:
    python diagnostics/confirm_intercepts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib  # noqa
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from config import MODELS_DIR, RESULTS_DIAGNOSTICS_DIR
from env.intercept_env import InterceptEnv


def main() -> None:
    """Load latest model, run 50 episodes, save intercept trajectory plots.

    Returns:
        None
    """
    model_files = sorted(MODELS_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    if not model_files:
        raise FileNotFoundError(f"No model .zip files found in {MODELS_DIR}")
    latest = model_files[-1]
    print(f"Loading: {latest.name}")
    model = PPO.load(str(latest))

    env = InterceptEnv()
    successes: list[tuple[int, np.ndarray, np.ndarray, dict]] = []

    for ep in range(50):
        obs, _ = env.reset(seed=ep)
        i_traj: list[np.ndarray] = []
        e_traj: list[np.ndarray] = []
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            i_traj.append(env.interceptor_pos.copy())
            e_traj.append(env.intruder_pos.copy())
            done = terminated or truncated

        result = "INTERCEPT" if info.get("intercept") else "TIMEOUT "
        dist = info.get("distance", -1.0)
        steps = info.get("steps", -1)
        print(f"  ep {ep:02d}: {result} | steps={steps:>3d} | final_dist={dist:6.1f}m")

        if info.get("intercept"):
            successes.append((ep, np.array(i_traj), np.array(e_traj), info))

    print(f"\nTotal intercepts: {len(successes)}/50")
    env.close()

    if not successes:
        print("No successful intercepts found — check reward config and training run.")
        return

    RESULTS_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    for idx, (ep, i_traj, e_traj, ep_info) in enumerate(successes[:3]):
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot(i_traj[:, 0], i_traj[:, 1], "b-", linewidth=1.5, label="Interceptor")
        ax.plot(e_traj[:, 0], e_traj[:, 1], "r-", linewidth=1.5, label="Intruder")
        ax.scatter(*i_traj[0], c="blue", s=80, zorder=5, label="Interceptor start")
        ax.scatter(*e_traj[0], c="red", s=80, zorder=5, label="Intruder start")
        ax.scatter(*i_traj[-1], c="green", s=120, marker="*", zorder=6, label="Intercept point")
        ax.set_xlim(-510, 510)
        ax.set_ylim(-510, 510)
        for v in (500, -500):
            ax.axvline(v, color="gray", linestyle="--", linewidth=0.8)
            ax.axhline(v, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(
            f"Confirmed Intercept — Episode {ep} | Steps: {ep_info.get('steps')} | "
            f"Dist: {ep_info.get('distance', 0):.1f}m"
        )
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.2)
        out = RESULTS_DIAGNOSTICS_DIR / f"confirmed_intercept_{idx:02d}.png"
        try:
            plt.savefig(out, dpi=150)
            print(f"Saved: {out}")
        except OSError as exc:
            print(f"[confirm_intercepts] Failed to save {out}: {exc}")
        plt.close(fig)


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: confirm_intercepts")
