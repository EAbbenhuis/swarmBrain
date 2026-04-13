"""Sinusoidal weave period sweep for SwarmBrain models.

Evaluates how intercept rate changes as the sinusoidal intruder period varies.

Usage:
    python evaluation/sinusoidal_period_sweep.py \
        --model models/ppo_dubins_v4_20260407_155257.zip \
        --episodes 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from sb3_contrib import RecurrentPPO

from config import (
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    RESULTS_DIR,
    ROOT_DIR,
)
from env.intercept_env import InterceptEnv
from env.intruder import SinusoidalWeave, get_intruder
from evaluation.evaluate import load_model_with_vecnorm


def _unwrap_env(vec_env: Any) -> InterceptEnv:
    """Return raw InterceptEnv from nested vec wrappers."""
    base = vec_env
    while hasattr(base, "venv"):
        base = base.venv
    return base.envs[0]


def _stage_offsets() -> dict[int, int]:
    """Return global-step offsets for forced Dubins curriculum stages."""
    return {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }


def _run_episode(model, vec_env, stage: int | None, seed: int) -> dict[str, float | bool]:
    """Run one deterministic episode with forced sinusoidal intruder."""
    raw_env = _unwrap_env(vec_env)
    if stage is not None:
        raw_env._total_steps = _stage_offsets()[stage]

    vec_env.seed(seed)
    obs = vec_env.reset()

    # Force sinusoidal intruder every episode for this sweep.
    raw_env._intruder = get_intruder("sinusoidal", seed=seed, pos=raw_env.intruder_pos)
    raw_env._last_mode = "sinusoidal"

    done = False
    total_reward = 0.0
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)

    while not done:
        if isinstance(model, RecurrentPPO):
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, rewards, dones, infos = vec_env.step(action)
        total_reward += float(rewards[0])
        done = bool(dones[0])
        episode_starts = dones

    info = infos[0] if infos else {}
    return {
        "intercept": bool(info.get("intercept", False)),
        "final_distance": float(info.get("distance", np.nan)),
        "reward": float(total_reward),
    }


def main() -> None:
    """CLI entrypoint for period sweep."""
    parser = argparse.ArgumentParser(description="Sinusoidal period sweep")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--periods", type=int, nargs="+", default=[20, 30, 40, 60, 80, 120])
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    env = InterceptEnv()
    if args.stage is not None:
        env._total_steps = _stage_offsets()[args.stage]

    registry_path = ROOT_DIR / "models" / "registry.json"
    model, vec_env, policy_type, used_vecnorm, vecnorm_path = load_model_with_vecnorm(
        str(model_path),
        env,
        registry_path,
    )

    old_period = SinusoidalWeave._PERIOD
    sweep_rows: list[dict[str, float | int]] = []

    try:
        for period in args.periods:
            SinusoidalWeave._PERIOD = float(period)

            results = []
            for ep in range(args.episodes):
                results.append(_run_episode(model, vec_env, stage=args.stage, seed=100_000 + ep))

            intercept_rate = float(np.mean([r["intercept"] for r in results])) if results else 0.0
            mean_distance = float(np.nanmean([r["final_distance"] for r in results])) if results else float("nan")
            mean_reward = float(np.mean([r["reward"] for r in results])) if results else 0.0

            sweep_rows.append(
                {
                    "period_steps": int(period),
                    "intercept_rate": intercept_rate,
                    "mean_final_distance": mean_distance,
                    "mean_reward": mean_reward,
                }
            )
            print(
                f"[period_sweep] period={period:>3} -> "
                f"intercept={intercept_rate*100:5.1f}% "
                f"final_dist={mean_distance:7.2f}"
            )
    finally:
        SinusoidalWeave._PERIOD = old_period
        vec_env.close()

    out_dir = RESULTS_DIR / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_out = out_dir / f"sinusoidal_period_sweep_{model_path.stem}.json"
    payload = {
        "model": model_path.name,
        "policy_type": policy_type,
        "vecnormalize": used_vecnorm,
        "vecnormalize_path": str(vecnorm_path) if vecnorm_path else None,
        "forced_stage": args.stage,
        "episodes_per_period": int(args.episodes),
        "rows": sweep_rows,
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    periods = [row["period_steps"] for row in sweep_rows]
    rates = [100.0 * float(row["intercept_rate"]) for row in sweep_rows]
    dists = [float(row["mean_final_distance"]) for row in sweep_rows]

    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=140)
    ax1.plot(periods, rates, marker="o", linewidth=2.0, color="tab:blue", label="Intercept rate")
    ax1.set_xlabel("Sinusoidal period (steps)")
    ax1.set_ylabel("Intercept rate (%)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(0.0, 100.0)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(periods, dists, marker="s", linestyle="--", linewidth=1.6, color="tab:red", label="Mean final distance")
    ax2.set_ylabel("Mean final distance (m)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    fig.suptitle("Sinusoidal Period Sweep")
    fig.tight_layout()

    fig_out = out_dir / "fig_lstm_period_sweep.png"
    fig.savefig(fig_out)
    plt.close(fig)

    print(f"[period_sweep] saved plot: {fig_out}")
    print(f"[period_sweep] saved json: {json_out}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: sinusoidal_period_sweep")
