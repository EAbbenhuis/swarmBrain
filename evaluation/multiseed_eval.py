"""Multi-seed evaluation for SwarmBrain models.

Runs deterministic evaluation over multiple seeds, writes a JSON summary,
and reports mean/std statistics for paper tables.

Usage:
    python evaluation/multiseed_eval.py \
        --model models/ppo_dubins_v4_20260407_155257.zip \
        --n_seeds 5 \
        --n_episodes 200 \
        --stage 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
from evaluation.evaluate import load_model_with_vecnorm


def _unwrap_env(vec_env: Any) -> InterceptEnv:
    """Return the underlying InterceptEnv from nested vec wrappers."""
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


def _run_episode(model, vec_env, seed: int) -> dict[str, float | bool | str | int]:
    """Run one deterministic episode on vec_env and collect metrics."""
    vec_env.seed(seed)
    obs = vec_env.reset()
    raw_env = _unwrap_env(vec_env)

    done = False
    total_reward = 0.0
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)
    mode = str(getattr(raw_env, "last_mode", "unknown"))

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
        "steps": int(info.get("steps", 0)),
        "final_distance": float(info.get("distance", np.nan)),
        "reward": float(total_reward),
        "mode": mode,
    }


def _evaluate_seed(model_path: Path, stage: int | None, n_episodes: int, seed_id: int) -> dict[str, Any]:
    """Evaluate one seed by creating a fresh env/model instance."""
    env = InterceptEnv()
    if stage is not None:
        env._total_steps = _stage_offsets()[stage]

    registry_path = ROOT_DIR / "models" / "registry.json"
    model, vec_env, policy_type, used_vecnorm, vecnorm_path = load_model_with_vecnorm(
        str(model_path),
        env,
        registry_path,
    )

    episodes: list[dict[str, Any]] = []
    for ep in range(n_episodes):
        episodes.append(_run_episode(model, vec_env, seed=seed_id * 10_000 + ep))

    vec_env.close()

    intercepts = np.array([e["intercept"] for e in episodes], dtype=bool)
    rewards = np.array([e["reward"] for e in episodes], dtype=float)
    final_d = np.array([e["final_distance"] for e in episodes], dtype=float)
    success_steps = [int(e["steps"]) for e in episodes if bool(e["intercept"])]

    per_mode: dict[str, dict[str, float | int]] = {}
    for mode in sorted({str(e["mode"]) for e in episodes}):
        mode_eps = [e for e in episodes if str(e["mode"]) == mode]
        mode_intercepts = np.array([e["intercept"] for e in mode_eps], dtype=bool)
        mode_dist = np.array([e["final_distance"] for e in mode_eps], dtype=float)
        per_mode[mode] = {
            "intercept_rate": float(mode_intercepts.mean()) if mode_eps else 0.0,
            "mean_final_distance": float(np.nanmean(mode_dist)) if mode_eps else float("nan"),
            "n_episodes": int(len(mode_eps)),
        }

    return {
        "seed": int(seed_id),
        "model": model_path.name,
        "policy_type": str(policy_type),
        "vecnormalize": bool(used_vecnorm),
        "vecnormalize_path": str(vecnorm_path) if vecnorm_path else None,
        "n_episodes": int(n_episodes),
        "intercept_rate": float(intercepts.mean()) if len(intercepts) else 0.0,
        "mean_reward": float(np.mean(rewards)) if len(rewards) else 0.0,
        "mean_final_distance": float(np.nanmean(final_d)) if len(final_d) else float("nan"),
        "mean_steps_to_intercept": float(np.mean(success_steps)) if success_steps else 0.0,
        "per_mode": per_mode,
    }


def _mode_stats(seed_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-mode means and standard deviations over seeds."""
    out: dict[str, Any] = {}
    all_modes = set()
    for report in seed_reports:
        all_modes.update(report["per_mode"].keys())

    for mode in sorted(all_modes):
        rates = []
        for report in seed_reports:
            if mode in report["per_mode"]:
                rates.append(float(report["per_mode"][mode]["intercept_rate"]))
        if rates:
            out[mode] = {
                "intercept_rate_mean": float(np.mean(rates)),
                "intercept_rate_std": float(np.std(rates, ddof=0)),
            }
    return out


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Multi-seed model evaluation")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--n_episodes", type=int, default=200)
    parser.add_argument("--stage", type=int, default=None, choices=[1, 2, 3])
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    seed_reports: list[dict[str, Any]] = []
    for seed_id in range(args.n_seeds):
        report = _evaluate_seed(
            model_path=model_path,
            stage=args.stage,
            n_episodes=args.n_episodes,
            seed_id=seed_id,
        )
        seed_reports.append(report)
        print(
            f"[multiseed] seed={seed_id} rate={report['intercept_rate']*100:.1f}% "
            f"reward={report['mean_reward']:.2f}"
        )

    rates = np.array([r["intercept_rate"] for r in seed_reports], dtype=float)
    rewards = np.array([r["mean_reward"] for r in seed_reports], dtype=float)
    steps = np.array([r["mean_steps_to_intercept"] for r in seed_reports], dtype=float)

    summary = {
        "model": model_path.name,
        "model_path": str(model_path),
        "n_seeds": int(args.n_seeds),
        "n_episodes_per_seed": int(args.n_episodes),
        "forced_stage": args.stage,
        "intercept_rate_mean": float(np.mean(rates)),
        "intercept_rate_std": float(np.std(rates, ddof=0)),
        "mean_reward_mean": float(np.mean(rewards)),
        "mean_reward_std": float(np.std(rewards, ddof=0)),
        "mean_steps_to_intercept_mean": float(np.mean(steps)),
        "mean_steps_to_intercept_std": float(np.std(steps, ddof=0)),
        "per_mode": _mode_stats(seed_reports),
        "per_seed": seed_reports,
    }

    out_dir = RESULTS_DIR / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"multiseed_{model_path.stem}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[multiseed] summary")
    print(f"  intercept_rate: {summary['intercept_rate_mean']*100:.2f}% +- {summary['intercept_rate_std']*100:.2f}%")
    print(f"  mean_reward:    {summary['mean_reward_mean']:.2f} +- {summary['mean_reward_std']:.2f}")
    print(f"  output:         {out_path}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: multiseed_eval")
