"""
episode_breakdown.py

Runs N episodes and prints a full per-step reward component breakdown.
Used to diagnose reward signal issues without waiting for TensorBoard.

Can run with:
  - A trained model: --model <path.zip>
  - Random policy:   --random (no model needed)

Usage:
    python diagnostics/episode_breakdown.py --random --episodes 3 --stage 1
    python diagnostics/episode_breakdown.py --model models/ppo_dubins_v5_*.zip --episodes 3 --stage 3

Output:
    Console table + results/diagnostics/episode_breakdown_<timestamp>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sb3_contrib import RecurrentPPO

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import (
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    INTERCEPT_RADIUS,
    R_PROXIMITY_RADIUS,
    RESULTS_DIR,
    ROOT_DIR,
    make_run_id,
)
from env.intercept_env import InterceptEnv
from evaluation.evaluate import load_model_with_vecnorm


COMPONENT_KEYS = [
    "r_progress",
    "r_heading",
    "r_closing",
    "r_loiter",
    "r_time",
    "r_fuel",
    "r_boundary_soft",
    "r_intercept",
    "r_boundary_hard",
    "r_quality",
]

CSV_COLUMNS = [
    "episode",
    "step",
    "dist",
    "r_progress",
    "r_heading",
    "r_boundary_soft",
    "r_time",
    "r_fuel",
    "r_intercept",
    "r_boundary_hard",
    "r_cumulative",
    "heading_error_deg",
    "heading_aligned",
    "stage",
]


def _stage_offsets() -> dict[int, int]:
    """Return global-step offsets used to force Dubins curriculum stages.

    Returns:
        Mapping of stage id to global step offset.
    """
    return {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }


def _force_curriculum_stage(env: InterceptEnv, stage: int | None) -> None:
    """Force a curriculum stage by setting env._total_steps.

    Args:
        env: Raw environment instance.
        stage: Optional stage id in {1, 2, 3}.
    """
    if stage is None:
        return
    env._total_steps = int(_stage_offsets()[stage])


def _resolve_model_path(model_arg: str) -> Path:
    """Resolve model path, allowing wildcard patterns.

    Args:
        model_arg: Path or glob pattern to model zip.

    Returns:
        Resolved model file path.

    Raises:
        FileNotFoundError: If no file matches.
    """
    candidate = Path(model_arg)
    if "*" in model_arg or "?" in model_arg:
        matches = sorted(ROOT_DIR.glob(model_arg)) if not candidate.is_absolute() else sorted(candidate.parent.glob(candidate.name))
        if not matches:
            raise FileNotFoundError(f"No model matches pattern: {model_arg}")
        return matches[-1]

    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    if not candidate.exists():
        raise FileNotFoundError(f"Model not found: {candidate}")
    return candidate


def _get_raw_env(vec_env: Any) -> InterceptEnv:
    """Unwrap VecNormalize/VecMonitor and return the raw InterceptEnv.

    Args:
        vec_env: Wrapped vectorized environment.

    Returns:
        Underlying InterceptEnv instance.
    """
    base = vec_env
    while hasattr(base, "venv"):
        base = base.venv
    return base.envs[0]


def _init_episode_summary(episode_id: int, stage: int | None) -> dict[str, Any]:
    """Create mutable summary storage for one episode.

    Args:
        episode_id: 1-based episode number.
        stage: Optional forced stage.

    Returns:
        Episode summary dictionary.
    """
    return {
        "episode": episode_id,
        "stage": stage if stage is not None else 0,
        "intercept": False,
        "out_of_bounds": False,
        "steps": 0,
        "total_reward": 0.0,
        "final_distance": float("nan"),
        "min_distance_achieved": float("inf"),
        "heading_aligned_pct": 0.0,
        "component_totals": {key: 0.0 for key in COMPONENT_KEYS},
    }


def _update_episode_step(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    episode_id: int,
    step_idx: int,
    reward: float,
    info: dict[str, Any],
) -> None:
    """Update per-step logs and rolling summary.

    Args:
        rows: Per-step row list for current episode.
        summary: Episode summary dictionary.
        episode_id: 1-based episode number.
        step_idx: 1-based step index.
        reward: Scalar reward from env step.
        info: Info dict from env step.
    """
    rc = info.get("reward_components", {})

    dist = float(rc.get("dist", info.get("distance", np.nan)))
    stage = int(rc.get("stage", info.get("curriculum_stage", summary["stage"])))
    heading_aligned = bool(rc.get("heading_aligned", False))

    summary["stage"] = stage
    summary["steps"] = step_idx
    summary["total_reward"] += float(reward)
    summary["final_distance"] = dist
    summary["min_distance_achieved"] = min(float(summary["min_distance_achieved"]), dist)
    summary["intercept"] = summary["intercept"] or float(rc.get("r_intercept", 0.0)) > 0.0
    summary["out_of_bounds"] = bool(rc.get("out_of_bounds", info.get("out_of_bounds", False)))

    for key in COMPONENT_KEYS:
        summary["component_totals"][key] += float(rc.get(key, 0.0))

    if heading_aligned:
        summary["heading_aligned_pct"] += 1.0

    row: dict[str, Any] = {
        "episode": episode_id,
        "step": step_idx,
        "dist": dist,
        "r_cumulative": float(summary["total_reward"]),
        "heading_error_deg": float(rc.get("heading_error_deg", 0.0)),
        "heading_aligned": heading_aligned,
        "stage": stage,
    }
    for key in COMPONENT_KEYS:
        row[key] = float(rc.get(key, 0.0))

    rows.append(row)


def _finalize_episode_summary(summary: dict[str, Any]) -> None:
    """Finalize derived summary metrics after one episode.

    Args:
        summary: Episode summary dictionary.
    """
    if summary["steps"] > 0:
        summary["heading_aligned_pct"] = (summary["heading_aligned_pct"] / float(summary["steps"])) * 100.0
    else:
        summary["heading_aligned_pct"] = 0.0


def _print_episode_summary(summary: dict[str, Any]) -> None:
    """Print one episode component decomposition table.

    Args:
        summary: Episode summary dictionary.
    """
    denom = abs(float(summary["total_reward"]))
    if denom < 1e-9:
        denom = 1.0

    dominant_key = max(COMPONENT_KEYS, key=lambda k: abs(summary["component_totals"].get(k, 0.0)))

    print(
        f"Episode {summary['episode']} | Stage {summary['stage']} | "
        f"INTERCEPT={summary['intercept']} | Steps={summary['steps']} | "
        f"Total reward={summary['total_reward']:.1f}"
    )
    print("-" * 79)
    print("Component          | Total     | Mean/step | % of |total_reward|")
    print("-" * 79)

    for key in COMPONENT_KEYS:
        total = float(summary["component_totals"].get(key, 0.0))
        mean_step = total / float(max(summary["steps"], 1))
        pct = (abs(total) / denom) * 100.0
        dominant = "  <- DOMINANT" if key == dominant_key and abs(total) > 1e-9 else ""
        print(f"{key:<18} | {total:+8.2f} | {mean_step:+8.3f} | {pct:7.1f}%{dominant}")

    print("-" * 79)
    print(f"Heading aligned    : {summary['heading_aligned_pct']:.1f}% of steps")
    print(f"Out of bounds      : {'YES' if summary['out_of_bounds'] else 'NO'}")
    print(f"Final distance     : {summary['final_distance']:.1f}m")
    print(f"min_dist_achieved  : {summary['min_distance_achieved']:.1f}m")
    print()


def _save_episode_plot(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
    run_id: str,
) -> None:
    """Save 2-panel diagnostic figure for one episode.

    Args:
        rows: Per-step rows for one episode.
        summary: Episode summary dictionary.
        output_dir: Output directory.
        run_id: Timestamp run identifier.
    """
    if not rows:
        return

    steps = np.array([int(r["step"]) for r in rows], dtype=int)
    distance = np.array([float(r["dist"]) for r in rows], dtype=float)

    plot_components = [
        "r_progress",
        "r_heading",
        "r_closing",
        "r_loiter",
        "r_time",
        "r_fuel",
        "r_boundary_soft",
        "r_intercept",
        "r_boundary_hard",
        "r_quality",
    ]
    series = {k: np.array([float(r.get(k, 0.0)) for r in rows], dtype=float) for k in plot_components}

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    colors = {
        "r_progress": "#2ca02c",
        "r_heading": "#17becf",
        "r_closing": "#1f77b4",
        "r_loiter": "#ff7f0e",
        "r_time": "#d62728",
        "r_fuel": "#8c564b",
        "r_boundary_soft": "#9467bd",
        "r_intercept": "#bcbd22",
        "r_boundary_hard": "#7f7f7f",
        "r_quality": "#e377c2",
    }

    cum_pos = np.zeros_like(steps, dtype=float)
    cum_neg = np.zeros_like(steps, dtype=float)
    for key in plot_components:
        vals = series[key]
        pos = np.clip(vals, 0.0, None)
        neg = np.clip(vals, None, 0.0)

        if np.any(pos > 0.0):
            axes[0].fill_between(
                steps,
                cum_pos,
                cum_pos + pos,
                color=colors[key],
                alpha=0.65,
                label=key,
            )
            cum_pos = cum_pos + pos

        if np.any(neg < 0.0):
            axes[0].fill_between(
                steps,
                cum_neg,
                cum_neg + neg,
                color=colors[key],
                alpha=0.65,
                label=key,
            )
            cum_neg = cum_neg + neg

    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_ylabel("Reward components")
    axes[0].set_title(
        f"Episode {summary['episode']} reward decomposition "
        f"(stage {summary['stage']}, intercept={summary['intercept']})"
    )
    axes[0].grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    dedup: dict[str, Any] = {}
    for h, l in zip(handles, labels):
        if l not in dedup:
            dedup[l] = h
    axes[0].legend(dedup.values(), dedup.keys(), loc="upper right", ncol=2, fontsize=8)

    axes[1].plot(steps, distance, color="#1f77b4", linewidth=1.8, label="Distance")
    axes[1].axhline(
        INTERCEPT_RADIUS,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"INTERCEPT_RADIUS={INTERCEPT_RADIUS:.1f}m",
    )
    axes[1].axhline(
        R_PROXIMITY_RADIUS,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.2,
        label=f"PROXIMITY_RADIUS={R_PROXIMITY_RADIUS:.1f}m",
    )
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Distance to intruder (m)")
    axes[1].set_title("Distance trajectory")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out = output_dir / f"episode_breakdown_{run_id}_ep{summary['episode']:02d}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _write_csv(all_rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Write per-step episode data to CSV.

    Args:
        all_rows: All per-step rows from all episodes.
        csv_path: Destination CSV path.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k) for k in CSV_COLUMNS})


def _run_random_episodes(episodes: int, stage: int | None, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run diagnostic episodes with random actions.

    Args:
        episodes: Number of episodes to run.
        stage: Optional forced curriculum stage.
        seed: Base seed.

    Returns:
        Tuple of (all_rows, summaries).
    """
    env = InterceptEnv()
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        _force_curriculum_stage(env, stage)
        env.reset(seed=seed + ep - 1)

        rows: list[dict[str, Any]] = []
        summary = _init_episode_summary(episode_id=ep, stage=stage)

        done = False
        step_idx = 0
        while not done:
            step_idx += 1
            action = env.action_space.sample()
            _, reward, terminated, truncated, info = env.step(action)
            _update_episode_step(rows=rows, summary=summary, episode_id=ep, step_idx=step_idx, reward=float(reward), info=info)
            done = bool(terminated or truncated)

        _finalize_episode_summary(summary)
        _print_episode_summary(summary)

        all_rows.extend(rows)
        summaries.append(summary)

    env.close()
    return all_rows, summaries


def _run_model_episodes(
    model_path: Path,
    episodes: int,
    stage: int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run diagnostic episodes with a trained policy.

    Args:
        model_path: Path to model zip file.
        episodes: Number of episodes to run.
        stage: Optional forced curriculum stage.
        seed: Base seed.

    Returns:
        Tuple of (all_rows, summaries).
    """
    raw_env = InterceptEnv()
    registry_path = ROOT_DIR / "models" / "registry.json"

    model, vec_env, policy_type, _used_vecnorm, _vecnorm_path = load_model_with_vecnorm(
        str(model_path), raw_env, registry_path
    )
    is_recurrent = isinstance(model, RecurrentPPO) or policy_type == "recurrent"

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        env = _get_raw_env(vec_env)
        _force_curriculum_stage(env, stage)
        vec_env.seed(seed + ep - 1)
        obs = vec_env.reset()

        rows: list[dict[str, Any]] = []
        summary = _init_episode_summary(episode_id=ep, stage=stage)

        done = False
        step_idx = 0
        lstm_states = None
        episode_starts = np.ones((obs.shape[0],), dtype=bool)

        while not done:
            step_idx += 1
            if is_recurrent:
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True,
                )
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, rewards, dones, infos = vec_env.step(action)
            info = infos[0] if infos else {}

            _update_episode_step(
                rows=rows,
                summary=summary,
                episode_id=ep,
                step_idx=step_idx,
                reward=float(rewards[0]),
                info=info,
            )

            done = bool(dones[0])
            episode_starts = dones

        _finalize_episode_summary(summary)
        _print_episode_summary(summary)

        all_rows.extend(rows)
        summaries.append(summary)

    vec_env.close()
    return all_rows, summaries


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser.

    Returns:
        Argument parser for this script.
    """
    parser = argparse.ArgumentParser(description="Episode-level reward decomposition diagnostics")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str, help="Path or glob pattern to model zip")
    group.add_argument("--random", action="store_true", help="Use random policy baseline")

    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=None, help="Force curriculum stage")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    return parser


def main() -> None:
    """CLI entrypoint for episode reward decomposition diagnostics."""
    parser = _build_parser()
    args = parser.parse_args()

    run_id = make_run_id()
    out_dir = RESULTS_DIR / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.random:
        all_rows, summaries = _run_random_episodes(
            episodes=args.episodes,
            stage=args.stage,
            seed=args.seed,
        )
    else:
        model_path = _resolve_model_path(args.model)
        print(f"[episode_breakdown] Using model: {model_path}")
        all_rows, summaries = _run_model_episodes(
            model_path=model_path,
            episodes=args.episodes,
            stage=args.stage,
            seed=args.seed,
        )

    csv_path = out_dir / f"episode_breakdown_{run_id}.csv"
    _write_csv(all_rows=all_rows, csv_path=csv_path)
    print(f"Saved CSV: {csv_path}")

    for ep_summary in summaries:
        ep_rows = [row for row in all_rows if int(row["episode"]) == int(ep_summary["episode"])]
        _save_episode_plot(rows=ep_rows, summary=ep_summary, output_dir=out_dir, run_id=run_id)
    print(f"Saved plots: {out_dir}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: episode_breakdown")
