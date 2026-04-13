"""
full_eval_report.py

Comprehensive evaluation and visualisation for a trained SwarmBrain model.
Generates all plots and statistics needed for paper figures and debugging.

Usage:
    python diagnostics/full_eval_report.py --model <path.zip> [--stage 1|2|3] [--episodes 200]

Outputs (all saved to results/paper_figures/<model_stem>/):
    01_trajectory_grid.png
    02_trajectory_overlay.png
    03_trajectory_evolution.gif
    04_heading_vs_bearing.png
    05_reward_components.png
    06_distance_over_time.png
    07_intercept_rate_by_mode.png
    08_final_distance_histogram.png
    09_action_distribution.png
    10_noise_sweep.png
    11_stage_transfer.png
    12_success_vs_failure.png
    summary_stats.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from env.intercept_env import InterceptEnv
from evaluation.evaluate import load_model_with_vecnorm

ARENA_BOUND = cfg.ARENA_BOUND
DUBINS_CURRICULUM_STAGE_1_STEPS = cfg.DUBINS_CURRICULUM_STAGE_1_STEPS
DUBINS_CURRICULUM_STAGE_2_STEPS = cfg.DUBINS_CURRICULUM_STAGE_2_STEPS
DUBINS_ENABLED = cfg.DUBINS_ENABLED
DUBINS_STAGE_2_INTRUDER_MAX_SPEED = cfg.DUBINS_STAGE_2_INTRUDER_MAX_SPEED
HEADING_GATE_ANGLE = cfg.HEADING_GATE_ANGLE
INTRUDER_MAX_SPEED = cfg.INTRUDER_MAX_SPEED
INTERCEPT_RADIUS = cfg.INTERCEPT_RADIUS
MAX_STEPS = cfg.MAX_STEPS
MODELS_DIR = cfg.MODELS_DIR
RESULTS_DIR = cfg.RESULTS_DIR
ROOT_DIR = cfg.ROOT_DIR

# Legacy diagnostics constants are optional in the cleaned config.
R_PROXIMITY_RADIUS = float(getattr(cfg, "R_PROXIMITY_RADIUS", 0.0))
R_LOITER_PENALTY_RADIUS = float(getattr(cfg, "R_LOITER_PENALTY_RADIUS", 0.0))


@dataclass
class EpisodeRecord:
    """Container for one episode's detailed trajectory and metrics."""

    episode_id: int
    intruder_mode: str
    intercept: bool
    closing_velocity_at_intercept: float
    steps: int
    final_distance: float
    total_reward: float
    curriculum_stage: int
    interceptor_traj: np.ndarray
    intruder_traj: np.ndarray
    headings: np.ndarray | None
    bearings: np.ndarray | None
    distances: np.ndarray
    rewards: np.ndarray
    actions: np.ndarray
    reward_components: dict[str, np.ndarray]


def _stage_offsets() -> dict[int, int]:
    """Return global-step offsets used to force Dubins curriculum stages."""
    return {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }


def _get_raw_env(vec_env: Any) -> InterceptEnv:
    """Unwrap VecNormalize/VecMonitor and return raw InterceptEnv."""
    base = vec_env
    while hasattr(base, "venv"):
        base = base.venv
    return base.envs[0]


def _apply_extra_obs_noise(obs: np.ndarray, sigma_m: float) -> np.ndarray:
    """Apply extra positional test noise in normalised relative space."""
    if sigma_m <= 0.0:
        return obs
    noisy = obs.copy()
    rel_scale = 2.0 * ARENA_BOUND
    noisy[:, 0:2] += np.random.normal(0.0, sigma_m / rel_scale, size=(obs.shape[0], 2)).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0)


def _wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) into [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _extract_numeric_reward_components(info: dict[str, Any]) -> dict[str, float]:
    """Extract numeric reward components from env info.

    Args:
        info: Single-step info dictionary from the vectorized environment.

    Returns:
        Mapping of reward component names to float values.
    """
    raw_components = info.get("reward_components", {})
    components: dict[str, float] = {}
    if not isinstance(raw_components, dict):
        return components

    for key, value in raw_components.items():
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            components[str(key)] = float(value)

    return components


def _run_one_episode(
    model,
    vec_env,
    episode_id: int,
    seed: int,
    extra_noise_sigma: float = 0.0,
) -> EpisodeRecord:
    """Run one deterministic episode and capture detailed step-by-step traces."""
    vec_env.seed(seed)
    obs = vec_env.reset()
    raw_env = _get_raw_env(vec_env)

    mode = str(getattr(raw_env, "last_mode", "unknown"))
    stage = int(raw_env._curriculum_stage if DUBINS_ENABLED else 0)

    interceptor_traj = [raw_env.interceptor_pos.copy()]
    intruder_traj = [raw_env.intruder_pos.copy()]
    headings: list[float] = []
    bearings: list[float] = []
    distances: list[float] = []
    rewards: list[float] = []
    actions: list[np.ndarray] = []
    components: dict[str, list[float]] = {}

    total_reward = 0.0
    done = False
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)

    while not done:
        i_xy_prev = raw_env.interceptor_pos.copy()
        e_xy_prev = raw_env.intruder_pos.copy()

        heading = float(raw_env._interceptor_heading) if DUBINS_ENABLED else None
        if DUBINS_ENABLED:
            bearing = float(np.arctan2(e_xy_prev[1] - i_xy_prev[1], e_xy_prev[0] - i_xy_prev[0]))
        else:
            bearing = None

        model_obs = _apply_extra_obs_noise(obs, sigma_m=extra_noise_sigma)

        if hasattr(model, "policy") and model.__class__.__name__.lower().startswith("recurrent"):
            action, lstm_states = model.predict(
                model_obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
        else:
            action, _ = model.predict(model_obs, deterministic=True)

        obs, reward_arr, dones, infos = vec_env.step(action)
        reward = float(reward_arr[0])
        done = bool(dones[0])
        episode_starts = dones

        info = infos[0]
        dist = float(info.get("distance", np.linalg.norm(raw_env.interceptor_pos - raw_env.intruder_pos)))

        comp = _extract_numeric_reward_components(info)

        if comp:
            if not components:
                for key in comp:
                    components[key] = []
            for key in components:
                components[key].append(comp.get(key, 0.0))

        headings.append(np.nan if heading is None else heading)
        bearings.append(np.nan if bearing is None else bearing)
        distances.append(dist)
        rewards.append(reward)
        actions.append(np.array(action[0], dtype=float))

        interceptor_traj.append(raw_env.interceptor_pos.copy())
        intruder_traj.append(raw_env.intruder_pos.copy())
        total_reward += reward

    info = infos[0] if infos else {}

    return EpisodeRecord(
        episode_id=int(episode_id),
        intruder_mode=mode,
        intercept=bool(info.get("intercept", False)),
        closing_velocity_at_intercept=float(info.get("closing_velocity", 0.0)),
        steps=int(info.get("steps", len(rewards))),
        final_distance=float(info.get("distance", distances[-1] if distances else np.nan)),
        total_reward=float(total_reward),
        curriculum_stage=int(info.get("curriculum_stage", stage)),
        interceptor_traj=np.asarray(interceptor_traj, dtype=float),
        intruder_traj=np.asarray(intruder_traj, dtype=float),
        headings=np.asarray(headings, dtype=float) if DUBINS_ENABLED else None,
        bearings=np.asarray(bearings, dtype=float) if DUBINS_ENABLED else None,
        distances=np.asarray(distances, dtype=float),
        rewards=np.asarray(rewards, dtype=float),
        actions=np.asarray(actions, dtype=float),
        reward_components={k: np.asarray(v, dtype=float) for k, v in components.items()},
    )


def _collect_episodes(
    model,
    vec_env,
    n_episodes: int,
    seed_offset: int = 0,
    extra_noise_sigma: float = 0.0,
    label: str = "episodes",
) -> list[EpisodeRecord]:
    """Collect multiple episodes into a consistent dataset for all plots."""
    records: list[EpisodeRecord] = []
    for ep in range(n_episodes):
        records.append(
            _run_one_episode(
                model=model,
                vec_env=vec_env,
                episode_id=ep,
                seed=seed_offset + ep,
                extra_noise_sigma=extra_noise_sigma,
            )
        )
        if (ep + 1) % 10 == 0 or (ep + 1) == n_episodes:
            print(f"[full_eval_report] {label}: {ep + 1}/{n_episodes}")
    return records


def _resample_series(y: np.ndarray, n_points: int = 300) -> np.ndarray:
    """Resample a 1D series to fixed length via linear interpolation."""
    if y.size == 0:
        return np.full((n_points,), np.nan, dtype=float)
    if y.size == 1:
        return np.full((n_points,), float(y[0]), dtype=float)
    x_old = np.linspace(0.0, 1.0, y.size)
    x_new = np.linspace(0.0, 1.0, n_points)
    return np.interp(x_new, x_old, y)


def _resample_traj(traj: np.ndarray, n_points: int = 300) -> np.ndarray:
    """Resample trajectory (T,2) to fixed length."""
    if traj.shape[0] <= 1:
        return np.repeat(traj[:1], n_points, axis=0)
    x = _resample_series(traj[:, 0], n_points=n_points)
    y = _resample_series(traj[:, 1], n_points=n_points)
    return np.column_stack([x, y])


def _draw_arena(ax: plt.Axes) -> None:
    """Draw dashed square arena boundary."""
    b = ARENA_BOUND
    square = np.array([[-b, -b], [b, -b], [b, b], [-b, b], [-b, -b]], dtype=float)
    ax.plot(square[:, 0], square[:, 1], linestyle="--", color="gray", linewidth=0.9, alpha=0.9)


def _plot_gradient_line(ax: plt.Axes, traj: np.ndarray, cmap: str, lw: float = 1.2) -> None:
    """Plot trajectory as a colour gradient from start to end."""
    if traj.shape[0] < 2:
        return
    colors = plt.get_cmap(cmap)(np.linspace(0.2, 0.95, traj.shape[0] - 1))
    for i in range(traj.shape[0] - 1):
        ax.plot(traj[i : i + 2, 0], traj[i : i + 2, 1], color=colors[i], linewidth=lw)


def _trajectory_grid(records: list[EpisodeRecord], out_path: Path) -> None:
    """Plot 01 — trajectory grid for up to 24 episodes."""
    n_show = min(24, len(records))
    rows, cols = 6, 4
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), dpi=200)

    for ax in axes.flat:
        ax.set_visible(False)

    for i in range(n_show):
        r = records[i]
        ax = axes.flat[i]
        ax.set_visible(True)

        _draw_arena(ax)
        _plot_gradient_line(ax, r.interceptor_traj, cmap="Blues", lw=1.5)
        _plot_gradient_line(ax, r.intruder_traj, cmap="Reds", lw=1.4)

        if DUBINS_ENABLED and r.headings is not None and r.headings.size > 0:
            idx = np.arange(0, min(r.headings.size, r.interceptor_traj.shape[0]), 10)
            if idx.size > 0:
                x = r.interceptor_traj[idx, 0]
                y = r.interceptor_traj[idx, 1]
                u = 20.0 * np.cos(r.headings[idx])
                v = 20.0 * np.sin(r.headings[idx])
                ax.quiver(
                    x,
                    y,
                    u,
                    v,
                    angles="xy",
                    scale_units="xy",
                    scale=1.0,
                    width=0.002,
                    color="tab:blue",
                    alpha=0.7,
                )

        if r.intercept:
            hit_idx = max(0, min(r.steps, r.interceptor_traj.shape[0] - 1))
            hit = r.interceptor_traj[hit_idx]
            ax.scatter(hit[0], hit[1], marker="*", s=120, color="gold", edgecolor="black", zorder=5)

        title_tail = "HIT" if r.intercept else f"{r.final_distance:.0f}m"
        ax.set_title(f"ep{r.episode_id} | {r.intruder_mode} | {title_tail}", fontsize=9)
        ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        border_color = "green" if r.intercept else "red"
        for s in ax.spines.values():
            s.set_edgecolor(border_color)
            s.set_linewidth(1.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _trajectory_overlay(records: list[EpisodeRecord], out_path: Path) -> None:
    """Plot 02 — all trajectories overlayed with success/failure split."""
    successes = [r for r in records if r.intercept]
    failures = [r for r in records if not r.intercept]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=200)
    panels = [
        (axes[0], successes, "Successes", "green"),
        (axes[1], failures, "Failures", "red"),
    ]

    for ax, group, title, color in panels:
        _draw_arena(ax)
        for r in group:
            ax.plot(r.interceptor_traj[:, 0], r.interceptor_traj[:, 1], color=color, alpha=0.3, linewidth=1.0)
            ax.scatter(r.interceptor_traj[0, 0], r.interceptor_traj[0, 1], color="blue", s=8, alpha=0.4)
            ax.scatter(r.intruder_traj[0, 0], r.intruder_traj[0, 1], color="red", s=8, alpha=0.4)

        if group:
            mean_traj = np.nanmean(np.stack([_resample_traj(r.interceptor_traj, 300) for r in group]), axis=0)
            ax.plot(mean_traj[:, 0], mean_traj[:, 1], color="black", linewidth=2.5, label="Mean trajectory")
            ax.legend(loc="upper right", fontsize=8)

        ax.set_title(title)
        ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    n_total = len(records)
    n_success = len(successes)
    n_fail = len(failures)
    fig.suptitle(f"Successes: {n_success}/{n_total} | Failures: {n_fail}/{n_total}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _parse_step_from_filename(path: Path) -> int | None:
    """Parse step count from common checkpoint filename patterns."""
    patterns = [r"rl_model_(\d+)_steps", r"_(\d{5,})\.zip$", r"ppo_interceptor_(\d+)\.zip"]
    for p in patterns:
        m = re.search(p, path.name)
        if m:
            return int(m.group(1))
    return None


def _run_fixed_scenario_for_model(
    model_path: Path,
    stage: int | None,
    registry_path: Path,
) -> tuple[np.ndarray, bool, int]:
    """Replay one deterministic scenario for trajectory-evolution visualisation."""
    env = InterceptEnv()
    if stage is not None:
        env._total_steps = _stage_offsets()[stage]

    model, vec_env, _ptype, _used_vecnorm, _vecpath = load_model_with_vecnorm(
        str(model_path),
        env,
        registry_path,
    )
    vec_env.seed(42)
    obs = vec_env.reset()

    raw_env = _get_raw_env(vec_env)
    traj = [raw_env.interceptor_pos.copy()]
    done = False
    steps = 0
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)
    intercept = False

    while not done and steps < MAX_STEPS:
        if hasattr(model, "policy") and model.__class__.__name__.lower().startswith("recurrent"):
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, _r, dones, infos = vec_env.step(action)
        done = bool(dones[0])
        episode_starts = dones
        traj.append(raw_env.interceptor_pos.copy())
        steps += 1
        if infos and infos[0].get("intercept", False):
            intercept = True

    vec_env.close()
    return np.asarray(traj, dtype=float), intercept, steps


def _trajectory_evolution_gif(model_path: Path, stage: int | None, out_path: Path) -> None:
    """Plot 03 — checkpoint evolution GIF, fallback to single-episode playback."""
    registry_path = ROOT_DIR / "models" / "registry.json"

    parts = model_path.stem.split("_")
    prefix = "_".join(parts[:-1]) if len(parts) > 1 else model_path.stem
    candidates = sorted(MODELS_DIR.glob(f"{prefix}*.zip"), key=lambda p: p.stat().st_mtime)
    if model_path.exists() and model_path not in candidates:
        candidates.append(model_path)
        candidates = sorted(set(candidates), key=lambda p: p.stat().st_mtime)

    if len(candidates) <= 1:
        traj, _intercept, _steps = _run_fixed_scenario_for_model(model_path, stage, registry_path)
        frames: list[Image.Image] = []
        for k in range(1, traj.shape[0], 5):
            fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
            _draw_arena(ax)
            ax.plot(traj[:k, 0], traj[:k, 1], color="tab:blue", linewidth=2.0)
            ax.scatter(traj[k - 1, 0], traj[k - 1, 1], color="tab:blue", s=40)
            ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
            ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
            ax.set_aspect("equal")
            ax.set_title(f"{model_path.name} | step {k}")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.tight_layout()
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()
            rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
            frames.append(Image.fromarray(rgba[:, :, :3]))
            plt.close(fig)

        if frames:
            durations = [120] * len(frames)
            durations[-1] = 3000
            frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
        return

    trajectories: list[np.ndarray] = []
    labels: list[str] = []
    for ckpt in candidates:
        traj, _intercept, _steps = _run_fixed_scenario_for_model(ckpt, stage, registry_path)
        trajectories.append(traj)
        parsed = _parse_step_from_filename(ckpt)
        if parsed is not None:
            labels.append(f"{ckpt.name} | {parsed:,} steps")
        else:
            labels.append(ckpt.name)

    frames: list[Image.Image] = []
    for i in range(len(trajectories)):
        fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
        _draw_arena(ax)

        for j in range(i + 1):
            alpha = 1.0 if j == i else 0.2
            lw = 2.4 if j == i else 1.2
            ax.plot(trajectories[j][:, 0], trajectories[j][:, 1], color="tab:blue", alpha=alpha, linewidth=lw)

        ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_aspect("equal")
        ax.set_title(labels[i])
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        frames.append(Image.fromarray(rgba[:, :, :3]))
        plt.close(fig)

    if frames:
        durations = [800] * len(frames)
        durations[-1] = 3000
        frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def _pick_representative(records: list[EpisodeRecord]) -> list[EpisodeRecord]:
    """Choose 3 representative episodes: success, near-miss, failure."""
    successes = sorted([r for r in records if r.intercept], key=lambda r: r.steps)
    failures = sorted([r for r in records if not r.intercept], key=lambda r: r.final_distance)

    chosen: list[EpisodeRecord] = []
    if successes:
        chosen.append(successes[0])
    if failures:
        chosen.append(failures[0])
    if len(failures) > 1:
        chosen.append(failures[-1])

    while len(chosen) < 3 and len(records) > len(chosen):
        candidate = records[len(chosen)]
        if candidate not in chosen:
            chosen.append(candidate)

    return chosen[:3]


def _heading_vs_bearing(records: list[EpisodeRecord], out_path: Path) -> dict[str, float] | None:
    """Plot 04 — heading and bearing evolution (Dubins only)."""
    if not DUBINS_ENABLED:
        return None

    reps = _pick_representative(records)
    if not reps:
        return None

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), dpi=200, sharex=False)

    all_errors = []
    succ_errors = []
    fail_errors = []

    for idx, r in enumerate(reps):
        ax = axes[idx]
        heading_deg = np.rad2deg(r.headings)
        bearing_deg = np.rad2deg(r.bearings)
        err_deg = np.abs(np.rad2deg(_wrap_angle_rad(r.bearings - r.headings)))

        all_errors.extend(err_deg.tolist())
        if r.intercept:
            succ_errors.extend(err_deg.tolist())
        else:
            fail_errors.extend(err_deg.tolist())

        x = np.arange(err_deg.size)
        within = err_deg < HEADING_GATE_ANGLE
        ax.plot(x, heading_deg, color="tab:blue", linewidth=1.2, label="Heading")
        ax.plot(x, bearing_deg, color="tab:red", linewidth=1.2, label="Bearing")
        ax.fill_between(x, -180, 180, where=within, color="green", alpha=0.08)
        ax.fill_between(x, -180, 180, where=~within, color="red", alpha=0.06)

        if r.intercept:
            ax.axvline(r.steps, color="gold", linewidth=1.4)

        ax.set_ylim(-180, 180)
        ax.set_ylabel("Angle (deg)")
        ax.set_title(f"Episode {r.episode_id} | {'success' if r.intercept else 'failure'}")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    ax = axes[3]
    for r in reps:
        err_deg = np.abs(np.rad2deg(_wrap_angle_rad(r.bearings - r.headings)))
        ax.plot(np.arange(err_deg.size), err_deg, linewidth=1.2, label=f"ep{r.episode_id}")
    ax.axhline(HEADING_GATE_ANGLE, linestyle="--", color="black", linewidth=1.2)
    ax.set_xlabel("Steps")
    ax.set_ylabel("|Heading - Bearing| (deg)")
    ax.set_title("Heading Error")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    stats = {
        "mean_heading_error_deg": float(np.mean(all_errors)) if all_errors else float("nan"),
        "pct_steps_within_gate": float(100.0 * np.mean(np.array(all_errors) < HEADING_GATE_ANGLE)) if all_errors else 0.0,
        "mean_error_successes_deg": float(np.mean(succ_errors)) if succ_errors else float("nan"),
        "mean_error_failures_deg": float(np.mean(fail_errors)) if fail_errors else float("nan"),
    }

    print("Heading Alignment Stats")
    print("-----------------------")
    print(f"Mean heading error (all episodes):     {stats['mean_heading_error_deg']:.1f}°")
    print(f"Fraction of steps within gate angle:   {stats['pct_steps_within_gate']:.1f}%")
    print(f"Mean heading error (successes only):   {stats['mean_error_successes_deg']:.1f}°")
    print(f"Mean heading error (failures only):    {stats['mean_error_failures_deg']:.1f}°")

    return stats


def _reward_components_plot(records: list[EpisodeRecord], out_path: Path) -> None:
    """Plot 05 — stacked per-step reward components for representative episodes."""
    reps = _pick_representative(records)
    if not reps:
        return

    component_specs = [
        ("r_progress", "r_progress", "tab:blue"),
        ("r_time", "r_time", "gray"),
        ("r_boundary_soft", "r_boundary_soft", "tab:red"),
        ("r_intercept", "r_intercept", "goldenrod"),
    ]

    fig, axes = plt.subplots(len(reps), 1, figsize=(13, 4 * len(reps)), dpi=200, sharex=False)
    if len(reps) == 1:
        axes = [axes]

    for ax, r in zip(axes, reps):
        x = np.arange(r.rewards.size)
        active_values: list[np.ndarray] = []
        active_labels: list[str] = []
        active_colors: list[str] = []

        for key, label, color in component_specs:
            series = r.reward_components.get(key)
            if series is None:
                continue
            if np.any(np.abs(series) > 1e-12):
                active_values.append(series)
                active_labels.append(label)
                active_colors.append(color)

        if active_values:
            ax.stackplot(
                x,
                *active_values,
                labels=active_labels,
                colors=active_colors,
                alpha=0.8,
            )
        else:
            ax.plot(x, r.rewards, color="tab:blue", linewidth=1.2, label="reward")

        ax2 = ax.twinx()
        ax2.plot(x, np.cumsum(r.rewards), color="black", linewidth=1.4, label="Cumulative reward")
        ax2.set_ylabel("Cumulative reward")

        ax.axvline(r.steps, color="gold", linewidth=1.5)
        ax.set_title(f"Episode {r.episode_id} | {'success' if r.intercept else 'failure'}")
        ax.set_ylabel("Per-step reward")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    axes[-1].set_xlabel("Steps")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _distance_over_time(records: list[EpisodeRecord], out_path: Path) -> None:
    """Plot 06 — distance-to-intruder over time for all episodes."""
    fig, ax = plt.subplots(figsize=(12, 6), dpi=200)

    succ = [r for r in records if r.intercept]
    fail = [r for r in records if not r.intercept]

    for r in succ:
        ax.plot(np.arange(r.distances.size), r.distances, color="green", alpha=0.25, linewidth=0.8)
    for r in fail:
        ax.plot(np.arange(r.distances.size), r.distances, color="red", alpha=0.25, linewidth=0.8)

    if succ:
        mean_succ = np.nanmean(np.stack([_resample_series(r.distances, n_points=300) for r in succ]), axis=0)
        ax.plot(np.linspace(0, MAX_STEPS, 300), mean_succ, color="green", linewidth=2.5, label="Mean success")
    if fail:
        mean_fail = np.nanmean(np.stack([_resample_series(r.distances, n_points=300) for r in fail]), axis=0)
        ax.plot(np.linspace(0, MAX_STEPS, 300), mean_fail, color="red", linewidth=2.5, label="Mean failure")

    ax.axhline(INTERCEPT_RADIUS, linestyle="--", color="black", linewidth=1.1, label="Intercept radius")
    if R_PROXIMITY_RADIUS > 0.0:
        ax.axhline(R_PROXIMITY_RADIUS, linestyle="--", color="tab:blue", linewidth=1.0, label="Proximity radius")
    if R_LOITER_PENALTY_RADIUS > 0.0:
        ax.axhline(R_LOITER_PENALTY_RADIUS, linestyle="--", color="tab:red", linewidth=1.0, label="Loiter radius")

    ax.set_xlim(0, MAX_STEPS)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Distance (m)")
    ax.set_title("Distance to Intruder Over Time")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _nice_mode_name(mode: str) -> str:
    """Map internal mode id to paper label."""
    mapping = {
        "constant": "ConstantVelocity",
        "random_turn": "RandomTurn",
        "sinusoidal": "SinusoidalWeave",
        "bearing_escape": "BearingEscape",
        "stationary": "Stationary",
    }
    return mapping.get(mode, mode)


def _intercept_rate_by_mode(records: list[EpisodeRecord], out_path: Path) -> dict[str, dict[str, float | int]]:
    """Plot 07 — per-mode intercept rates with count annotations."""
    mode_names = sorted({r.intruder_mode for r in records})
    stats: dict[str, dict[str, float | int]] = {}

    rates_pct = []
    errs = []
    colors = []
    labels = []
    counts = []

    for mode in mode_names:
        subset = [r for r in records if r.intruder_mode == mode]
        hits = np.array([r.intercept for r in subset], dtype=float)
        rate = float(hits.mean()) if hits.size else 0.0
        std = float(np.sqrt(rate * (1.0 - rate))) if hits.size > 10 else 0.0
        rate_pct = 100.0 * rate
        std_pct = 100.0 * std

        if rate_pct > 70.0:
            color = "green"
        elif rate_pct >= 40.0:
            color = "orange"
        else:
            color = "red"

        rates_pct.append(rate_pct)
        errs.append(std_pct)
        colors.append(color)
        labels.append(_nice_mode_name(mode))
        counts.append((int(hits.sum()), int(hits.size)))

        stats[mode] = {
            "intercept_rate": rate,
            "mean_final_dist": float(np.mean([r.final_distance for r in subset])) if subset else float("nan"),
            "n": int(len(subset)),
        }

    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    x = np.arange(len(labels))
    bars = ax.bar(x, rates_pct, yerr=errs, color=colors, alpha=0.85, capsize=4)

    overall = 100.0 * float(np.mean([r.intercept for r in records])) if records else 0.0
    ax.axhline(overall, linestyle="--", color="black", linewidth=1.2)

    for b, (h, n) in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{h}/{n}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylabel("Intercept rate (%)")
    ax.set_title("Intercept Rate by Intruder Mode")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return stats


def _final_distance_hist(records: list[EpisodeRecord], out_path: Path) -> float:
    """Plot 08 — final-distance histograms and close-miss rate."""
    all_final = np.array([r.final_distance for r in records], dtype=float)
    fail_final = np.array([r.final_distance for r in records if not r.intercept], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

    bins = np.arange(0, max(20.0, np.nanmax(all_final) + 10.0), 10.0)
    axes[0].hist(all_final, bins=bins, color="tab:gray", edgecolor="black", alpha=0.8)
    axes[0].axvline(INTERCEPT_RADIUS, linestyle="--", color="black", linewidth=1.1)
    axes[0].set_title("All episodes")
    axes[0].set_xlabel("Final distance (m)")
    axes[0].set_ylabel("Count")

    if fail_final.size > 0:
        counts, edges = np.histogram(fail_final, bins=bins)
        for c, left, right in zip(counts, edges[:-1], edges[1:]):
            color = "green" if right <= 20.0 else "gray"
            axes[1].bar((left + right) / 2.0, c, width=(right - left), color=color, edgecolor="black", alpha=0.8)
    axes[1].axvline(INTERCEPT_RADIUS, linestyle="--", color="black", linewidth=1.1)
    axes[1].set_title("Failures only")
    axes[1].set_xlabel("Final distance (m)")
    axes[1].set_ylabel("Count")

    close_fail_pct = float(100.0 * np.mean(fail_final < 20.0)) if fail_final.size else 0.0
    axes[1].text(0.98, 0.95, f"{close_fail_pct:.1f}% within 20m", transform=axes[1].transAxes, ha="right", va="top")

    for ax in axes:
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return close_fail_pct


def _action_distribution(records: list[EpisodeRecord], out_path: Path) -> dict[str, float]:
    """Plot 09 — thrust/turn distributions, action-distance relation, magnitude over time."""
    acts = np.concatenate([r.actions for r in records if r.actions.size > 0], axis=0)
    dists = np.concatenate([r.distances for r in records if r.distances.size > 0], axis=0)

    thrust = acts[:, 0] if acts.size else np.array([], dtype=float)
    turn = acts[:, 1] if acts.shape[1] > 1 else np.array([], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=200)

    axes[0, 0].hist(thrust, bins=40, color="tab:blue", alpha=0.85, edgecolor="black")
    axes[0, 0].set_title("Thrust action distribution")
    axes[0, 0].set_xlabel("action[0]")
    axes[0, 0].set_ylabel("Count")

    if DUBINS_ENABLED:
        axes[0, 1].hist(turn, bins=40, color="tab:orange", alpha=0.85, edgecolor="black")
        axes[0, 1].set_title("Turn-rate action distribution")
        axes[0, 1].set_xlabel("action[1]")
        axes[0, 1].set_ylabel("Count")
    else:
        axes[0, 1].text(0.5, 0.5, "Turn-rate not used\n(non-Dubins)", ha="center", va="center")
        axes[0, 1].set_axis_off()

    sc = axes[1, 0].scatter(thrust, turn, c=dists[: thrust.size], cmap="coolwarm", s=8, alpha=0.5)
    axes[1, 0].set_title("Action scatter coloured by distance")
    axes[1, 0].set_xlabel("action[0]")
    axes[1, 0].set_ylabel("action[1]")
    fig.colorbar(sc, ax=axes[1, 0], label="Distance (m)")

    mags = []
    for r in records:
        if r.actions.size == 0:
            continue
        mag = np.linalg.norm(r.actions, axis=1)
        mags.append(_resample_series(mag, n_points=300))
    if mags:
        mean_mag = np.nanmean(np.stack(mags), axis=0)
        axes[1, 1].plot(np.linspace(0, MAX_STEPS, 300), mean_mag, color="black", linewidth=2.0)
    axes[1, 1].set_title("Mean action magnitude over time")
    axes[1, 1].set_xlabel("Steps")
    axes[1, 1].set_ylabel("||action||")

    for ax in axes.flat:
        if ax.axison:
            ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "mean_thrust": float(np.mean(thrust)) if thrust.size else float("nan"),
        "std_thrust": float(np.std(thrust)) if thrust.size else float("nan"),
        "mean_turn_rate": float(np.mean(turn)) if turn.size else float("nan"),
        "std_turn_rate": float(np.std(turn)) if turn.size else float("nan"),
    }


def _noise_sweep(
    model,
    vec_env,
    out_path: Path,
    compare_model=None,
    compare_vec_env=None,
) -> dict[str, list[float]]:
    """Plot 10 — intercept-rate and final-distance degradation under extra noise."""
    sigmas = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0]

    mean_rates = []
    std_rates = []
    mean_final_dists = []

    compare_rates = []

    for sigma in sigmas:
        print(f"[full_eval_report] noise sweep sigma={sigma}m")
        seed_rates = []
        seed_final = []
        for seed_base in [0, 10_000, 20_000]:
            eps = _collect_episodes(
                model=model,
                vec_env=vec_env,
                n_episodes=30,
                seed_offset=seed_base,
                extra_noise_sigma=sigma,
                label=f"noise sigma={sigma} seed={seed_base}",
            )
            seed_rates.append(float(np.mean([e.intercept for e in eps])))
            seed_final.append(float(np.mean([e.final_distance for e in eps])))

        mean_rates.append(float(np.mean(seed_rates)))
        std_rates.append(float(np.std(seed_rates)))
        mean_final_dists.append(float(np.mean(seed_final)))

        if compare_model is not None and compare_vec_env is not None:
            cmp_eps = _collect_episodes(
                model=compare_model,
                vec_env=compare_vec_env,
                n_episodes=30,
                seed_offset=55_000,
                extra_noise_sigma=sigma,
                label=f"noise compare sigma={sigma}",
            )
            compare_rates.append(float(np.mean([e.intercept for e in cmp_eps])))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

    x = np.array(sigmas, dtype=float)
    axes[0].errorbar(x, 100.0 * np.array(mean_rates), yerr=100.0 * np.array(std_rates), marker="o", linewidth=2.0, label="Primary model")
    if compare_rates:
        axes[0].plot(x, 100.0 * np.array(compare_rates), marker="s", linewidth=2.0, label="Comparison model")
    axes[0].set_xlabel("Noise sigma (m)")
    axes[0].set_ylabel("Intercept rate (%)")
    axes[0].set_title("Noise robustness")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].plot(x, mean_final_dists, marker="o", linewidth=2.0)
    axes[1].set_xlabel("Noise sigma (m)")
    axes[1].set_ylabel("Mean final distance (m)")
    axes[1].set_title("Final distance vs noise")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "sigmas": [float(v) for v in sigmas],
        "intercept_rates": [float(v) for v in mean_rates],
    }


def _stage_transfer(
    model_path: Path,
    stage_env_factory,
    out_path: Path,
) -> dict[str, float] | None:
    """Plot 11 — evaluate transfer from stage 1 to 2 to 3 (Dubins only)."""
    if not DUBINS_ENABLED:
        return None

    registry_path = ROOT_DIR / "models" / "registry.json"
    stage_rates = {}
    stage_mode_rates: dict[int, dict[str, float]] = {}
    stage_mode_mean_dist: dict[int, dict[str, float]] = {}

    all_modes: set[str] = set()

    for stage in [1, 2, 3]:
        print(f"[full_eval_report] stage transfer evaluation at stage {stage}")
        env = stage_env_factory(stage)
        model, vec_env, _ptype, _used, _vp = load_model_with_vecnorm(str(model_path), env, registry_path)
        records = _collect_episodes(
            model=model,
            vec_env=vec_env,
            n_episodes=30,
            seed_offset=90_000 + 1_000 * stage,
            label=f"stage_transfer stage={stage}",
        )
        vec_env.close()

        stage_rates[stage] = float(np.mean([r.intercept for r in records]))
        modes = sorted({r.intruder_mode for r in records})
        all_modes.update(modes)

        stage_mode_rates[stage] = {}
        stage_mode_mean_dist[stage] = {}
        for m in modes:
            sub = [r for r in records if r.intruder_mode == m]
            stage_mode_rates[stage][m] = float(np.mean([r.intercept for r in sub])) if sub else 0.0
            stage_mode_mean_dist[stage][m] = float(np.mean([r.final_distance for r in sub])) if sub else float("nan")

    mode_list = sorted(all_modes)
    x = np.arange(3)
    width = 0.8 / max(1, len(mode_list))

    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    for j, mode in enumerate(mode_list):
        vals = [100.0 * stage_mode_rates[s].get(mode, 0.0) for s in [1, 2, 3]]
        bars = ax.bar(x + (j - (len(mode_list) - 1) / 2.0) * width, vals, width=width, label=_nice_mode_name(mode), alpha=0.85)
        for k, b in enumerate(bars):
            st = [1, 2, 3][k]
            mfd = stage_mode_mean_dist[st].get(mode, np.nan)
            if np.isfinite(mfd):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.2, f"{mfd:.1f}m", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(["Stage 1", "Stage 2", "Stage 3"])
    ax.set_ylabel("Intercept rate (%)")
    ax.set_title("Stage transfer performance")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "stage_1_rate": float(stage_rates[1]),
        "stage_2_rate": float(stage_rates[2]),
        "stage_3_rate": float(stage_rates[3]),
    }


def _success_failure_overlay(records: list[EpisodeRecord], out_path: Path) -> None:
    """Plot 12 — 4-panel success/failure trajectory overlays."""
    succ = [r for r in records if r.intercept]
    fail = [r for r in records if not r.intercept]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=200)

    # Panel 1: successes
    ax = axes[0, 0]
    _draw_arena(ax)
    for r in succ:
        ax.plot(r.interceptor_traj[:, 0], r.interceptor_traj[:, 1], color="green", alpha=0.4, linewidth=1.0)
        if DUBINS_ENABLED and r.headings is not None:
            idx = np.arange(0, min(r.headings.size, r.interceptor_traj.shape[0]), 20)
            if idx.size > 0:
                ax.quiver(
                    r.interceptor_traj[idx, 0],
                    r.interceptor_traj[idx, 1],
                    20.0 * np.cos(r.headings[idx]),
                    20.0 * np.sin(r.headings[idx]),
                    angles="xy", scale_units="xy", scale=1.0, width=0.002, color="tab:green", alpha=0.6,
                )
    ax.set_title("Successes")

    # Panel 2: failures
    ax = axes[0, 1]
    _draw_arena(ax)
    for r in fail:
        ax.plot(r.interceptor_traj[:, 0], r.interceptor_traj[:, 1], color="red", alpha=0.4, linewidth=1.0)
        if DUBINS_ENABLED and r.headings is not None:
            idx = np.arange(0, min(r.headings.size, r.interceptor_traj.shape[0]), 20)
            if idx.size > 0:
                ax.quiver(
                    r.interceptor_traj[idx, 0],
                    r.interceptor_traj[idx, 1],
                    20.0 * np.cos(r.headings[idx]),
                    20.0 * np.sin(r.headings[idx]),
                    angles="xy", scale_units="xy", scale=1.0, width=0.002, color="tab:red", alpha=0.6,
                )
    ax.set_title("Failures")

    # Panel 3: success speed (steps to intercept)
    ax = axes[1, 0]
    _draw_arena(ax)
    if succ:
        steps = np.array([r.steps for r in succ], dtype=float)
        smin, smax = float(np.min(steps)), float(np.max(steps))
        for r in succ:
            if smax > smin:
                t = (r.steps - smin) / (smax - smin)
            else:
                t = 0.5
            color = plt.get_cmap("Greens")(0.3 + 0.7 * (1.0 - t))
            ax.plot(r.interceptor_traj[:, 0], r.interceptor_traj[:, 1], color=color, alpha=0.7, linewidth=1.2)
    ax.set_title("Successes coloured by steps-to-intercept")

    # Panel 4: failure closeness
    ax = axes[1, 1]
    _draw_arena(ax)
    if fail:
        fd = np.array([r.final_distance for r in fail], dtype=float)
        fmin, fmax = float(np.min(fd)), float(np.max(fd))
        for r in fail:
            if fmax > fmin:
                t = (r.final_distance - fmin) / (fmax - fmin)
            else:
                t = 0.5
            color = plt.get_cmap("Oranges")(0.3 + 0.7 * (1.0 - t))
            ax.plot(r.interceptor_traj[:, 0], r.interceptor_traj[:, 1], color=color, alpha=0.7, linewidth=1.2)
    ax.set_title("Failures coloured by final distance")

    for ax in axes.flat:
        ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _find_compare_model(current_model: Path) -> Path | None:
    """Try to find a noise-on/off comparison model from registry metadata."""
    registry_path = ROOT_DIR / "models" / "registry.json"
    if not registry_path.exists():
        return None

    try:
        entries = json.loads(registry_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    # Heuristic: prefer another Dubins model with VecNormalize and highest intercept rate.
    candidates = []
    for e in entries:
        fname = str(e.get("filename", ""))
        if not fname or fname == current_model.name:
            continue
        if bool(e.get("dubins", False)) != bool("dubins" in current_model.name):
            continue
        if e.get("vecnormalize") is not True:
            continue

        fpath = ROOT_DIR / "models" / fname
        if fpath.exists():
            candidates.append((float(e.get("final_intercept_rate", 0.0)), fpath))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _summary_json(
    model_path: Path,
    vecnorm_path: Path | None,
    policy_type: str,
    records: list[EpisodeRecord],
    forced_stage: int | None,
    by_mode: dict[str, dict[str, float | int]],
    heading_stats: dict[str, float] | None,
    action_stats: dict[str, float],
    noise_stats: dict[str, list[float]],
    stage_transfer: dict[str, float] | None,
) -> dict[str, Any]:
    """Build summary dict in required schema."""
    intercepts = np.array([r.intercept for r in records], dtype=bool)
    rewards = np.array([r.total_reward for r in records], dtype=float)
    fail_final = np.array([r.final_distance for r in records if not r.intercept], dtype=float)
    closing_success = np.array(
        [r.closing_velocity_at_intercept for r in records if r.intercept],
        dtype=float,
    )

    succ_steps = np.array([r.steps for r in records if r.intercept], dtype=float)
    pct_within_20 = float(100.0 * np.mean(fail_final < 20.0)) if fail_final.size else 0.0

    summary = {
        "model": model_path.name,
        "vecnorm": str(vecnorm_path) if vecnorm_path else None,
        "policy_type": policy_type,
        "dubins_enabled": bool(DUBINS_ENABLED),
        "n_episodes": int(len(records)),
        "curriculum_stage_forced": forced_stage,
        "overall": {
            "intercept_rate": float(np.mean(intercepts)) if intercepts.size else 0.0,
            "mean_reward": float(np.mean(rewards)) if rewards.size else 0.0,
            "std_reward": float(np.std(rewards)) if rewards.size else 0.0,
            "mean_steps_to_intercept": float(np.mean(succ_steps)) if succ_steps.size else 0.0,
            "mean_closing_velocity_at_intercept": float(np.mean(closing_success)) if closing_success.size else 0.0,
            "mean_final_distance_failures": float(np.mean(fail_final)) if fail_final.size else float("nan"),
            "pct_within_20m_of_intercept": float(pct_within_20),
        },
        "by_mode": {
            mode: {
                "intercept_rate": float(stats.get("intercept_rate", 0.0)),
                "mean_final_dist": float(stats.get("mean_final_dist", np.nan)),
                "n": int(stats.get("n", 0)),
            }
            for mode, stats in by_mode.items()
        },
        "heading_stats": heading_stats if DUBINS_ENABLED else None,
        "action_stats": action_stats,
        "noise_sweep": noise_stats,
        "stage_transfer": stage_transfer if DUBINS_ENABLED else None,
    }
    return summary


def _print_console_summary(summary: dict[str, Any], output_dir: Path) -> None:
    """Print end-of-run human-readable summary block."""
    overall = summary["overall"]
    by_mode = summary["by_mode"]
    heading = summary.get("heading_stats")
    transfer = summary.get("stage_transfer")
    noise = summary.get("noise_sweep", {})

    print("═" * 59)
    print(f" Full Evaluation Report — {summary['model'].replace('.zip', '')}")
    print("═" * 59)
    print(f" Overall intercept rate : {100.0 * overall['intercept_rate']:.1f}%  (N={summary['n_episodes']} episodes)")
    print(f" Mean reward            : {overall['mean_reward']:.1f} ± {overall['std_reward']:.1f}")
    print(f" Mean steps (intercept) : {overall['mean_steps_to_intercept']:.1f}")
    print(f" Mean closing vel (hit) : {overall['mean_closing_velocity_at_intercept']:.2f} m/s")
    print()
    print(" By intruder mode:")
    for mode, stats in by_mode.items():
        hits = int(round(stats["intercept_rate"] * stats["n"]))
        print(f"   {_nice_mode_name(mode):<16}: {100.0 * stats['intercept_rate']:.1f}%  ({hits}/{stats['n']})")
    print()

    if heading is not None:
        print(" Heading alignment (Dubins):")
        print(f"   Mean error          : {heading['mean_heading_error_deg']:.1f}°")
        print(f"   Within gate angle   : {heading['pct_steps_within_gate']:.1f}% of steps")
        print(f"   Successes mean err  : {heading['mean_error_successes_deg']:.1f}°")
        print(f"   Failures mean err   : {heading['mean_error_failures_deg']:.1f}°")
        print()

    if transfer is not None:
        print(" Stage transfer:")
        print(f"   Stage 1 (stationary) : {100.0 * transfer['stage_1_rate']:.1f}%")
        print(f"   Stage 2 (5 m/s)      : {100.0 * transfer['stage_2_rate']:.1f}%")
        print(f"   Stage 3 (14 m/s)     : {100.0 * transfer['stage_3_rate']:.1f}%")
        print()

    sigmas = noise.get("sigmas", [])
    rates = noise.get("intercept_rates", [])
    if sigmas and rates:
        print(" Noise robustness:")
        for sigma, rate in zip(sigmas, rates):
            if sigma in (0.0, 5.0, 20.0):
                print(f"   σ={sigma:.0f}m  → {100.0 * rate:.1f}%")
        print()

    print(
        f" Close misses (failed, final dist < 20m): "
        f"{overall['pct_within_20m_of_intercept']:.1f}% of failures"
    )
    print()
    print(f" Plots saved to: {output_dir}/")
    print("═" * 59)


def main() -> None:
    """Entry point: collect episodes, generate all figures, write summary."""
    parser = argparse.ArgumentParser(description="Generate full SwarmBrain evaluation diagnostics")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip file")
    parser.add_argument("--stage", type=int, default=None, choices=[1, 2, 3], help="Force Dubins curriculum stage")
    parser.add_argument("--episodes", type=int, default=200, help="Number of evaluation episodes")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_dir = RESULTS_DIR / "paper_figures" / model_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    registry_path = ROOT_DIR / "models" / "registry.json"

    env = InterceptEnv()
    if args.stage is not None:
        env._total_steps = _stage_offsets()[args.stage]

    model, vec_env, policy_type, _used_vecnorm, vecnorm_path = load_model_with_vecnorm(
        str(model_path),
        env,
        registry_path,
    )

    records = _collect_episodes(
        model=model,
        vec_env=vec_env,
        n_episodes=int(args.episodes),
        seed_offset=0,
        label="base dataset",
    )

    print("[full_eval_report] Generating plot 01")
    _trajectory_grid(records, output_dir / "01_trajectory_grid.png")
    print("[full_eval_report] Generating plot 02")
    _trajectory_overlay(records, output_dir / "02_trajectory_overlay.png")
    print("[full_eval_report] Generating plot 03")
    _trajectory_evolution_gif(model_path, args.stage, output_dir / "03_trajectory_evolution.gif")

    print("[full_eval_report] Generating plot 04")
    heading_stats = _heading_vs_bearing(records, output_dir / "04_heading_vs_bearing.png")
    print("[full_eval_report] Generating plot 05")
    _reward_components_plot(records, output_dir / "05_reward_components.png")
    print("[full_eval_report] Generating plot 06")
    _distance_over_time(records, output_dir / "06_distance_over_time.png")
    print("[full_eval_report] Generating plot 07")
    by_mode = _intercept_rate_by_mode(records, output_dir / "07_intercept_rate_by_mode.png")
    print("[full_eval_report] Generating plot 08")
    _close_fail_pct = _final_distance_hist(records, output_dir / "08_final_distance_histogram.png")
    print("[full_eval_report] Generating plot 09")
    action_stats = _action_distribution(records, output_dir / "09_action_distribution.png")

    compare_model_path = _find_compare_model(model_path)
    compare_model = None
    compare_vec_env = None
    if compare_model_path is not None:
        cmp_env = InterceptEnv()
        if args.stage is not None:
            cmp_env._total_steps = _stage_offsets()[args.stage]
        compare_model, compare_vec_env, _cp, _cu, _cv = load_model_with_vecnorm(
            str(compare_model_path),
            cmp_env,
            registry_path,
        )

    previous_summary_path = output_dir / "summary_stats.json"
    reuse_shared = (
        args.stage is not None
        and args.stage != 1
        and previous_summary_path.exists()
        and (output_dir / "10_noise_sweep.png").exists()
        and (output_dir / "11_stage_transfer.png").exists()
    )

    if reuse_shared:
        print("[full_eval_report] Reusing existing noise_sweep and stage_transfer outputs")
        with open(previous_summary_path, "r", encoding="utf-8") as f:
            previous_summary = json.load(f)
        noise_stats = previous_summary.get("noise_sweep", {"sigmas": [], "intercept_rates": []})
        stage_transfer = previous_summary.get("stage_transfer")
    else:
        noise_stats = _noise_sweep(
            model=model,
            vec_env=vec_env,
            out_path=output_dir / "10_noise_sweep.png",
            compare_model=compare_model,
            compare_vec_env=compare_vec_env,
        )

        def make_stage_env(stage: int) -> InterceptEnv:
            e = InterceptEnv()
            e._total_steps = _stage_offsets()[stage]
            return e

        stage_transfer = _stage_transfer(
            model_path=model_path,
            stage_env_factory=make_stage_env,
            out_path=output_dir / "11_stage_transfer.png",
        )

    print("[full_eval_report] Generating plot 12")
    _success_failure_overlay(records, output_dir / "12_success_vs_failure.png")

    summary = _summary_json(
        model_path=model_path,
        vecnorm_path=vecnorm_path,
        policy_type=policy_type,
        records=records,
        forced_stage=args.stage,
        by_mode=by_mode,
        heading_stats=heading_stats,
        action_stats=action_stats,
        noise_stats=noise_stats,
        stage_transfer=stage_transfer,
    )

    with open(output_dir / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _print_console_summary(summary, output_dir)

    if compare_vec_env is not None:
        compare_vec_env.close()
    vec_env.close()


if __name__ == "__main__":
    main()
