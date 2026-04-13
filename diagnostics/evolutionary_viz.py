"""Evolutionary checkpoint visualization for Dubins policy behaviour.

Replays one fixed scenario through multiple saved checkpoints and generates:
- results/paper_figures/evolutionary_overlay.gif
- results/paper_figures/evolutionary_grid.png

Run from workspace root:
    python diagnostics/evolutionary_viz.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

try:
    from sb3_contrib import RecurrentPPO
except Exception:
    RecurrentPPO = None

from config import (
    ARENA_BOUND,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    DUBINS_TOTAL_TIMESTEPS,
    INTRUDER_MAX_SPEED,
    MAX_STEPS,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
)
from env.intercept_env import InterceptEnv
from env.intruder import ConstantVelocity


@dataclass
class CheckpointReplay:
    """Replay results for one checkpoint in a fixed scenario."""

    path: Path
    label: str
    step_value: int
    intercept: bool
    intercept_step: int
    final_distance: float
    mean_heading_error: float
    interceptor_xy: np.ndarray
    intruder_xy: np.ndarray
    heading: np.ndarray
    rewards: np.ndarray
    distance: np.ndarray


def _load_model(path: Path):
    """Load PPO or RecurrentPPO model depending on checkpoint type."""
    try:
        return PPO.load(str(path))
    except Exception as ppo_exc:
        if RecurrentPPO is not None:
            try:
                return RecurrentPPO.load(str(path))
            except Exception:
                pass
        raise RuntimeError(f"Failed to load model {path.name}: {ppo_exc}")


def _append_session_log(message: str) -> None:
    """Append one DONE entry to SESSION_LOG.md."""
    session_log = ROOT_DIR / "SESSION_LOG.md"
    stamp = datetime.now().strftime("%H:%M")
    with open(session_log, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] DONE: {message}\n")


def _discover_models() -> list[Path]:
    """Discover checkpoint models in required order and print numbered list."""
    found: set[Path] = set()

    for pattern in ("ppo_dubins_v2_*.zip", "ppo_interceptor_*.zip"):
        found.update(MODELS_DIR.glob(pattern))

    known_model = ROOT_DIR / "models" / "ppo_dubins_v2_20260407_122613.zip"
    if known_model.exists():
        found.add(known_model)

    checkpoints = sorted(found, key=lambda p: p.stat().st_mtime)

    print("Discovered checkpoint models:")
    if not checkpoints:
        print("  (none)")
        return checkpoints

    for i, path in enumerate(checkpoints, start=1):
        mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  {i:>2}. {path.name}  [{mtime}]")

    return checkpoints


def _parse_step_value(path: Path, index: int, total: int) -> int:
    """Derive checkpoint step value from filename or fallback to mtime rank."""
    patterns = [
        r"rl_model_(\d+)_steps",
        r"ppo_interceptor_(\d+)\.zip",
    ]
    for pattern in patterns:
        m = re.search(pattern, path.name)
        if m:
            return int(m.group(1))

    # Fallback: monotone estimate using rank in time-sorted list.
    frac = (index + 1) / max(1, total)
    return int(frac * DUBINS_TOTAL_TIMESTEPS)


def _format_step_label(step_value: int) -> str:
    """Format step label in k-steps."""
    return f"Step {step_value // 1000}k"


def _fixed_scenario_reset(env: InterceptEnv) -> np.ndarray:
    """Force exact fixed scenario as requested."""
    env.reset(seed=42)

    interceptor_start = np.array([-200.0, 0.0], dtype=np.float64)
    intruder_start = np.array([200.0, 0.0], dtype=np.float64)

    # Force stage 3 behaviour to avoid curriculum stage-1 overrides in visualisation.
    env._total_steps = DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1
    env._last_curriculum_stage = 3

    env._state = np.array(
        [
            interceptor_start[0], interceptor_start[1], 0.0, 0.0,
            intruder_start[0], intruder_start[1], INTRUDER_MAX_SPEED, 0.0,
        ],
        dtype=np.float64,
    )
    env._step_count = 0
    env._i_trail = [tuple(interceptor_start.tolist())]
    env._e_trail = [tuple(intruder_start.tolist())]
    env._intercept_pos = None
    env._interceptor_heading = float(np.pi)  # pointing away from target initially
    env._last_mode = "constant"

    # Constant intruder, fixed heading = 0 (moving right).
    intruder = ConstantVelocity()
    intruder.reset(seed=42, pos=intruder_start.copy())
    intruder._vel = np.array([INTRUDER_MAX_SPEED, 0.0], dtype=np.float64)
    env._intruder = intruder

    env._dubins_gate_hit_steps = 0
    env._dubins_gate_total_steps = 0
    env._dubins_distance_delta_sum = 0.0

    return env._get_noisy_observation()


def _run_checkpoint(model_path: Path, label: str, step_value: int) -> CheckpointReplay:
    """Replay one checkpoint in the fixed scenario for exactly MAX_STEPS steps."""
    env = InterceptEnv()
    model = _load_model(model_path)

    obs = _fixed_scenario_reset(env)

    interceptor_xy: list[np.ndarray] = []
    intruder_xy: list[np.ndarray] = []
    headings: list[float] = []
    rewards: list[float] = []
    distances: list[float] = []
    heading_errors: list[float] = []

    intercept = False
    intercept_step = MAX_STEPS

    for k in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, _terminated, _truncated, info = env.step(action)

        i_xy = env.interceptor_pos.copy()
        e_xy = env.intruder_pos.copy()
        heading = float(env._interceptor_heading)
        bearing = float(np.arctan2(e_xy[1] - i_xy[1], e_xy[0] - i_xy[0]))
        h_err = float(np.abs((bearing - heading + np.pi) % (2.0 * np.pi) - np.pi))

        interceptor_xy.append(i_xy)
        intruder_xy.append(e_xy)
        headings.append(heading)
        rewards.append(float(reward))
        distances.append(float(info.get("distance", np.linalg.norm(e_xy - i_xy))))
        heading_errors.append(h_err)

        if bool(info.get("intercept", False)) and not intercept:
            intercept = True
            intercept_step = k + 1

    env.close()

    return CheckpointReplay(
        path=model_path,
        label=label,
        step_value=step_value,
        intercept=intercept,
        intercept_step=intercept_step,
        final_distance=float(distances[-1]),
        mean_heading_error=float(np.mean(heading_errors)) if heading_errors else 0.0,
        interceptor_xy=np.asarray(interceptor_xy),
        intruder_xy=np.asarray(intruder_xy),
        heading=np.asarray(headings),
        rewards=np.asarray(rewards),
        distance=np.asarray(distances),
    )


def _draw_boundary(ax: plt.Axes) -> None:
    """Draw dashed arena boundary square."""
    b = ARENA_BOUND
    square = np.array([[-b, -b], [b, -b], [b, b], [-b, b], [-b, -b]], dtype=float)
    ax.plot(square[:, 0], square[:, 1], linestyle="--", color="gray", linewidth=1.0)


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Convert matplotlib figure to PIL image."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    rgb = rgba[:, :, :3]
    return Image.fromarray(rgb)


def _save_overlay_png_and_gif(replays: list[CheckpointReplay], out_dir: Path) -> None:
    """Create static PNG and additive animated GIF overlay."""
    out_png = out_dir / "evolutionary_overlay.png"
    out_gif = out_dir / "evolutionary_overlay.gif"

    cmap = plt.get_cmap("Blues")

    # Static overlay
    fig, ax = plt.subplots(figsize=(10, 10))
    _draw_boundary(ax)
    ax.plot(replays[0].intruder_xy[:, 0], replays[0].intruder_xy[:, 1], color="red", linewidth=2.0)

    for i, r in enumerate(replays):
        color = cmap(0.2 + 0.75 * (i / max(1, len(replays) - 1)))
        ax.plot(r.interceptor_xy[:, 0], r.interceptor_xy[:, 1], color=color, linewidth=1.8)

        end_xy = r.interceptor_xy[-1]
        ax.text(end_xy[0], end_xy[1], _format_step_label(r.step_value), fontsize=8, color=color)

        if r.intercept:
            ix, iy = r.interceptor_xy[r.intercept_step - 1]
            ax.scatter(ix, iy, marker="*", s=130, color="gold", edgecolor="black", zorder=5)

    ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
    ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
    ax.set_aspect("equal")
    ax.set_title("Evolutionary overlay")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    # Animated additive overlay
    frames: list[Image.Image] = []
    for k in range(1, len(replays) + 1):
        fig, ax = plt.subplots(figsize=(10, 10))
        _draw_boundary(ax)
        ax.plot(replays[0].intruder_xy[:, 0], replays[0].intruder_xy[:, 1], color="red", linewidth=2.0)

        for i, r in enumerate(replays[:k]):
            color = cmap(0.2 + 0.75 * (i / max(1, len(replays) - 1)))
            ax.plot(r.interceptor_xy[:, 0], r.interceptor_xy[:, 1], color=color, linewidth=2.0)
            end_xy = r.interceptor_xy[-1]
            ax.text(end_xy[0], end_xy[1], _format_step_label(r.step_value), fontsize=8, color=color)
            if r.intercept:
                ix, iy = r.interceptor_xy[r.intercept_step - 1]
                ax.scatter(ix, iy, marker="*", s=130, color="gold", edgecolor="black", zorder=5)

        ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)
        ax.set_aspect("equal")
        ax.set_title("Evolutionary overlay")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)

        fig.tight_layout()
        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    if frames:
        # Hold final frame for 3s after additive sequence.
        durations = [800] * len(frames)
        durations[-1] = 3000
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=False,
        )


def save_evolutionary_grids(
    checkpoint_records: list[dict],
    output_dir: Path,
    models_per_grid: int = 12,
) -> list[Path]:
    """Save paginated evolutionary grid PNGs.

    Args:
        checkpoint_records: List of records with trajectory and outcome metadata.
        output_dir: Target directory for saved grid pages.
        models_per_grid: Maximum models rendered per page.

    Returns:
        List of saved PNG paths.
    """
    n_total = len(checkpoint_records)
    n_pages = max(1, (n_total + models_per_grid - 1) // models_per_grid)
    saved_paths: list[Path] = []

    for page in range(n_pages):
        start = page * models_per_grid
        end = min(start + models_per_grid, n_total)
        page_records = checkpoint_records[start:end]
        n = len(page_records)

        if n <= 4:
            n_cols, n_rows = n, 1
        elif n <= 8:
            n_cols, n_rows = 4, 2
        else:
            n_cols, n_rows = 4, 3

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4 * n_cols, 4 * n_rows),
            squeeze=False,
        )

        for idx, record in enumerate(page_records):
            row, col = divmod(idx, n_cols)
            ax = axes[row][col]

            i_traj = record["interceptor_traj"]
            e_traj = record["intruder_traj"]
            n_steps = len(i_traj)

            if n_steps > 1:
                for t in range(n_steps - 1):
                    alpha = 0.3 + 0.7 * t / n_steps
                    ax.plot(
                        i_traj[t:t + 2, 0],
                        i_traj[t:t + 2, 1],
                        color=(0.2, 0.4, 1.0),
                        alpha=alpha,
                        linewidth=1.2,
                    )
                    ax.plot(
                        e_traj[t:t + 2, 0],
                        e_traj[t:t + 2, 1],
                        color=(1.0, 0.2, 0.2),
                        alpha=alpha,
                        linewidth=1.2,
                    )

            headings = record.get("headings")
            if headings is not None and len(headings) > 0:
                for t in range(0, n_steps, 15):
                    if t < len(i_traj):
                        ax.annotate(
                            "",
                            xy=(
                                i_traj[t, 0] + 20 * np.cos(headings[t]),
                                i_traj[t, 1] + 20 * np.sin(headings[t]),
                            ),
                            xytext=(i_traj[t, 0], i_traj[t, 1]),
                            arrowprops=dict(arrowstyle="->", color="cyan", lw=0.8),
                        )

            if record["intercept"] and n_steps > 0:
                ax.scatter(*i_traj[-1], marker="*", s=200, color="gold", zorder=10)

            if n_steps > 0:
                ax.scatter(*i_traj[0], color="blue", s=40, zorder=8)
                ax.scatter(*e_traj[0], color="red", s=40, zorder=8)

            _draw_boundary(ax)

            ax.set_xlim(-ARENA_BOUND * 1.1, ARENA_BOUND * 1.1)
            ax.set_ylim(-ARENA_BOUND * 1.1, ARENA_BOUND * 1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            result = "HIT" if record["intercept"] else f"{record['final_dist']:.0f}m"
            ax.set_title(f"{record['label']} | {result}", fontsize=7, pad=2)
            for spine in ax.spines.values():
                spine.set_edgecolor("green" if record["intercept"] else "red")
                spine.set_linewidth(2)

        for idx in range(n, n_rows * n_cols):
            row, col = divmod(idx, n_cols)
            axes[row][col].set_visible(False)

        page_num = f"{page + 1:02d}"
        page_title = f"Policy Evolution - Checkpoints {start + 1}-{end} of {n_total}"
        fig.suptitle(page_title, fontsize=10, y=1.01)
        plt.tight_layout()

        suffix = f"_{page_num}" if n_pages > 1 else ""
        out_path = output_dir / f"evolutionary_grid{suffix}.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"[EvoViz] Saved grid page {page + 1}/{n_pages}: {out_path}")

    return saved_paths


def _print_summary_table(replays: list[CheckpointReplay]) -> None:
    """Print checkpoint summary table to console."""
    print("Checkpoint      | Intercept | Steps | Final Dist | Mean Heading Err")
    print("----------------|-----------|-------|------------|------------------")
    for r in replays:
        steps = r.intercept_step if r.intercept else MAX_STEPS
        print(
            f"{r.path.name[:14]:<14} | "
            f"{'YES' if r.intercept else 'NO ':<9} | "
            f"{steps:>5} | "
            f"{r.final_distance:>10.1f}m | "
            f"{r.mean_heading_error:>8.2f} rad"
        )


def main() -> None:
    """Entrypoint for evolutionary visualisation generation."""
    out_dir = RESULTS_DIR / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = _discover_models()
    if not checkpoints:
        raise FileNotFoundError("No checkpoint models discovered in models/.")

    replays: list[CheckpointReplay] = []
    for i, path in enumerate(checkpoints):
        step_value = _parse_step_value(path, i, len(checkpoints))
        label = _format_step_label(step_value)
        try:
            replays.append(_run_checkpoint(path, label=label, step_value=step_value))
        except Exception as exc:
            print(f"[evolutionary_viz] Skipping {path.name}: {exc}")

    if not replays:
        raise RuntimeError("No compatible checkpoints could be replayed.")

    _save_overlay_png_and_gif(replays, out_dir)
    checkpoint_records = []
    for replay in replays:
        checkpoint_records.append(
            {
                "label": replay.label,
                "interceptor_traj": replay.interceptor_xy,
                "intruder_traj": replay.intruder_xy,
                "headings": replay.heading,
                "intercept": replay.intercept,
                "final_dist": replay.final_distance,
                "steps": replay.intercept_step if replay.intercept else MAX_STEPS,
            }
        )
    grid_paths = save_evolutionary_grids(checkpoint_records, out_dir, models_per_grid=12)
    _print_summary_table(replays)

    print("Evolutionary Visualisation Summary")
    print("------------------------------------")
    print(f"Checkpoints found  : {len(replays)}")
    print(f"Grid pages         : {len(grid_paths)} (12 per page)")
    grid_names = ", ".join(path.name for path in grid_paths)
    print(f"Grid files         : {grid_names}")
    print(f"GIF file           : evolutionary_overlay.gif (all {len(replays)} checkpoints)")

    _append_session_log(
        "Evolutionary checkpoint visualisation generated (overlay GIF/PNG + grid PNG + summary table)"
    )


if __name__ == "__main__":
    main()
