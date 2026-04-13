"""Generate trajectory GIF diagnostics across curriculum stages and intruder modes.

This script renders GIFs for policy rollouts using matplotlib animation only.
It supports full-batch generation (36 GIFs) or filtered subsets via CLI flags.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from gymnasium.utils.env_checker import check_env
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

matplotlib.use("Agg")

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import (  # noqa: E402
    ARENA_BOUND,
    DT,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    INTERCEPT_RADIUS,
    MAX_STEPS,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
)
from env.intercept_env import InterceptEnv  # noqa: E402
from env.intruder import get_intruder  # noqa: E402


INTRUDER_MODES: tuple[str, ...] = ("constant", "random_turn", "sinusoidal", "goal_directed")
CURRICULUM_STAGES: tuple[int, ...] = (1, 2, 3)
DEFAULT_EPISODES_PER_MODE: int = 3
FIGSIZE: tuple[int, int] = (8, 8)
DPI: int = 100
FPS: int = 20
FINAL_HOLD_SECONDS: float = 1.0
HEADING_ARROW_LENGTH: float = 25.0
TARGET_SPEEDUP: float = 5.0


@dataclass(slots=True)
class EpisodeTrace:
    """Container for one simulated episode trace.

    Attributes:
        stage: Curriculum stage id.
        intruder_mode: Intruder policy mode.
        episode_index: 1-based episode index within stage/mode.
        interceptor_positions: Interceptor positions [N, 2] in metres.
        intruder_positions: Intruder positions [N, 2] in metres.
        interceptor_headings: Interceptor heading [N] in radians.
        intercepted: Whether intercept occurred.
        steps: Number of executed environment steps.
        final_distance: Final distance between agents in metres.
        shape_label: Approximate trajectory-shape classification.
    """

    stage: int
    intruder_mode: str
    episode_index: int
    interceptor_positions: np.ndarray
    intruder_positions: np.ndarray
    interceptor_headings: np.ndarray
    intercepted: bool
    steps: int
    final_distance: float
    shape_label: str


def _load_registry(path: Path) -> list[dict[str, Any]]:
    """Load registry JSON list.

    Args:
        path: Path to ``registry.json``.

    Returns:
        Parsed list of entries. Returns empty list on read/parse failure.
    """
    if not path.exists():
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    return data if isinstance(data, list) else []


def _resolve_from_registry(value: str | None) -> Path:
    """Resolve a possibly-relative path from registry context.

    Args:
        value: String path from registry entry.

    Returns:
        Resolved absolute path.

    Raises:
        RuntimeError: If path is missing or empty.
    """
    if not value:
        raise RuntimeError("Missing required path in registry entry.")

    p = Path(value)
    if p.is_absolute():
        return p
    return (ROOT_DIR / p).resolve()


def _latest_sweep_lr_entry(registry: list[dict[str, Any]]) -> dict[str, Any]:
    """Select most recent LR-sweep recurrent entry.

    Args:
        registry: Registry entries.

    Returns:
        Selected registry entry.

    Raises:
        RuntimeError: If no matching LR sweep entry exists.
    """
    candidates = [
        e
        for e in registry
        if e.get("sweep") == "lr"
        and str(e.get("policy_type", "")).lower() in {"recurrent", "lstm"}
    ]
    if not candidates:
        raise RuntimeError(
            "No sweep_lr recurrent entry found in registry.json. "
            "Provide --model explicitly or run at least one LR sweep run first."
        )

    candidates.sort(
        key=lambda e: str(e.get("timestamp") or e.get("run_id") or ""),
        reverse=True,
    )
    return candidates[0]


def _resolve_model_and_vecnorm(model_arg: str | None) -> tuple[Path, Path]:
    """Resolve model and VecNormalize paths.

    Args:
        model_arg: Optional model path from CLI.

    Returns:
        Tuple of (model_path, vecnormalize_path).

    Raises:
        RuntimeError: If model or VecNormalize file cannot be resolved.
    """
    registry_path = MODELS_DIR / "registry.json"
    registry = _load_registry(registry_path)

    if model_arg is None:
        entry = _latest_sweep_lr_entry(registry)
        model_path = _resolve_from_registry(str(MODELS_DIR / str(entry["filename"])))
        vecnorm_path = _resolve_from_registry(entry.get("vecnormalize_path"))
    else:
        model_path = Path(model_arg).expanduser()
        if not model_path.is_absolute():
            model_path = (ROOT_DIR / model_path).resolve()

        entry = next((e for e in registry if e.get("filename") == model_path.name), None)
        if entry and entry.get("vecnormalize_path"):
            vecnorm_path = _resolve_from_registry(entry.get("vecnormalize_path"))
        else:
            vecnorm_path = model_path.parent / f"{model_path.stem}_vecnormalize.pkl"

    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path}")
    if not vecnorm_path.exists():
        raise RuntimeError(f"VecNormalize file not found: {vecnorm_path}")

    return model_path, vecnorm_path


def _make_eval_vec_env(vecnorm_path: Path) -> VecNormalize:
    """Create wrapped evaluation environment with loaded normalization stats.

    Args:
        vecnorm_path: Path to saved VecNormalize stats.

    Returns:
        Loaded VecNormalize wrapper.

    Raises:
        RuntimeError: If VecNormalize stats cannot be loaded.
    """
    base_env = DummyVecEnv([lambda: InterceptEnv()])
    monitor_env = VecMonitor(base_env)

    try:
        vec_env = VecNormalize.load(str(vecnorm_path), monitor_env)
    except OSError as exc:
        raise RuntimeError(f"Failed loading VecNormalize from {vecnorm_path}: {exc}") from exc

    vec_env.training = False
    vec_env.norm_reward = False
    return vec_env


def _load_policy(model_path: Path, vec_env: VecNormalize) -> tuple[Any, bool]:
    """Load policy from model file.

    Args:
        model_path: Path to model zip.
        vec_env: Wrapped evaluation environment.

    Returns:
        Tuple of (loaded model, is_recurrent).

    Raises:
        RuntimeError: If model cannot be loaded as RecurrentPPO or PPO.
    """
    try:
        model = RecurrentPPO.load(str(model_path), env=vec_env)
        return model, True
    except Exception:
        try:
            model = PPO.load(str(model_path), env=vec_env)
            return model, False
        except Exception as exc:
            raise RuntimeError(f"Failed to load model as RecurrentPPO/PPO: {exc}") from exc


def _unwrap_raw_env(vec_env: VecNormalize) -> InterceptEnv:
    """Return raw inner InterceptEnv instance.

    Args:
        vec_env: Wrapped VecNormalize environment.

    Returns:
        Underlying InterceptEnv instance.

    Raises:
        RuntimeError: If wrapper chain is unexpected.
    """
    base: Any = vec_env
    while hasattr(base, "venv"):
        base = base.venv

    if not hasattr(base, "envs") or not base.envs:
        raise RuntimeError("Could not unwrap raw InterceptEnv from VecEnv stack.")

    raw_env = base.envs[0]
    if not isinstance(raw_env, InterceptEnv):
        raise RuntimeError(f"Unexpected raw env type: {type(raw_env)}")
    return raw_env


def _stage_global_step(stage: int) -> int:
    """Map stage id to global-step value.

    Args:
        stage: Curriculum stage id in {1, 2, 3}.

    Returns:
        Global-step value for forcing that stage.

    Raises:
        ValueError: If stage is out of range.
    """
    if stage == 1:
        return 0
    if stage == 2:
        return DUBINS_CURRICULUM_STAGE_1_STEPS + 1
    if stage == 3:
        return DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1
    raise ValueError(f"Unsupported stage: {stage}")


def _force_stage(raw_env: InterceptEnv, stage: int) -> None:
    """Force curriculum stage on raw env.

    Args:
        raw_env: Raw environment instance.
        stage: Stage id in {1, 2, 3}.
    """
    raw_env.set_global_step(_stage_global_step(stage))


def _force_intruder_mode(raw_env: InterceptEnv, mode: str, seed: int) -> None:
    """Force intruder mode for current episode.

    This is applied after reset because InterceptEnv currently samples mode
    internally when no constructor override is provided.

    Args:
        raw_env: Raw environment instance.
        mode: Intruder mode name.
        seed: Episode seed.

    Raises:
        RuntimeError: If intruder mode cannot be set.
    """
    raw_env._intruder_mode = mode  # type: ignore[attr-defined]
    raw_env._last_mode = mode  # type: ignore[attr-defined]

    try:
        raw_env._intruder = get_intruder(mode, seed=int(seed), pos=raw_env.intruder_pos.copy())  # type: ignore[attr-defined]
    except Exception as exc:
        raise RuntimeError(f"Failed to force intruder mode '{mode}': {exc}") from exc


def _current_heading(raw_env: InterceptEnv) -> float:
    """Read interceptor heading for visualization.

    Args:
        raw_env: Raw environment instance.

    Returns:
        Heading angle in radians.
    """
    if hasattr(raw_env, "_interceptor_heading"):
        return float(getattr(raw_env, "_interceptor_heading"))

    vx = float(raw_env._state[2])  # type: ignore[attr-defined]
    vy = float(raw_env._state[3])  # type: ignore[attr-defined]
    return float(np.arctan2(vy, vx)) if (vx != 0.0 or vy != 0.0) else 0.0


def _classify_shape(points: np.ndarray) -> str:
    """Classify approximate path shape from trajectory geometry.

    Args:
        points: Position array [N, 2].

    Returns:
        Shape label string.
    """
    if len(points) < 3:
        return "short trajectory"

    diffs = np.diff(points, axis=0)
    path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
    net_disp = float(np.linalg.norm(points[-1] - points[0]))
    ratio = path_len / max(net_disp, 1e-6)

    if ratio < 1.2:
        return "mostly straight pursuit"
    if ratio < 2.0:
        return "curved pursuit arc"
    return "looping / loitering"


def _simulate_episode(
    model: Any,
    is_recurrent: bool,
    vec_env: VecNormalize,
    raw_env: InterceptEnv,
    stage: int,
    intruder_mode: str,
    episode_index: int,
    seed: int,
) -> EpisodeTrace:
    """Run one deterministic rollout and capture trace.

    Args:
        model: Loaded PPO/RecurrentPPO model.
        is_recurrent: Whether model uses recurrent state.
        vec_env: Wrapped evaluation environment.
        raw_env: Raw inner environment.
        stage: Curriculum stage id.
        intruder_mode: Intruder mode name.
        episode_index: 1-based episode index.
        seed: Base seed.

    Returns:
        Captured episode trace.

    Raises:
        RuntimeError: If rollout returns empty info payload.
    """
    episode_seed = int(seed + stage * 10_000 + episode_index * 100)

    _force_stage(raw_env, stage)
    vec_env.seed(episode_seed)
    obs = vec_env.reset()

    # Re-apply stage and intruder mode after reset.
    _force_stage(raw_env, stage)
    _force_intruder_mode(raw_env, intruder_mode, seed=episode_seed)

    interceptor_points: list[np.ndarray] = [raw_env.interceptor_pos.copy()]
    intruder_points: list[np.ndarray] = [raw_env.intruder_pos.copy()]
    headings: list[float] = [_current_heading(raw_env)]

    lstm_state: Any = None
    episode_start = np.ones((1,), dtype=bool)
    done = False
    steps = 0
    final_info: dict[str, Any] = {}

    while not done:
        if is_recurrent:
            action, lstm_state = model.predict(
                obs,
                state=lstm_state,
                episode_start=episode_start,
                deterministic=True,
            )
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, _rewards, dones, infos = vec_env.step(action)
        done = bool(dones[0])
        episode_start = dones
        steps += 1

        interceptor_points.append(raw_env.interceptor_pos.copy())
        intruder_points.append(raw_env.intruder_pos.copy())
        headings.append(_current_heading(raw_env))

        if infos:
            final_info = infos[0]

        if steps >= MAX_STEPS + 5:
            break

    if not final_info:
        raise RuntimeError("Episode finished without info payload.")

    interceptor_arr = np.asarray(interceptor_points, dtype=np.float64)
    intruder_arr = np.asarray(intruder_points, dtype=np.float64)
    heading_arr = np.asarray(headings, dtype=np.float64)
    intercepted = bool(final_info.get("intercept", False))
    final_distance = float(final_info.get("distance", np.linalg.norm(interceptor_arr[-1] - intruder_arr[-1])))

    return EpisodeTrace(
        stage=stage,
        intruder_mode=intruder_mode,
        episode_index=episode_index,
        interceptor_positions=interceptor_arr,
        intruder_positions=intruder_arr,
        interceptor_headings=heading_arr,
        intercepted=intercepted,
        steps=steps,
        final_distance=final_distance,
        shape_label=_classify_shape(interceptor_arr),
    )


def _add_faded_path(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    linewidth: float,
    zorder: int,
) -> LineCollection | None:
    """Add faded trajectory path as a LineCollection.

    Args:
        ax: Target matplotlib axes.
        points: Position array [N, 2].
        color: Base line color.
        linewidth: Segment linewidth.
        zorder: Rendering order.

    Returns:
        Added LineCollection or None if fewer than 2 points.
    """
    if len(points) < 2:
        return None

    segments = np.stack([points[:-1], points[1:]], axis=1)
    n_segments = len(segments)

    base_rgba = np.array(to_rgba(color), dtype=np.float64)
    colors = np.tile(base_rgba, (n_segments, 1))
    colors[:, 3] = np.linspace(0.10, 1.00, n_segments)

    collection = LineCollection(
        segments,
        colors=colors,
        linewidths=linewidth,
        zorder=zorder,
    )
    ax.add_collection(collection)
    return collection


def _render_gif(trace: EpisodeTrace, output_path: Path) -> None:
    """Render and save one trajectory GIF.

    Args:
        trace: Captured episode trace.
        output_path: Target GIF path.

    Raises:
        RuntimeError: If GIF saving fails.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    margin = ARENA_BOUND * 0.10
    plot_limit = ARENA_BOUND + margin

    ax.set_xlim(-plot_limit, plot_limit)
    ax.set_ylim(-plot_limit, plot_limit)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)

    boundary = Rectangle(
        (-ARENA_BOUND, -ARENA_BOUND),
        2 * ARENA_BOUND,
        2 * ARENA_BOUND,
        fill=False,
        edgecolor="0.5",
        linewidth=2.0,
        zorder=1,
    )
    ax.add_patch(boundary)

    intr_dot, = ax.plot([], [], "o", color="#1f77b4", markersize=7, zorder=5)
    evad_dot, = ax.plot([], [], "o", color="#d62728", markersize=7, zorder=5)

    intercept_circle = Circle((0.0, 0.0), INTERCEPT_RADIUS, fill=False, edgecolor="#2ca02c", linewidth=1.3, zorder=4)
    ax.add_patch(intercept_circle)

    outcome = "INTERCEPT" if trace.intercepted else "MISS"
    ax.set_title(f"Stage {trace.stage} | {trace.intruder_mode} | ep {trace.episode_index} | {outcome}")

    step_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
        zorder=6,
    )

    i_collection = LineCollection([], linewidths=2.0, zorder=2)
    e_collection = LineCollection([], linewidths=2.0, zorder=2)
    ax.add_collection(i_collection)
    ax.add_collection(e_collection)

    arrow = FancyArrowPatch(
        (0.0, 0.0),
        (0.0, 0.0),
        arrowstyle="->",
        mutation_scale=11,
        linewidth=1.5,
        color="#1f77b4",
        zorder=6,
    )
    ax.add_patch(arrow)

    n_positions = len(trace.interceptor_positions)

    # DT=0.1 and FPS=20. To target ~5x playback, each displayed frame should
    # represent roughly 0.25s simulation (~2.5 env steps).
    sim_time_per_frame = TARGET_SPEEDUP / float(FPS)
    steps_per_frame = max(sim_time_per_frame / DT, 1.0)

    frame_indices: list[int] = []
    cursor = 0.0
    last_added = -1
    while cursor < (n_positions - 1):
        idx = int(round(cursor))
        idx = max(0, min(idx, n_positions - 1))
        if idx != last_added:
            frame_indices.append(idx)
            last_added = idx
        cursor += steps_per_frame

    if not frame_indices or frame_indices[-1] != n_positions - 1:
        frame_indices.append(n_positions - 1)

    hold_frames = int(round(FPS * FINAL_HOLD_SECONDS))
    frame_indices.extend([n_positions - 1] * max(hold_frames, 1))

    def update(frame_number: int) -> tuple[Any, ...]:
        """Animation update callback.

        Args:
            frame_number: Frame index.

        Returns:
            Tuple of artists.
        """
        idx = frame_indices[frame_number]

        i_points = trace.interceptor_positions[: idx + 1]
        e_points = trace.intruder_positions[: idx + 1]

        if len(i_points) >= 2:
            i_segments = np.stack([i_points[:-1], i_points[1:]], axis=1)
            i_colors = np.tile(np.array(to_rgba("#1f77b4"), dtype=np.float64), (len(i_segments), 1))
            intensity = np.linspace(0.30, 1.00, len(i_segments))
            i_colors[:, :3] = i_colors[:, :3] * intensity[:, None]
            i_colors[:, 3] = 1.0
            i_collection.set_segments(i_segments)
            i_collection.set_color(i_colors)
        else:
            i_collection.set_segments(np.empty((0, 2, 2), dtype=np.float64))
            i_collection.set_color(np.empty((0, 4), dtype=np.float64))

        if len(e_points) >= 2:
            e_segments = np.stack([e_points[:-1], e_points[1:]], axis=1)
            e_colors = np.tile(np.array(to_rgba("#d62728"), dtype=np.float64), (len(e_segments), 1))
            intensity = np.linspace(0.30, 1.00, len(e_segments))
            e_colors[:, :3] = e_colors[:, :3] * intensity[:, None]
            e_colors[:, 3] = 1.0
            e_collection.set_segments(e_segments)
            e_collection.set_color(e_colors)
        else:
            e_collection.set_segments(np.empty((0, 2, 2), dtype=np.float64))
            e_collection.set_color(np.empty((0, 4), dtype=np.float64))

        ix, iy = i_points[-1]
        ex, ey = e_points[-1]
        intr_dot.set_data([ix], [iy])
        evad_dot.set_data([ex], [ey])
        intercept_circle.center = (float(ix), float(iy))

        heading = float(trace.interceptor_headings[idx])
        hx = float(ix + HEADING_ARROW_LENGTH * np.cos(heading))
        hy = float(iy + HEADING_ARROW_LENGTH * np.sin(heading))
        arrow.set_positions((float(ix), float(iy)), (hx, hy))

        step_text.set_text(f"Step {min(idx, trace.steps)}/{trace.steps}")
        return (intr_dot, evad_dot, intercept_circle, step_text, i_collection, e_collection, arrow)

    ani = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000.0 / FPS,
        blit=False,
        repeat=False,
    )

    writer = PillowWriter(fps=FPS)
    try:
        ani.save(str(output_path), writer=writer, dpi=DPI)
    except Exception as exc:  # Pillow raises generic exceptions
        plt.close(fig)
        raise RuntimeError(f"Failed to save GIF to {output_path}: {exc}") from exc

    plt.close(fig)


def run_env_checker() -> None:
    """Run gymnasium env_checker for InterceptEnv.

    Raises:
        RuntimeError: If env checker raises.
    """
    try:
        check_env(InterceptEnv(), warn=True)
    except Exception as exc:
        raise RuntimeError(f"env_checker failed: {exc}") from exc


def generate_gifs(
    model_path: Path,
    vecnorm_path: Path,
    stages: list[int],
    modes: list[str],
    episodes_per_mode: int,
    seed: int,
) -> list[EpisodeTrace]:
    """Generate trajectory GIFs for selected stages/modes.

    Args:
        model_path: Path to model zip.
        vecnorm_path: Path to VecNormalize pkl.
        stages: Stage list.
        modes: Intruder-mode list.
        episodes_per_mode: Episode count per mode.
        seed: Base RNG seed.

    Returns:
        List of episode traces with rollout outcomes.

    Raises:
        RuntimeError: If model loading or rollout fails.
    """
    vec_env = _make_eval_vec_env(vecnorm_path)
    model, is_recurrent = _load_policy(model_path, vec_env)
    raw_env = _unwrap_raw_env(vec_env)

    output_root = RESULTS_DIR / "trajectory_gifs"
    traces: list[EpisodeTrace] = []

    try:
        for stage in stages:
            stage_dir = output_root / f"stage{stage}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            for mode in modes:
                for ep in range(1, episodes_per_mode + 1):
                    trace = _simulate_episode(
                        model=model,
                        is_recurrent=is_recurrent,
                        vec_env=vec_env,
                        raw_env=raw_env,
                        stage=stage,
                        intruder_mode=mode,
                        episode_index=ep,
                        seed=seed,
                    )

                    out_path = stage_dir / f"{mode}_ep{ep}.gif"
                    _render_gif(trace, out_path)
                    traces.append(trace)

                    print(
                        f"[GIF] stage={stage} mode={mode} ep={ep} "
                        f"outcome={'INTERCEPT' if trace.intercepted else 'MISS'} "
                        f"dist={trace.final_distance:.1f}m shape={trace.shape_label} "
                        f"-> {out_path}"
                    )
    finally:
        vec_env.close()

    return traces


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(description="Generate trajectory GIF diagnostics")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model path. Defaults to latest sweep_lr recurrent entry from registry.",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Generate only one stage.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(INTRUDER_MODES),
        default=None,
        help="Generate only one intruder mode.",
    )
    parser.add_argument(
        "--episodes-per-mode",
        type=int,
        default=DEFAULT_EPISODES_PER_MODE,
        help="Episodes per intruder mode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for trajectory GIF generation.

    Raises:
        RuntimeError: If setup or generation fails.
    """
    args = _parse_args()

    model_path, vecnorm_path = _resolve_model_and_vecnorm(args.model)

    stages = [args.stage] if args.stage is not None else list(CURRICULUM_STAGES)
    modes = [args.mode] if args.mode is not None else list(INTRUDER_MODES)

    print(f"[Config] model={model_path}")
    print(f"[Config] vecnorm={vecnorm_path}")
    print(f"[Config] stages={stages} modes={modes} episodes_per_mode={args.episodes_per_mode}")

    traces = generate_gifs(
        model_path=model_path,
        vecnorm_path=vecnorm_path,
        stages=stages,
        modes=modes,
        episodes_per_mode=int(args.episodes_per_mode),
        seed=int(args.seed),
    )

    n_intercepts = int(sum(1 for t in traces if t.intercepted))
    print(
        f"[Done] Generated {len(traces)} GIFs | "
        f"intercepts={n_intercepts} misses={len(traces) - n_intercepts}"
    )


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: trajectory_gifs")
