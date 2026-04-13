"""Generate publication-ready paper figures for SwarmBrain.

This module rebuilds the paper figures from scratch using a consistent style and
live environment telemetry. It targets the final Dubins v5 LSTM model by
default and saves outputs under RESULTS_DIR / "paper_figures".
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    ARENA_BOUND,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    INTERCEPT_RADIUS,
    LOGS_DIR,
    MODELS_DIR,
    REL_POS_NORM,
    RESULTS_DIR,
)
from env.intercept_env import InterceptEnv
from evaluation.evaluate import load_model_with_vecnorm

try:
    from scipy.stats import gaussian_kde

    SCIPY_AVAILABLE = True
except Exception:
    gaussian_kde = None
    SCIPY_AVAILABLE = False


FIGURE_OUTPUT_NAMES: dict[str, str] = {
    "fig1": "fig_training_curves.png",
    "fig2": "fig_architecture_comparison.png",
    "fig3": "fig_curriculum_transfer.png",
    "fig4": "fig_mode_stage3.png",
    "fig5": "fig_noise_robustness.png",
    "fig6": "fig_trajectory_showcase.png",
    "fig7": "fig_reward_components.png",
    "fig8": "fig_min_distance_distribution.png",
}

DEFAULT_MODEL_FILENAME = "ppo_dubins_v5_lstm_20260412_130742.zip"
DEFAULT_MLP_FILENAME = "ppo_dubins_v5_mlp_20260408_144620.zip"
LSTM_BASELINE_CANDIDATES = [
    "sweep_combined_1e-04_20260409_152800.zip",
    "sweep_lr_1e-04_20260409_092057.zip",
]

TRAINING_MAX_TIMESTEP = 2_000_000
TRAINING_SMOOTH_WINDOW = 20
TARGET_INTERCEPT_RATE = 0.70
STAGE_MARKERS = [300_000, 1_000_000]

FIG2_EPISODES = 100
FIG4_EPISODES_PER_MODE = 100
FIG5_EPISODES_PER_SIGMA = 50
FIG8_EPISODES = 200

SIGMA_LEVELS = [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0]
CLOSE_MISS_DISTANCE_M = 20.0
MAX_MODE_SEARCH_EPISODES = 6000
MAX_TRAJECTORY_SEARCH_EPISODES = 2000

MODE_ORDER = ["constant", "random_turn", "sinusoidal", "bearing_escape"]
MODE_LABELS = {
    "constant": "Constant",
    "random_turn": "Random Turn",
    "sinusoidal": "Sinusoidal",
    "bearing_escape": "Goal Directed",
}

TRACKED_REWARD_COMPONENTS = ["r_progress", "r_time", "r_boundary_soft", "r_intercept"]


@dataclass
class RolloutRecord:
    """Trajectory and reward traces for one evaluation episode.

    Args:
        mode: Intruder mode identifier.
        intercept: Whether episode ended with intercept.
        steps: Number of steps executed.
        total_reward: Sum of per-step rewards.
        final_distance: Terminal interceptor-intruder distance in meters.
        min_distance: Minimum distance achieved during episode in meters.
        interceptor_traj: Interceptor trajectory array with shape (T, 2).
        intruder_traj: Intruder trajectory array with shape (T, 2).
        rewards: Per-step reward array.
        reward_components: Per-step reward component arrays.
    """

    mode: str
    intercept: bool
    steps: int
    total_reward: float
    final_distance: float
    min_distance: float
    interceptor_traj: np.ndarray
    intruder_traj: np.ndarray
    rewards: np.ndarray
    reward_components: dict[str, np.ndarray]


def configure_paper_style() -> None:
    """Configure a consistent publication plotting style.

    Returns:
        None.
    """
    try:
        plt.style.use("seaborn-v0_8-paper")
    except Exception:
        pass

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 220,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def ensure_output_dir() -> Path:
    """Create and return the paper-figure output directory.

    Returns:
        Output directory path.
    """
    out_dir = RESULTS_DIR / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def normalize_mode(mode: str) -> str:
    """Normalize mode aliases used across diagnostics scripts.

    Args:
        mode: Raw mode string from environment info.

    Returns:
        Canonical mode string.
    """
    aliases = {
        "goal_directed": "bearing_escape",
        "bearing_escape": "bearing_escape",
    }
    return aliases.get(mode, mode)


def ci95_binomial(rate: float, n: int) -> float:
    """Compute normal-approximation 95% CI half-width for a Bernoulli rate.

    Args:
        rate: Empirical success rate in [0, 1].
        n: Sample count.

    Returns:
        Half-width of the 95% confidence interval.
    """
    if n <= 0:
        return 0.0
    return 1.96 * float(np.sqrt(max(rate * (1.0 - rate), 0.0) / n))


def load_registry(registry_path: Path) -> list[dict[str, Any]]:
    """Load model registry JSON entries.

    Args:
        registry_path: Path to registry.json.

    Returns:
        List of registry entries. Empty list on error.
    """
    if not registry_path.exists():
        return []

    try:
        with registry_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[paper_figures] Failed to load registry: {exc}")
        return []

    if isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    return []


def resolve_model_path(filename: str) -> Path:
    """Resolve model filename to an existing path under MODELS_DIR.

    Args:
        filename: Model zip filename.

    Returns:
        Absolute model path.

    Raises:
        FileNotFoundError: If the model file cannot be found.
    """
    direct = MODELS_DIR / filename
    if direct.exists():
        return direct

    matches = list(MODELS_DIR.rglob(filename))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Model file not found: {filename}")


def choose_lstm_baseline_filename() -> tuple[str, str]:
    """Pick the best available non-v5 LSTM baseline model.

    Returns:
        Tuple of (filename, note).
    """
    for candidate in LSTM_BASELINE_CANDIDATES:
        try:
            resolve_model_path(candidate)
            return candidate, "LSTM baseline (pre-v5 sweep)"
        except FileNotFoundError:
            continue
    return DEFAULT_MODEL_FILENAME, "Fallback baseline unavailable; reused final model"


def force_stage(raw_env: InterceptEnv, stage: int | None) -> None:
    """Force curriculum stage via global-step offset.

    Args:
        raw_env: Unwrapped intercept environment.
        stage: Stage id in {1,2,3} or None.

    Returns:
        None.
    """
    if stage is None:
        return

    offsets = {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }
    raw_env._total_steps = int(offsets[int(stage)])


def load_eval_stack(
    model_path: Path,
    stage: int | None,
    registry_path: Path,
) -> tuple[Any, Any, InterceptEnv]:
    """Load model and vec environment with VecNormalize state.

    Args:
        model_path: Path to model zip file.
        stage: Forced curriculum stage.
        registry_path: Path to registry.json.

    Returns:
        Tuple of (model, vec_env, raw_env).
    """
    raw_env = InterceptEnv()
    force_stage(raw_env, stage)
    model, vec_env, _policy_type, _used_vecnorm, _vec_path = load_model_with_vecnorm(
        str(model_path),
        raw_env,
        registry_path,
    )
    return model, vec_env, raw_env


def apply_extra_obs_noise(obs: np.ndarray, sigma_m: float) -> np.ndarray:
    """Inject additional positional test noise into normalized observation.

    Args:
        obs: Batched observation array.
        sigma_m: Noise standard deviation in meters.

    Returns:
        Noisy observation clipped to [-1, 1].
    """
    if sigma_m <= 0.0:
        return obs

    noisy = obs.copy()
    rel_scale = REL_POS_NORM if REL_POS_NORM > 0.0 else 2.0 * ARENA_BOUND
    noisy[:, 0:2] += np.random.normal(0.0, sigma_m / rel_scale, size=(obs.shape[0], 2)).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0)


def run_episode_record(
    model: Any,
    vec_env: Any,
    raw_env: InterceptEnv,
    stage: int | None,
    seed: int,
    extra_noise_sigma: float = 0.0,
) -> RolloutRecord:
    """Run one deterministic episode and return full traces.

    Args:
        model: Loaded PPO/RecurrentPPO model.
        vec_env: Wrapped vectorized environment.
        raw_env: Unwrapped InterceptEnv.
        stage: Forced curriculum stage.
        seed: Episode seed.
        extra_noise_sigma: Additional test-time observation noise (meters).

    Returns:
        Episode rollout record with trajectories and reward components.
    """
    force_stage(raw_env, stage)
    vec_env.seed(seed)
    obs = vec_env.reset()

    mode = normalize_mode(str(getattr(raw_env, "last_mode", "unknown")))

    interceptor_traj = [raw_env.interceptor_pos.copy()]
    intruder_traj = [raw_env.intruder_pos.copy()]
    rewards: list[float] = []
    reward_components: dict[str, list[float]] = {k: [] for k in TRACKED_REWARD_COMPONENTS}

    total_reward = 0.0
    done = False
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)

    while not done:
        model_obs = apply_extra_obs_noise(obs, sigma_m=extra_noise_sigma)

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

        info = infos[0] if infos else {}
        components = info.get("reward_components", {})
        if not isinstance(components, dict):
            components = {}

        for key in TRACKED_REWARD_COMPONENTS:
            reward_components[key].append(float(components.get(key, 0.0)))

        rewards.append(reward)
        interceptor_traj.append(raw_env.interceptor_pos.copy())
        intruder_traj.append(raw_env.intruder_pos.copy())
        total_reward += reward

    info = infos[0] if infos else {}

    return RolloutRecord(
        mode=mode,
        intercept=bool(info.get("intercept", False)),
        steps=int(info.get("steps", len(rewards))),
        total_reward=float(total_reward),
        final_distance=float(info.get("distance", np.nan)),
        min_distance=float(info.get("min_distance_achieved", info.get("distance", np.nan))),
        interceptor_traj=np.asarray(interceptor_traj, dtype=float),
        intruder_traj=np.asarray(intruder_traj, dtype=float),
        rewards=np.asarray(rewards, dtype=float),
        reward_components={k: np.asarray(v, dtype=float) for k, v in reward_components.items()},
    )


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Compute simple moving average using a fixed window.

    Args:
        values: Input 1D signal.
        window: Window length.

    Returns:
        Smoothed 1D signal (valid region).
    """
    if values.size == 0:
        return values
    if window <= 1 or values.size < window:
        return values
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(values, kernel, mode="valid")


def read_training_series(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read (timestep, intercept_rate) series from CSV.

    Args:
        csv_path: Path to metrics CSV.

    Returns:
        Tuple of arrays (timesteps, intercept_rate).

    Raises:
        RuntimeError: If no valid rows can be parsed.
    """
    timesteps: list[int] = []
    rates: list[float] = []

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if "timestep" not in row or "intercept_rate" not in row:
                    continue
                try:
                    t = int(float(row["timestep"]))
                    r = float(row["intercept_rate"])
                except (TypeError, ValueError):
                    continue
                timesteps.append(t)
                rates.append(r)
    except OSError as exc:
        raise RuntimeError(f"Failed to read training CSV {csv_path}: {exc}") from exc

    if not timesteps:
        raise RuntimeError(f"No valid rows found in {csv_path}")

    x = np.asarray(timesteps, dtype=float)
    y = np.asarray(rates, dtype=float)
    mask = x <= TRAINING_MAX_TIMESTEP
    return x[mask], y[mask]


def generate_fig1_training_curves(output_dir: Path) -> dict[str, float]:
    """Generate FIG1 training convergence plot.

    Args:
        output_dir: Figure output directory.

    Returns:
        Summary statistics dictionary.
    """
    configure_paper_style()

    metrics_path = LOGS_DIR / "metrics_dubins_v5_lstm.csv"
    fallback_path = LOGS_DIR / "intercept_rate.csv"

    try:
        steps, rates = read_training_series(metrics_path)
        source_name = str(metrics_path.name)
    except RuntimeError:
        steps, rates = read_training_series(fallback_path)
        source_name = str(fallback_path.name)

    smooth = moving_average(rates, TRAINING_SMOOTH_WINDOW)
    smooth_steps = steps[TRAINING_SMOOTH_WINDOW - 1 :] if rates.size >= TRAINING_SMOOTH_WINDOW else steps

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.scatter(steps, rates * 100.0, s=14, alpha=0.15, color="#2a9d8f", label="Raw intercept rate")
    ax.plot(smooth_steps, smooth * 100.0, linewidth=2.6, color="#1d3557", label="Moving average (window=20)")

    for marker in STAGE_MARKERS:
        ax.axvline(marker, linestyle="--", linewidth=1.3, color="#6d6875")

    ax.axhline(TARGET_INTERCEPT_RATE * 100.0, linestyle=":", linewidth=1.8, color="#d62828", label="70% target")

    ax.set_title("Training Convergence to Stage-3 Intercept Policy")
    ax.set_xlabel("Environment timesteps")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_xlim(0.0, TRAINING_MAX_TIMESTEP)
    ax.set_ylim(0.0, 100.0)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig1"])
    plt.close(fig)

    return {
        "source": source_name,
        "final_intercept_rate": float(rates[-1]) if rates.size else 0.0,
        "max_intercept_rate": float(np.max(rates)) if rates.size else 0.0,
    }


def generate_fig3_curriculum_transfer(output_dir: Path) -> dict[str, float]:
    """Generate FIG3 curriculum transfer bar chart from paper claim values.

    Args:
        output_dir: Figure output directory.

    Returns:
        Stage-rate mapping.
    """
    configure_paper_style()

    stage_names = ["Stage 1", "Stage 2", "Stage 3"]
    stage_rates = np.asarray([1.00, 0.90, 0.86], dtype=float)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    bars = ax.bar(stage_names, stage_rates * 100.0, color=["#2a9d8f", "#457b9d", "#1d3557"], alpha=0.9)
    ax.axhline(TARGET_INTERCEPT_RATE * 100.0, linestyle=":", linewidth=1.8, color="#d62828", label="70% target")

    for bar, rate in zip(bars, stage_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{rate * 100.0:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Curriculum Transfer Across Dubins Stages")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_ylim(0.0, 105.0)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig3"])
    plt.close(fig)

    return {
        "stage1": float(stage_rates[0]),
        "stage2": float(stage_rates[1]),
        "stage3": float(stage_rates[2]),
    }


def evaluate_model_stage3(
    model_filename: str,
    n_episodes: int,
    registry_path: Path,
    seed_start: int,
) -> dict[str, float | int]:
    """Run stage-3 evaluation for one model.

    Args:
        model_filename: Model filename in MODELS_DIR.
        n_episodes: Episode count.
        registry_path: Path to model registry.
        seed_start: Base seed.

    Returns:
        Dictionary with rate, CI, and sample size.
    """
    model_path = resolve_model_path(model_filename)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    hits: list[float] = []
    rewards: list[float] = []

    try:
        for idx in range(n_episodes):
            record = run_episode_record(
                model=model,
                vec_env=vec_env,
                raw_env=raw_env,
                stage=3,
                seed=seed_start + idx,
                extra_noise_sigma=0.0,
            )
            hits.append(1.0 if record.intercept else 0.0)
            rewards.append(record.total_reward)
    finally:
        vec_env.close()

    rate = float(np.mean(hits)) if hits else 0.0
    return {
        "intercept_rate": rate,
        "ci95": ci95_binomial(rate, len(hits)),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "n": int(len(hits)),
    }


def write_table1_model_comparison(
    output_dir: Path,
    rows: list[tuple[str, dict[str, float | int], str]],
) -> None:
    """Write LaTeX table for architecture comparison.

    Args:
        output_dir: Figure output directory.
        rows: List of (display_name, stats_dict, note) rows.

    Returns:
        None.
    """
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Model & Intercept rate (\\%) & 95\\% CI (\\%) & N & Note \\\\",
        "\\hline",
    ]

    for name, stats, note in rows:
        rate_pct = 100.0 * float(stats["intercept_rate"])
        ci_pct = 100.0 * float(stats["ci95"])
        n = int(stats["n"])
        safe_note = note.replace("_", "\\_")
        lines.append(f"{name} & {rate_pct:.1f} & {ci_pct:.1f} & {n} & {safe_note} \\\\")

    lines.extend(["\\hline", "\\end{tabular}"])

    out_path = output_dir / "table1_model_comparison.tex"
    try:
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"[paper_figures] Failed to write table file: {exc}")


def generate_fig2_architecture_comparison(output_dir: Path, registry_path: Path) -> dict[str, Any]:
    """Generate FIG2 architecture ablation comparison.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Dictionary with model comparison stats.
    """
    configure_paper_style()

    baseline_filename, baseline_note = choose_lstm_baseline_filename()

    models_to_eval = [
        ("v5 LSTM (final)", DEFAULT_MODEL_FILENAME, "current"),
        ("v5 MLP", DEFAULT_MLP_FILENAME, "ablation"),
        ("LSTM baseline", baseline_filename, baseline_note),
    ]

    results: dict[str, dict[str, float | int]] = {}
    table_rows: list[tuple[str, dict[str, float | int], str]] = []

    for idx, (label, filename, note) in enumerate(models_to_eval):
        stats = evaluate_model_stage3(
            model_filename=filename,
            n_episodes=FIG2_EPISODES,
            registry_path=registry_path,
            seed_start=10_000 + idx * 2_000,
        )
        results[label] = stats
        table_rows.append((label, stats, note))

    write_table1_model_comparison(output_dir=output_dir, rows=table_rows)

    labels = [item[0] for item in models_to_eval]
    rates_pct = [100.0 * float(results[label]["intercept_rate"]) for label in labels]
    ci_pct = [100.0 * float(results[label]["ci95"]) for label in labels]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    bars = ax.bar(labels, rates_pct, yerr=ci_pct, capsize=6, color=["#1d3557", "#457b9d", "#2a9d8f"], alpha=0.9)
    ax.axhline(TARGET_INTERCEPT_RATE * 100.0, linestyle=":", linewidth=1.8, color="#d62828", label="70% target")

    for bar, rate, ci in zip(bars, rates_pct, ci_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            rate + ci + 1.2,
            f"{rate:.1f}% +/- {ci:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Architecture Comparison at Stage 3 (N=100 each)")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_ylim(0.0, 100.0)
    ax.legend(loc="lower right")

    if baseline_filename == DEFAULT_MODEL_FILENAME:
        ax.text(
            0.02,
            0.02,
            "Baseline caveat: pre-v5 LSTM baseline unavailable; final model reused.",
            transform=ax.transAxes,
            fontsize=8,
            color="#6d6875",
        )

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig2"])
    plt.close(fig)

    return results


def generate_fig4_mode_stage3(output_dir: Path, registry_path: Path) -> dict[str, dict[str, float | int]]:
    """Generate FIG4 per-mode stage-3 intercept rates with 95% CI bars.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Per-mode statistics dictionary.
    """
    configure_paper_style()

    model_path = resolve_model_path(DEFAULT_MODEL_FILENAME)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    mode_hits: dict[str, list[float]] = {mode: [] for mode in MODE_ORDER}
    mode_attempts: dict[str, int] = {mode: 0 for mode in MODE_ORDER}

    try:
        seed = 20_000
        for _ in range(MAX_MODE_SEARCH_EPISODES):
            record = run_episode_record(
                model=model,
                vec_env=vec_env,
                raw_env=raw_env,
                stage=3,
                seed=seed,
            )
            seed += 1

            mode = normalize_mode(record.mode)
            if mode not in mode_hits:
                continue

            mode_attempts[mode] += 1
            if len(mode_hits[mode]) < FIG4_EPISODES_PER_MODE:
                mode_hits[mode].append(1.0 if record.intercept else 0.0)

            if all(len(mode_hits[m]) >= FIG4_EPISODES_PER_MODE for m in MODE_ORDER):
                break
    finally:
        vec_env.close()

    per_mode: dict[str, dict[str, float | int]] = {}
    labels: list[str] = []
    rates: list[float] = []
    cis: list[float] = []

    for mode in MODE_ORDER:
        hits = np.asarray(mode_hits[mode], dtype=float)
        rate = float(hits.mean()) if hits.size else 0.0
        n = int(hits.size)
        ci = ci95_binomial(rate, n)

        per_mode[mode] = {
            "intercept_rate": rate,
            "ci95": ci,
            "n": n,
            "attempted": int(mode_attempts[mode]),
        }

        labels.append(MODE_LABELS[mode])
        rates.append(100.0 * rate)
        cis.append(100.0 * ci)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bars = ax.bar(labels, rates, yerr=cis, capsize=6, color=["#1d3557", "#2a9d8f", "#457b9d", "#8ecae6"], alpha=0.9)
    ax.axhline(TARGET_INTERCEPT_RATE * 100.0, linestyle=":", linewidth=1.8, color="#d62828", label="70% target")

    for bar, mode in zip(bars, MODE_ORDER):
        stats = per_mode[mode]
        txt = f"n={stats['n']}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.2, txt, ha="center", va="bottom", fontsize=9)

    ax.set_title("Stage-3 Intercept Rate by Intruder Mode")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_ylim(0.0, 100.0)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig4"])
    plt.close(fig)

    json_path = output_dir / "per_mode_stage3.json"
    try:
        json_path.write_text(json.dumps(per_mode, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[paper_figures] Failed to write per-mode JSON: {exc}")

    return per_mode


def generate_fig5_noise_robustness(output_dir: Path, registry_path: Path) -> dict[str, dict[str, float | int]]:
    """Generate FIG5 noise robustness curve with CI error bars.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Per-sigma statistics dictionary.
    """
    configure_paper_style()

    model_path = resolve_model_path(DEFAULT_MODEL_FILENAME)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    results: dict[str, dict[str, float | int]] = {}

    try:
        for sigma_idx, sigma in enumerate(SIGMA_LEVELS):
            hits: list[float] = []
            for ep_idx in range(FIG5_EPISODES_PER_SIGMA):
                seed = 30_000 + sigma_idx * 5_000 + ep_idx
                record = run_episode_record(
                    model=model,
                    vec_env=vec_env,
                    raw_env=raw_env,
                    stage=3,
                    seed=seed,
                    extra_noise_sigma=float(sigma),
                )
                hits.append(1.0 if record.intercept else 0.0)

            rate = float(np.mean(hits)) if hits else 0.0
            n = int(len(hits))
            ci = ci95_binomial(rate, n)
            results[f"{sigma:g}"] = {"intercept_rate": rate, "ci95": ci, "n": n}
    finally:
        vec_env.close()

    x = np.asarray(SIGMA_LEVELS, dtype=float)
    y = np.asarray([100.0 * results[f"{sigma:g}"]["intercept_rate"] for sigma in SIGMA_LEVELS], dtype=float)
    yerr = np.asarray([100.0 * results[f"{sigma:g}"]["ci95"] for sigma in SIGMA_LEVELS], dtype=float)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.errorbar(x, y, yerr=yerr, fmt="o-", linewidth=2.2, markersize=5.5, color="#1d3557", capsize=5)
    ax.axhline(TARGET_INTERCEPT_RATE * 100.0, linestyle=":", linewidth=1.8, color="#d62828", label="70% target")
    ax.set_title("Robustness to Additional Observation Noise")
    ax.set_xlabel("Additional test noise sigma (m)")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks(SIGMA_LEVELS)
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig5"])
    plt.close(fig)

    return results


def generate_fig6_trajectory_showcase(output_dir: Path, registry_path: Path) -> dict[str, dict[str, bool]]:
    """Generate FIG6 with one success and one failure trajectory per mode.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Availability flags for each mode/outcome cell.
    """
    configure_paper_style()

    model_path = resolve_model_path(DEFAULT_MODEL_FILENAME)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    selected: dict[str, dict[str, RolloutRecord | None]] = {
        mode: {"success": None, "failure": None} for mode in MODE_ORDER
    }

    try:
        seed = 40_000
        for _ in range(MAX_TRAJECTORY_SEARCH_EPISODES):
            record = run_episode_record(
                model=model,
                vec_env=vec_env,
                raw_env=raw_env,
                stage=3,
                seed=seed,
            )
            seed += 1

            mode = normalize_mode(record.mode)
            if mode not in selected:
                continue

            outcome = "success" if record.intercept else "failure"
            if selected[mode][outcome] is None:
                selected[mode][outcome] = record

            ready = all(selected[m]["success"] is not None and selected[m]["failure"] is not None for m in MODE_ORDER)
            if ready:
                break
    finally:
        vec_env.close()

    fig, axes = plt.subplots(2, len(MODE_ORDER), figsize=(16.0, 7.6), sharex=True, sharey=True)

    for col_idx, mode in enumerate(MODE_ORDER):
        for row_idx, outcome in enumerate(["success", "failure"]):
            ax = axes[row_idx, col_idx]
            record = selected[mode][outcome]
            if record is None:
                ax.text(0.5, 0.5, "No sample found", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.plot(record.interceptor_traj[:, 0], record.interceptor_traj[:, 1], color="#1d3557", linewidth=1.8, label="Interceptor")
                ax.plot(record.intruder_traj[:, 0], record.intruder_traj[:, 1], color="#e63946", linewidth=1.6, label="Intruder")
                ax.scatter(record.interceptor_traj[0, 0], record.interceptor_traj[0, 1], color="#1d3557", s=22, marker="o")
                ax.scatter(record.intruder_traj[0, 0], record.intruder_traj[0, 1], color="#e63946", s=22, marker="o")
                ax.scatter(record.interceptor_traj[-1, 0], record.interceptor_traj[-1, 1], color="#1d3557", s=30, marker="x")
                ax.scatter(record.intruder_traj[-1, 0], record.intruder_traj[-1, 1], color="#e63946", s=30, marker="x")

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-ARENA_BOUND, ARENA_BOUND)
            ax.set_ylim(-ARENA_BOUND, ARENA_BOUND)

            if row_idx == 0:
                ax.set_title(MODE_LABELS[mode])
            if col_idx == 0:
                ax.set_ylabel("Success" if outcome == "success" else "Failure")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)

    fig.suptitle("Trajectory Showcase: One Success and One Failure per Mode", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig6"])
    plt.close(fig)

    availability = {
        mode: {
            "success": selected[mode]["success"] is not None,
            "failure": selected[mode]["failure"] is not None,
        }
        for mode in MODE_ORDER
    }
    return availability


def generate_fig7_reward_components(output_dir: Path, registry_path: Path) -> dict[str, float | bool]:
    """Generate FIG7 cumulative reward-component contributions.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Summary of selected episode.
    """
    configure_paper_style()

    model_path = resolve_model_path(DEFAULT_MODEL_FILENAME)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    chosen: RolloutRecord | None = None

    try:
        seed = 50_000
        for _ in range(400):
            record = run_episode_record(
                model=model,
                vec_env=vec_env,
                raw_env=raw_env,
                stage=3,
                seed=seed,
            )
            seed += 1
            if record.intercept:
                chosen = record
                break
    finally:
        vec_env.close()

    if chosen is None:
        raise RuntimeError("Unable to find a successful stage-3 episode for FIG7")

    steps = np.arange(chosen.rewards.size)
    cumulative = {key: np.cumsum(chosen.reward_components[key]) for key in TRACKED_REWARD_COMPONENTS}
    cumulative_total = np.cumsum(chosen.rewards)

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    ax.plot(steps, cumulative["r_progress"], label="progress", linewidth=2.1, color="#1d3557")
    ax.plot(steps, cumulative["r_time"], label="time", linewidth=2.1, color="#6d6875")
    ax.plot(steps, cumulative["r_boundary_soft"], label="boundary_soft", linewidth=2.1, color="#d62828")
    ax.plot(steps, cumulative["r_intercept"], label="intercept_bonus", linewidth=2.1, color="#f4a261")
    ax.plot(steps, cumulative_total, label="total reward", linewidth=2.5, color="black", alpha=0.8)

    annotation = (
        f"Total return: {chosen.total_reward:.1f}\\n"
        f"Intercept: {chosen.intercept}\\n"
        f"Final distance: {chosen.final_distance:.2f} m"
    )
    ax.text(0.02, 0.98, annotation, transform=ax.transAxes, va="top", ha="left", fontsize=9)

    ax.set_title("Reward Component Contributions (Stage-3 Successful Episode)")
    ax.set_xlabel("Steps")
    ax.set_ylabel("Cumulative contribution")
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig7"])
    plt.close(fig)

    return {
        "total_reward": float(chosen.total_reward),
        "intercept": bool(chosen.intercept),
        "final_distance": float(chosen.final_distance),
    }


def generate_fig8_min_distance_distribution(output_dir: Path, registry_path: Path) -> dict[str, float]:
    """Generate FIG8 distribution of minimum distances in stage-3 episodes.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Distribution summary stats.
    """
    configure_paper_style()

    model_path = resolve_model_path(DEFAULT_MODEL_FILENAME)
    model, vec_env, raw_env = load_eval_stack(model_path=model_path, stage=3, registry_path=registry_path)

    min_distances: list[float] = []

    try:
        for idx in range(FIG8_EPISODES):
            record = run_episode_record(
                model=model,
                vec_env=vec_env,
                raw_env=raw_env,
                stage=3,
                seed=60_000 + idx,
            )
            min_distances.append(record.min_distance)
    finally:
        vec_env.close()

    data = np.asarray(min_distances, dtype=float)

    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    ax.hist(data, bins=28, density=True, alpha=0.35, color="#457b9d", label="Histogram")

    x_grid = np.linspace(0.0, max(float(np.max(data)) * 1.05, INTERCEPT_RADIUS * 2.0), 400)
    if SCIPY_AVAILABLE and data.size > 1 and gaussian_kde is not None:
        kde = gaussian_kde(data)
        ax.plot(x_grid, kde(x_grid), color="#1d3557", linewidth=2.2, label="KDE")

    ax.axvline(INTERCEPT_RADIUS, linestyle="--", color="#d62828", linewidth=1.8, label="Intercept radius (15 m)")
    ax.axvline(CLOSE_MISS_DISTANCE_M, linestyle=":", color="#f77f00", linewidth=1.8, label="Close-miss line (20 m)")

    close_miss_fraction = float(np.mean((data > INTERCEPT_RADIUS) & (data <= CLOSE_MISS_DISTANCE_M)))
    ax.text(
        0.98,
        0.95,
        f"Close misses (15-20 m): {close_miss_fraction * 100.0:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )

    ax.set_title("Distribution of Minimum Distance Achieved (Stage 3)")
    ax.set_xlabel("Minimum distance achieved (m)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_dir / FIGURE_OUTPUT_NAMES["fig8"])
    plt.close(fig)

    return {
        "mean_min_distance": float(np.mean(data)),
        "median_min_distance": float(np.median(data)),
        "close_miss_fraction": close_miss_fraction,
        "n": int(data.size),
    }


def generate_all_figures(output_dir: Path, registry_path: Path) -> dict[str, Any]:
    """Generate all paper figures in requested order.

    Args:
        output_dir: Figure output directory.
        registry_path: Path to model registry.

    Returns:
        Dictionary with summary metrics for reporting.
    """
    summary: dict[str, Any] = {}

    summary["fig7"] = generate_fig7_reward_components(output_dir=output_dir, registry_path=registry_path)
    summary["fig1"] = generate_fig1_training_curves(output_dir=output_dir)
    summary["fig3"] = generate_fig3_curriculum_transfer(output_dir=output_dir)
    summary["fig6"] = generate_fig6_trajectory_showcase(output_dir=output_dir, registry_path=registry_path)
    summary["fig4"] = generate_fig4_mode_stage3(output_dir=output_dir, registry_path=registry_path)
    summary["fig5"] = generate_fig5_noise_robustness(output_dir=output_dir, registry_path=registry_path)
    summary["fig8"] = generate_fig8_min_distance_distribution(output_dir=output_dir, registry_path=registry_path)
    summary["fig2"] = generate_fig2_architecture_comparison(output_dir=output_dir, registry_path=registry_path)

    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description="Generate publication paper figures")
    parser.add_argument(
        "--figure",
        type=str,
        default="all",
        choices=["all", "fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"],
        help="Select which figure to generate",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=str(MODELS_DIR / "registry.json"),
        help="Path to models registry JSON",
    )
    return parser


def main() -> None:
    """CLI entrypoint for paper figure generation.

    Returns:
        None.
    """
    parser = build_parser()
    args = parser.parse_args()

    output_dir = ensure_output_dir()
    registry_path = Path(args.registry)

    if args.figure == "all":
        summary = generate_all_figures(output_dir=output_dir, registry_path=registry_path)
    elif args.figure == "fig1":
        summary = {"fig1": generate_fig1_training_curves(output_dir=output_dir)}
    elif args.figure == "fig2":
        summary = {"fig2": generate_fig2_architecture_comparison(output_dir=output_dir, registry_path=registry_path)}
    elif args.figure == "fig3":
        summary = {"fig3": generate_fig3_curriculum_transfer(output_dir=output_dir)}
    elif args.figure == "fig4":
        summary = {"fig4": generate_fig4_mode_stage3(output_dir=output_dir, registry_path=registry_path)}
    elif args.figure == "fig5":
        summary = {"fig5": generate_fig5_noise_robustness(output_dir=output_dir, registry_path=registry_path)}
    elif args.figure == "fig6":
        summary = {"fig6": generate_fig6_trajectory_showcase(output_dir=output_dir, registry_path=registry_path)}
    elif args.figure == "fig7":
        summary = {"fig7": generate_fig7_reward_components(output_dir=output_dir, registry_path=registry_path)}
    else:
        summary = {"fig8": generate_fig8_min_distance_distribution(output_dir=output_dir, registry_path=registry_path)}

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
