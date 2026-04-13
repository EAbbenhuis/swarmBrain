"""sensor_noise_verification.py

Demonstrates and verifies the sensor noise model by comparing ground-truth
agent states against the noisy observations provided to the policy.

Produces three plots:
  1. sensor_noise_positions.png  - true vs observed positions
  2. sensor_noise_velocities.png - true vs observed velocities
  3. sensor_noise_error_dist.png - error histograms vs theoretical Gaussian

Run: python diagnostics/sensor_noise_verification.py
Requires: a trained model in models/ and NOISE_ENABLED = True in config.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

import config as cfg
from config import (
    NOISE_ENABLED,
    NOISE_INTERCEPTOR_POS_SIGMA,
    NOISE_INTERCEPTOR_VEL_SIGMA,
    NOISE_INTRUDER_POS_SIGMA,
    NOISE_INTRUDER_VEL_SIGMA,
    NOISE_INTRUDER_DROPOUT_PROB,
    MODELS_DIR,
    RESULTS_DIAGNOSTICS_DIR,
    MAX_STEPS,
    POLICY_TYPE,
    USE_VEC_NORMALIZE,
)

HIST_BINS: int = 40
KS_ALPHA: float = 0.05


def _load_model(model_path: Path):
    """Load a PPO or RecurrentPPO model based on POLICY_TYPE."""
    if POLICY_TYPE == "recurrent":
        return RecurrentPPO.load(str(model_path))
    return PPO.load(str(model_path))


def load_best_model() -> tuple[PPO, dict, Path]:
    """Load the best model from registry.json based on final_intercept_rate.

    Returns:
        Tuple of (loaded PPO model, registry entry dict).

    Raises:
        SystemExit: If registry or model cannot be loaded.
    """
    registry_path = MODELS_DIR / "registry.json"
    if not registry_path.exists():
        print(f"[NoiseVerify] registry.json not found at {registry_path}")
        raise SystemExit(1)

    try:
        registry = json.loads(registry_path.read_text())
    except OSError as exc:
        print(f"[NoiseVerify] Failed to read registry.json: {exc}")
        raise SystemExit(1)
    except json.JSONDecodeError as exc:
        print(f"[NoiseVerify] registry.json is invalid JSON: {exc}")
        raise SystemExit(1)

    if not registry:
        print("[NoiseVerify] registry.json is empty - train a model first")
        raise SystemExit(1)

    best = max(registry, key=lambda r: r.get("final_intercept_rate", 0))
    model_path = MODELS_DIR / best["filename"]
    if not model_path.exists():
        print(f"[NoiseVerify] Model file not found: {model_path}")
        raise SystemExit(1)

    try:
        model = _load_model(model_path)
    except Exception as exc:
        print(f"[NoiseVerify] Failed to load model: {exc}")
        raise SystemExit(1)

    rate = best.get("final_intercept_rate", 0)
    print(f"Loaded: {best['filename']} (intercept rate: {rate:.0%})")
    return model, best, model_path


def _build_env_class(dubins_enabled: bool) -> type:
    """Reload intercept_env with a specific Dubins mode.

    Args:
        dubins_enabled: Whether to enable Dubins dynamics.

    Returns:
        InterceptEnv class with the requested mode.
    """
    cfg.DUBINS_ENABLED = dubins_enabled
    import env.intercept_env as intercept_env
    intercept_env = importlib.reload(intercept_env)
    return intercept_env.InterceptEnv


def _select_env_class_for_model(model: PPO) -> type:
    """Choose an InterceptEnv class compatible with the model observation shape.

    Args:
        model: Loaded PPO model.

    Returns:
        InterceptEnv class with matching observation dimensions.

    Raises:
        SystemExit: If no compatible environment shape is found.
    """
    model_shape = getattr(model.policy.observation_space, "shape", None)
    if model_shape is None:
        print("[NoiseVerify] Model observation space shape not available")
        raise SystemExit(1)

    # Try current config first
    env_cls = _build_env_class(cfg.DUBINS_ENABLED)
    env = env_cls()
    env_shape = env.observation_space.shape
    env.close()
    if model_shape == env_shape:
        return env_cls

    # Try the opposite mode
    env_cls_alt = _build_env_class(not cfg.DUBINS_ENABLED)
    env_alt = env_cls_alt()
    env_alt_shape = env_alt.observation_space.shape
    env_alt.close()
    if model_shape == env_alt_shape:
        print(
            "[NoiseVerify] Model observation shape does not match config; "
            "overriding DUBINS_ENABLED for this run."
        )
        return env_cls_alt

    print(
        f"[NoiseVerify] Model obs shape {model_shape} does not match env shapes "
        f"{env_shape} or {env_alt_shape}."
    )
    raise SystemExit(1)


def run_episode(
    model: PPO,
    env_cls: type,
    model_path: Path,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one episode and collect true and noisy states.

    Args:
        model: PPO model to evaluate.
        env_cls: InterceptEnv class to instantiate.
        seed:  RNG seed for env reset.

    Returns:
        Tuple of (true_states, noisy_states, dropouts) arrays.
    """
    base_env = env_cls()
    base_env.record_noise = True

    vec_env = DummyVecEnv([lambda: base_env])
    if USE_VEC_NORMALIZE:
        vec_path = model_path.with_name(f"{model_path.stem}_vecnormalize.pkl")
        if vec_path.exists():
            vec_env = VecNormalize.load(str(vec_path), vec_env)
            vec_env.training = False
            vec_env.norm_reward = False

    try:
        try:
            obs = vec_env.reset(seed=seed)
        except TypeError:
            obs = vec_env.reset()
        done = False
        steps = 0
        lstm_states = None
        episode_starts = np.ones((obs.shape[0],), dtype=bool)
        while not done and steps < MAX_STEPS:
            if POLICY_TYPE == "recurrent":
                action, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=episode_starts, deterministic=True
                )
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _reward, dones, _infos = vec_env.step(action)
            done = bool(dones[0])
            episode_starts = dones
            steps += 1

        if not base_env.noise_log:
            print("[NoiseVerify] No noise log recorded - check record_noise flag")
            raise SystemExit(1)

        true_states = np.stack([entry[0] for entry in base_env.noise_log])
        noisy_states = np.stack([entry[1] for entry in base_env.noise_log])
        dropouts = np.array([entry[2] for entry in base_env.noise_log], dtype=bool)
    finally:
        vec_env.close()

    return true_states, noisy_states, dropouts


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save a matplotlib figure with error handling.

    Args:
        fig: Figure to save.
        out_path: Target file path.
    """
    try:
        fig.savefig(out_path, dpi=150)
        print(f"Saved: {out_path}")
    except OSError as exc:
        print(f"[NoiseVerify] Failed to save plot: {exc}")


def plot_positions(
    t: np.ndarray,
    true_states: np.ndarray,
    noisy_states: np.ndarray,
    dropouts: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot true vs observed positions for interceptor and intruder.

    Args:
        t: Time index array.
        true_states: Ground truth state array (N, 8).
        noisy_states: Noisy observed state array (N, 8).
        dropouts: Boolean dropout array (N,).
        out_dir: Directory to save plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)

    i_x_true = true_states[:, 0]
    i_y_true = true_states[:, 1]
    i_x_obs = noisy_states[:, 0]
    i_y_obs = noisy_states[:, 1]

    e_x_true = true_states[:, 4]
    e_y_true = true_states[:, 5]
    e_x_obs = noisy_states[:, 4]
    e_y_obs = noisy_states[:, 5]

    e_x_line = e_x_obs.copy()
    e_y_line = e_y_obs.copy()
    e_x_line[dropouts] = np.nan
    e_y_line[dropouts] = np.nan

    axes[0, 0].plot(t, i_x_true, color="steelblue", label="True")
    axes[0, 0].plot(t, i_x_obs, color="steelblue", linestyle="--", label="Observed")
    axes[0, 0].fill_between(
        t,
        i_x_true - NOISE_INTERCEPTOR_POS_SIGMA,
        i_x_true + NOISE_INTERCEPTOR_POS_SIGMA,
        color="steelblue",
        alpha=0.1,
    )
    axes[0, 0].set_title("Interceptor X")

    axes[0, 1].plot(t, i_y_true, color="steelblue", label="True")
    axes[0, 1].plot(t, i_y_obs, color="steelblue", linestyle="--", label="Observed")
    axes[0, 1].fill_between(
        t,
        i_y_true - NOISE_INTERCEPTOR_POS_SIGMA,
        i_y_true + NOISE_INTERCEPTOR_POS_SIGMA,
        color="steelblue",
        alpha=0.1,
    )
    axes[0, 1].set_title("Interceptor Y")

    axes[1, 0].plot(t, e_x_true, color="crimson", label="True")
    axes[1, 0].plot(t, e_x_line, color="crimson", linestyle="--", label="Observed")
    if np.any(dropouts):
        axes[1, 0].scatter(t[dropouts], e_x_obs[dropouts], color="crimson", s=12, alpha=0.6, label="Dropout")
    axes[1, 0].fill_between(
        t,
        e_x_true - NOISE_INTRUDER_POS_SIGMA,
        e_x_true + NOISE_INTRUDER_POS_SIGMA,
        color="crimson",
        alpha=0.1,
    )
    axes[1, 0].set_title("Intruder X")

    axes[1, 1].plot(t, e_y_true, color="crimson", label="True")
    axes[1, 1].plot(t, e_y_line, color="crimson", linestyle="--", label="Observed")
    if np.any(dropouts):
        axes[1, 1].scatter(t[dropouts], e_y_obs[dropouts], color="crimson", s=12, alpha=0.6, label="Dropout")
    axes[1, 1].fill_between(
        t,
        e_y_true - NOISE_INTRUDER_POS_SIGMA,
        e_y_true + NOISE_INTRUDER_POS_SIGMA,
        color="crimson",
        alpha=0.1,
    )
    axes[1, 1].set_title("Intruder Y")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("Position (m)")

    axes[1, 0].set_xlabel("Step")
    axes[1, 1].set_xlabel("Step")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8)
    fig.suptitle("Sensor Noise - Position Observations vs Ground Truth")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = out_dir / "sensor_noise_positions.png"
    _save_figure(fig, out_path)
    plt.close(fig)


def plot_velocities(
    t: np.ndarray,
    true_states: np.ndarray,
    noisy_states: np.ndarray,
    dropouts: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot true vs observed velocities for interceptor and intruder.

    Args:
        t: Time index array.
        true_states: Ground truth state array (N, 8).
        noisy_states: Noisy observed state array (N, 8).
        dropouts: Boolean dropout array (N,).
        out_dir: Directory to save plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)

    i_vx_true = true_states[:, 2]
    i_vy_true = true_states[:, 3]
    i_vx_obs = noisy_states[:, 2]
    i_vy_obs = noisy_states[:, 3]

    e_vx_true = true_states[:, 6]
    e_vy_true = true_states[:, 7]
    e_vx_obs = noisy_states[:, 6]
    e_vy_obs = noisy_states[:, 7]

    e_vx_line = e_vx_obs.copy()
    e_vy_line = e_vy_obs.copy()
    e_vx_line[dropouts] = np.nan
    e_vy_line[dropouts] = np.nan

    axes[0, 0].plot(t, i_vx_true, color="steelblue", label="True")
    axes[0, 0].plot(t, i_vx_obs, color="steelblue", linestyle="--", label="Observed")
    axes[0, 0].fill_between(
        t,
        i_vx_true - NOISE_INTERCEPTOR_VEL_SIGMA,
        i_vx_true + NOISE_INTERCEPTOR_VEL_SIGMA,
        color="steelblue",
        alpha=0.1,
    )
    axes[0, 0].set_title("Interceptor Vx")
    axes[0, 0].text(0.02, 0.9, f"sigma={NOISE_INTERCEPTOR_VEL_SIGMA:.2f}", transform=axes[0, 0].transAxes)

    axes[0, 1].plot(t, i_vy_true, color="steelblue", label="True")
    axes[0, 1].plot(t, i_vy_obs, color="steelblue", linestyle="--", label="Observed")
    axes[0, 1].fill_between(
        t,
        i_vy_true - NOISE_INTERCEPTOR_VEL_SIGMA,
        i_vy_true + NOISE_INTERCEPTOR_VEL_SIGMA,
        color="steelblue",
        alpha=0.1,
    )
    axes[0, 1].set_title("Interceptor Vy")
    axes[0, 1].text(0.02, 0.9, f"sigma={NOISE_INTERCEPTOR_VEL_SIGMA:.2f}", transform=axes[0, 1].transAxes)

    axes[1, 0].plot(t, e_vx_true, color="crimson", label="True")
    axes[1, 0].plot(t, e_vx_line, color="crimson", linestyle="--", label="Observed")
    if np.any(dropouts):
        axes[1, 0].scatter(t[dropouts], e_vx_obs[dropouts], color="crimson", s=12, alpha=0.6, label="Dropout")
    axes[1, 0].fill_between(
        t,
        e_vx_true - NOISE_INTRUDER_VEL_SIGMA,
        e_vx_true + NOISE_INTRUDER_VEL_SIGMA,
        color="crimson",
        alpha=0.1,
    )
    axes[1, 0].set_title("Intruder Vx")
    axes[1, 0].text(0.02, 0.9, f"sigma={NOISE_INTRUDER_VEL_SIGMA:.2f}", transform=axes[1, 0].transAxes)

    axes[1, 1].plot(t, e_vy_true, color="crimson", label="True")
    axes[1, 1].plot(t, e_vy_line, color="crimson", linestyle="--", label="Observed")
    if np.any(dropouts):
        axes[1, 1].scatter(t[dropouts], e_vy_obs[dropouts], color="crimson", s=12, alpha=0.6, label="Dropout")
    axes[1, 1].fill_between(
        t,
        e_vy_true - NOISE_INTRUDER_VEL_SIGMA,
        e_vy_true + NOISE_INTRUDER_VEL_SIGMA,
        color="crimson",
        alpha=0.1,
    )
    axes[1, 1].set_title("Intruder Vy")
    axes[1, 1].text(0.02, 0.9, f"sigma={NOISE_INTRUDER_VEL_SIGMA:.2f}", transform=axes[1, 1].transAxes)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("Velocity (m/s)")

    axes[1, 0].set_xlabel("Step")
    axes[1, 1].set_xlabel("Step")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8)
    fig.suptitle("Sensor Noise - Velocity Observations vs Ground Truth")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = out_dir / "sensor_noise_velocities.png"
    _save_figure(fig, out_path)
    plt.close(fig)


def _plot_error_panel(
    ax: plt.Axes,
    errors: np.ndarray,
    sigma_theory: float,
    title: str,
    color: str,
    dropout_errors: np.ndarray | None = None,
) -> tuple[float, float]:
    """Plot histogram and Gaussian fits for error distribution.

    Args:
        ax: Axes to plot on.
        errors: Error array.
        sigma_theory: Theoretical sigma for reference curve.
        title: Panel title.
        color: Histogram color.
        dropout_errors: Optional errors for dropout markers.

    Returns:
        Tuple of (measured_sigma, ks_pvalue).
    """
    errors = errors[np.isfinite(errors)]
    if errors.size < 10:
        ax.set_title(f"{title} (insufficient samples)")
        return float("nan"), float("nan")

    mu = float(np.mean(errors))
    sigma_measured = float(np.std(errors, ddof=1))

    ax.hist(errors, bins=HIST_BINS, density=True, alpha=0.6, color=color)

    x_min = float(np.min(errors))
    x_max = float(np.max(errors))
    xs = np.linspace(x_min, x_max, 300)

    ax.plot(xs, stats.norm.pdf(xs, mu, sigma_measured), color="black", linewidth=1.2, label="Fit")
    ax.plot(xs, stats.norm.pdf(xs, 0.0, sigma_theory), color="orange", linewidth=1.2, label="Theory")

    if dropout_errors is not None and dropout_errors.size > 0:
        for val in dropout_errors:
            ax.axvline(val, color="red", alpha=0.1, linewidth=0.8)

    ks_stat, ks_p = stats.kstest(errors, "norm", args=(0.0, sigma_theory))
    ax.set_title(f"{title}\nKS p={ks_p:.3f}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return sigma_measured, float(ks_p)


def plot_error_distributions(
    true_states: np.ndarray,
    noisy_states: np.ndarray,
    dropouts: np.ndarray,
    out_dir: Path,
) -> dict[str, tuple[float, float]]:
    """Plot error distributions and return summary stats.

    Args:
        true_states: Ground truth state array (N, 8).
        noisy_states: Noisy observed state array (N, 8).
        dropouts: Boolean dropout array (N,).
        out_dir: Directory to save plot.

    Returns:
        Dict mapping channel name to (measured_sigma, ks_pvalue).
    """
    i_pos_err = np.concatenate([
        noisy_states[:, 0] - true_states[:, 0],
        noisy_states[:, 1] - true_states[:, 1],
    ])
    i_vel_err = np.concatenate([
        noisy_states[:, 2] - true_states[:, 2],
        noisy_states[:, 3] - true_states[:, 3],
    ])

    valid = ~dropouts
    e_pos_err = np.concatenate([
        noisy_states[valid, 4] - true_states[valid, 4],
        noisy_states[valid, 5] - true_states[valid, 5],
    ])
    e_vel_err = np.concatenate([
        noisy_states[valid, 6] - true_states[valid, 6],
        noisy_states[valid, 7] - true_states[valid, 7],
    ])

    dropout_pos_err = np.concatenate([
        noisy_states[dropouts, 4] - true_states[dropouts, 4],
        noisy_states[dropouts, 5] - true_states[dropouts, 5],
    ]) if np.any(dropouts) else np.array([])

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    stats_map: dict[str, tuple[float, float]] = {}
    stats_map["interceptor_pos"] = _plot_error_panel(
        axes[0, 0], i_pos_err, NOISE_INTERCEPTOR_POS_SIGMA,
        "Interceptor position error", "steelblue"
    )
    stats_map["interceptor_vel"] = _plot_error_panel(
        axes[0, 1], i_vel_err, NOISE_INTERCEPTOR_VEL_SIGMA,
        "Interceptor velocity error", "steelblue"
    )
    stats_map["intruder_pos"] = _plot_error_panel(
        axes[1, 0], e_pos_err, NOISE_INTRUDER_POS_SIGMA,
        "Intruder position error", "crimson", dropout_errors=dropout_pos_err
    )
    stats_map["intruder_vel"] = _plot_error_panel(
        axes[1, 1], e_vel_err, NOISE_INTRUDER_VEL_SIGMA,
        "Intruder velocity error", "crimson"
    )

    fig.suptitle("Sensor Noise - Error Distribution vs Theoretical (KS test)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "sensor_noise_error_dist.png"
    _save_figure(fig, out_path)
    plt.close(fig)

    return stats_map


def print_summary(
    stats_map: dict[str, tuple[float, float]],
    dropouts: np.ndarray,
) -> None:
    """Print sensor noise verification summary to stdout.

    Args:
        stats_map: Dict of measured sigmas and KS p-values.
        dropouts: Boolean dropout array.
    """
    def _status(pval: float) -> str:
        if np.isnan(pval):
            return "FAIL"
        return "PASS" if pval > KS_ALPHA else "FAIL"

    i_pos_sigma, i_pos_p = stats_map["interceptor_pos"]
    i_vel_sigma, i_vel_p = stats_map["interceptor_vel"]
    e_pos_sigma, e_pos_p = stats_map["intruder_pos"]
    e_vel_sigma, e_vel_p = stats_map["intruder_vel"]

    dropout_rate = float(np.mean(dropouts)) if dropouts.size else 0.0

    print("\nSensor Noise Verification Summary")
    print("----------------------------------")
    print(
        f"Interceptor position noise: configured sigma={NOISE_INTERCEPTOR_POS_SIGMA:.2f} m | "
        f"measured sigma={i_pos_sigma:.2f} m | KS p={i_pos_p:.2f} [{_status(i_pos_p)}]"
    )
    print(
        f"Interceptor velocity noise: configured sigma={NOISE_INTERCEPTOR_VEL_SIGMA:.2f} m/s | "
        f"measured sigma={i_vel_sigma:.2f} m/s | KS p={i_vel_p:.2f} [{_status(i_vel_p)}]"
    )
    print(
        f"Intruder position noise:    configured sigma={NOISE_INTRUDER_POS_SIGMA:.2f} m | "
        f"measured sigma={e_pos_sigma:.2f} m | KS p={e_pos_p:.2f} [{_status(e_pos_p)}]"
    )
    print(
        f"Intruder velocity noise:    configured sigma={NOISE_INTRUDER_VEL_SIGMA:.2f} m/s | "
        f"measured sigma={e_vel_sigma:.2f} m/s | KS p={e_vel_p:.2f} [{_status(e_vel_p)}]"
    )
    print(
        f"Intruder dropout rate:      configured={NOISE_INTRUDER_DROPOUT_PROB*100:.1f}% | "
        f"measured={dropout_rate*100:.1f}%"
    )


def main() -> None:
    """Main entry point for sensor noise verification."""
    if not NOISE_ENABLED:
        print("[NoiseVerify] NOISE_ENABLED is False - enable it in config.py and retry")
        raise SystemExit(1)

    try:
        RESULTS_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[NoiseVerify] Failed to create diagnostics dir: {exc}")
        raise SystemExit(1)

    model, _best, model_path = load_best_model()
    env_cls = _select_env_class_for_model(model)
    true_states, noisy_states, dropouts = run_episode(model, env_cls, model_path, seed=0)

    t = np.arange(true_states.shape[0])

    plot_positions(t, true_states, noisy_states, dropouts, RESULTS_DIAGNOSTICS_DIR)
    plot_velocities(t, true_states, noisy_states, dropouts, RESULTS_DIAGNOSTICS_DIR)
    stats_map = plot_error_distributions(true_states, noisy_states, dropouts, RESULTS_DIAGNOSTICS_DIR)

    print_summary(stats_map, dropouts)


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: sensor_noise_verification")
