"""
dubins_diagnosis.py

Diagnoses why the Dubins interceptor failed to learn by analysing
heading alignment, approach geometry, and reward signal during turns.

Loads the best available Dubins model from registry.json (field "dubins": true).
Falls back to running a random Dubins policy if no trained model exists.

Outputs:
  results/diagnostics/dubins_heading_vs_bearing.png
  results/diagnostics/dubins_approach_geometry.png
  results/diagnostics/dubins_reward_vs_heading_error.png

Run: python diagnostics/dubins_diagnosis.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MODELS_DIR, RESULTS_DIAGNOSTICS_DIR, MAX_STEPS, DUBINS_ENABLED
import env.intercept_env as intercept_env_module
from env.intercept_env import InterceptEnv


def _wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _lowess(x: np.ndarray, y: np.ndarray, frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Compute a lightweight LOWESS-like smoothing curve.

    Args:
        x: X values.
        y: Y values.
        frac: Fraction of points in local window.

    Returns:
        Sorted x and smoothed y.
    """
    if len(x) < 10:
        order = np.argsort(x)
        return x[order], y[order]

    order = np.argsort(x)
    xs = x[order]
    ys = y[order]

    n = len(xs)
    span = max(5, int(np.ceil(frac * n)))
    y_smooth = np.zeros_like(ys)

    for i in range(n):
        left = max(0, i - span // 2)
        right = min(n, left + span)
        left = max(0, right - span)

        xw = xs[left:right]
        yw = ys[left:right]

        d = np.abs(xw - xs[i])
        dmax = np.max(d) if np.max(d) > 0 else 1.0
        w = (1.0 - (d / dmax) ** 3) ** 3

        X = np.column_stack([np.ones_like(xw), xw])
        W = np.diag(w)
        beta = np.linalg.pinv(X.T @ W @ X) @ (X.T @ W @ yw)
        y_smooth[i] = beta[0] + beta[1] * xs[i]

    return xs, y_smooth


@dataclass
class EpisodeTrace:
    """Container for one episode diagnostic trace."""

    steps: list[int]
    interceptor_pos: list[np.ndarray]
    intruder_pos: list[np.ndarray]
    heading: list[float]
    bearing: list[float]
    heading_error: list[float]
    distance: list[float]
    reward: list[float]
    distance_delta: list[float]
    is_turning: list[bool]
    intercepted: bool


class _RandomPolicy:
    """Fallback random action policy matching env action space."""

    def __init__(self, env: InterceptEnv) -> None:
        self._env = env

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return self._env.action_space.sample(), None


def _get_best_dubins_model() -> Path | None:
    """Pick best available Dubins model from registry.json."""
    registry_path = MODELS_DIR / "registry.json"
    if not registry_path.exists():
        return None

    try:
        records = json.loads(registry_path.read_text())
    except json.JSONDecodeError:
        return None

    dubins = [r for r in records if bool(r.get("dubins", False))]
    if not dubins:
        return None

    dubins = sorted(dubins, key=lambda r: float(r.get("final_intercept_rate", 0.0)), reverse=True)
    for rec in dubins:
        path = MODELS_DIR / rec.get("filename", "")
        if path.exists():
            return path

    return None


def _resolve_heading(env: InterceptEnv, prev_heading: float) -> float:
    """Get interceptor heading from env state for diagnostics."""
    if hasattr(env, "_interceptor_heading"):
        return float(env._interceptor_heading)

    state = getattr(env, "_state", np.zeros(8))
    vx, vy = float(state[2]), float(state[3])
    speed = np.hypot(vx, vy)
    if speed < 1e-6:
        return prev_heading
    return float(np.arctan2(vy, vx))


def _run_episode(env: InterceptEnv, policy, seed: int) -> EpisodeTrace:
    """Run one episode and capture per-step diagnostic records."""
    obs, _ = env.reset(seed=seed)

    trace = EpisodeTrace(
        steps=[],
        interceptor_pos=[],
        intruder_pos=[],
        heading=[],
        bearing=[],
        heading_error=[],
        distance=[],
        reward=[],
        distance_delta=[],
        is_turning=[],
        intercepted=False,
    )

    prev_heading = 0.0
    prev_dist = float(np.linalg.norm(env.intruder_pos - env.interceptor_pos))

    for step in range(MAX_STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        i_pos = env.interceptor_pos.copy()
        e_pos = env.intruder_pos.copy()

        heading = _resolve_heading(env, prev_heading)
        prev_heading = heading

        bearing = float(np.arctan2(e_pos[1] - i_pos[1], e_pos[0] - i_pos[0]))
        h_err = abs(_wrap_angle(bearing - heading))

        curr_dist = float(np.linalg.norm(e_pos - i_pos))
        dist_delta = prev_dist - curr_dist
        prev_dist = curr_dist

        trace.steps.append(step)
        trace.interceptor_pos.append(i_pos)
        trace.intruder_pos.append(e_pos)
        trace.heading.append(heading)
        trace.bearing.append(bearing)
        trace.heading_error.append(h_err)
        trace.distance.append(curr_dist)
        trace.reward.append(float(reward))
        trace.distance_delta.append(float(dist_delta))
        trace.is_turning.append(bool(h_err > np.deg2rad(60.0)))

        if terminated or truncated:
            trace.intercepted = bool(info.get("intercept", False))
            break

    return trace


def _plot_heading_vs_bearing(traces: list[EpisodeTrace], out_path: Path) -> None:
    """Plot heading and bearing over time for first three episodes."""
    n = min(3, len(traces))
    fig, axes = plt.subplots(n, 1, figsize=(10, 8), sharex=False)
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        t = np.array(traces[i].steps)
        heading = np.array(traces[i].heading)
        bearing = np.array(traces[i].bearing)
        turning = np.array(traces[i].is_turning)

        ax.plot(t, heading, color="tab:blue", label="Heading")
        ax.plot(t, bearing, color="tab:red", label="Bearing-to-target")

        if len(t) > 0:
            y_min = float(min(np.min(heading), np.min(bearing)))
            y_max = float(max(np.max(heading), np.max(bearing)))
            ax.fill_between(t, y_min, y_max, where=turning, alpha=0.15, color="gray", label="|err| > 60 deg")

        ax.set_ylabel("rad")
        ax.set_title(f"Episode {i + 1}")
        ax.grid(alpha=0.3)

    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_approach_geometry(traces: list[EpisodeTrace], out_path: Path) -> None:
    """Top-down geometry plot with heading arrows for five episodes."""
    n = min(5, len(traces))
    fig, ax = plt.subplots(figsize=(8, 8))

    # Arena boundary
    bound = 500.0
    square = np.array([
        [-bound, -bound],
        [bound, -bound],
        [bound, bound],
        [-bound, bound],
        [-bound, -bound],
    ])
    ax.plot(square[:, 0], square[:, 1], linestyle="--", color="gray", linewidth=1.0)

    cmap_i = plt.get_cmap("Blues")
    cmap_e = plt.get_cmap("Reds")

    for i in range(n):
        tr = traces[i]
        ip = np.array(tr.interceptor_pos)
        ep = np.array(tr.intruder_pos)

        if len(ip) < 2:
            continue

        t = np.linspace(0.2, 1.0, len(ip))
        ax.scatter(ip[:, 0], ip[:, 1], c=t, cmap=cmap_i, s=8, alpha=0.8)
        ax.scatter(ep[:, 0], ep[:, 1], c=t, cmap=cmap_e, s=8, alpha=0.8)

        # Heading arrows every 10 steps
        idx = np.arange(0, len(ip), 10)
        hx = np.cos(np.array(tr.heading)[idx])
        hy = np.sin(np.array(tr.heading)[idx])
        ax.quiver(
            ip[idx, 0],
            ip[idx, 1],
            hx,
            hy,
            angles="xy",
            scale_units="xy",
            scale=0.08,
            width=0.002,
            color="tab:blue",
            alpha=0.7,
        )

        if tr.intercepted and len(ip) > 0:
            ax.scatter(ip[-1, 0], ip[-1, 1], marker="*", s=140, color="gold", edgecolor="black", zorder=5)

    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_aspect("equal")
    ax.set_title("Dubins approach geometry (5 episodes)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_reward_vs_heading_error(traces: list[EpisodeTrace], out_path: Path) -> None:
    """Scatter reward vs heading error with LOWESS smoothing."""
    heading_err_deg = []
    reward = []
    delta = []

    for tr in traces:
        heading_err_deg.extend(np.rad2deg(np.array(tr.heading_error)).tolist())
        reward.extend(tr.reward)
        delta.extend(tr.distance_delta)

    x = np.asarray(heading_err_deg, dtype=float)
    y = np.asarray(reward, dtype=float)
    d = np.asarray(delta, dtype=float)

    colors = np.where(d < 0.0, "tab:red", "tab:blue")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, c=colors, s=10, alpha=0.35)

    xs, ys = _lowess(x, y, frac=0.2)
    ax.plot(xs, ys, color="black", linewidth=2.0, label="LOWESS")

    ax.set_xlabel("Heading error [deg]")
    ax.set_ylabel("Per-step reward")
    ax.set_title("Dubins reward vs heading error")
    ax.grid(alpha=0.3)

    red_proxy = plt.Line2D([0], [0], linestyle="none", marker="o", color="tab:red", label="Distance increasing")
    blue_proxy = plt.Line2D([0], [0], linestyle="none", marker="o", color="tab:blue", label="Distance decreasing")
    ax.legend(handles=[red_proxy, blue_proxy, ax.lines[0]], loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _append_summary_to_memory(summary: str) -> None:
    """Append diagnosis summary to MEMORY.md."""
    memory_path = Path(__file__).parent.parent / "MEMORY.md"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = f"\n\n## Dubins Failure Diagnosis ({stamp})\n\n```text\n{summary}\n```\n"
    try:
        with open(memory_path, "a", encoding="utf-8") as f:
            f.write(block)
    except OSError as exc:
        print(f"[Diagnosis] WARNING: failed to append to MEMORY.md: {exc}")


def main() -> None:
    """Run Dubins failure diagnosis and save plots and summary."""
    RESULTS_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    if not DUBINS_ENABLED:
        print("[Diagnosis] WARNING: DUBINS_ENABLED=False in config.py. Diagnosis may not reflect Dubins dynamics.")

    model_path = _get_best_dubins_model()
    policy = None

    if model_path is not None:
        try:
            policy = PPO.load(str(model_path))
            print(f"[Diagnosis] Loaded Dubins model: {model_path.name}")
        except Exception as exc:
            print(f"[Diagnosis] Failed to load model ({exc}); using random policy fallback.")
            policy = None
    else:
        print("[Diagnosis] No Dubins model found in registry; using random policy fallback.")

    # Try to align env observation shape with loaded model expectations.
    if policy is not None and hasattr(policy, "observation_space"):
        expected_dim = int(policy.observation_space.shape[0])
        tmp_env = InterceptEnv()
        current_dim = int(tmp_env.observation_space.shape[0])
        tmp_env.close()

        if expected_dim != current_dim:
            if expected_dim == 10:
                intercept_env_module.DUBINS_ENABLED = True
                intercept_env_module.OBSERVATION_MODE = "absolute"
                print("[Diagnosis] Auto-configured env to Dubins + absolute observation for model compatibility.")
            elif expected_dim == 8:
                # Prefer Dubins-relative if Dubins flag is set; otherwise absolute 8D.
                if bool(intercept_env_module.DUBINS_ENABLED):
                    intercept_env_module.OBSERVATION_MODE = "relative"
                else:
                    intercept_env_module.OBSERVATION_MODE = "absolute"
                print("[Diagnosis] Auto-configured observation mode for 8D model compatibility.")
            elif expected_dim == 6:
                intercept_env_module.DUBINS_ENABLED = False
                intercept_env_module.OBSERVATION_MODE = "relative"
                print("[Diagnosis] Auto-configured env to non-Dubins + relative observation for model compatibility.")

    env = InterceptEnv()

    if policy is not None and hasattr(policy, "observation_space"):
        env_dim = int(env.observation_space.shape[0])
        expected_dim = int(policy.observation_space.shape[0])
        if env_dim != expected_dim:
            print(
                f"[Diagnosis] Observation mismatch remains (env={env_dim}, model={expected_dim}); "
                "using random policy fallback."
            )
            policy = None

    if policy is None:
        policy = _RandomPolicy(env)

    traces: list[EpisodeTrace] = []
    n_episodes = 20
    for ep in range(n_episodes):
        traces.append(_run_episode(env, policy, seed=ep))

    env.close()

    heading_plot = RESULTS_DIAGNOSTICS_DIR / "dubins_heading_vs_bearing.png"
    geometry_plot = RESULTS_DIAGNOSTICS_DIR / "dubins_approach_geometry.png"
    reward_plot = RESULTS_DIAGNOSTICS_DIR / "dubins_reward_vs_heading_error.png"

    _plot_heading_vs_bearing(traces, heading_plot)
    _plot_approach_geometry(traces, geometry_plot)
    _plot_reward_vs_heading_error(traces, reward_plot)

    all_heading_err = np.array([x for tr in traces for x in tr.heading_error], dtype=float)
    all_turning = np.array([x for tr in traces for x in tr.is_turning], dtype=bool)
    all_reward = np.array([x for tr in traces for x in tr.reward], dtype=float)
    all_delta = np.array([x for tr in traces for x in tr.distance_delta], dtype=float)

    intercept_rate = float(np.mean([tr.intercepted for tr in traces]))
    mean_heading_err = float(np.mean(all_heading_err)) if len(all_heading_err) else 0.0
    turning_frac = float(np.mean(all_turning)) if len(all_turning) else 0.0

    if np.any(all_turning):
        mean_reward_turning = float(np.mean(all_reward[all_turning]))
    else:
        mean_reward_turning = 0.0

    aligned_mask = np.logical_not(all_turning)
    if np.any(aligned_mask):
        mean_reward_aligned = float(np.mean(all_reward[aligned_mask]))
    else:
        mean_reward_aligned = 0.0

    closing_mask = all_delta > 0.0
    increasing_mask = all_delta < 0.0

    mean_reward_closing = float(np.mean(all_reward[closing_mask])) if np.any(closing_mask) else 0.0
    mean_reward_increasing = float(np.mean(all_reward[increasing_mask])) if np.any(increasing_mask) else 0.0

    reward_punishes_turning = mean_reward_turning < -0.5
    heading_not_tracking = mean_heading_err > 1.5
    policy_not_converged = (intercept_rate < 0.05) and (not reward_punishes_turning) and (not heading_not_tracking)
    turn_rate_too_low = (intercept_rate < 0.05) and (not reward_punishes_turning) and (not heading_not_tracking)

    summary = (
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Dubins Failure Diagnosis\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Intercept rate (this run):              {intercept_rate * 100:5.1f}%\n"
        f"Mean heading-bearing error:             {mean_heading_err:5.2f} rad ({np.rad2deg(mean_heading_err):5.1f}°)\n"
        f"Time spent turning (err > 60°):         {turning_frac * 100:5.1f}% of steps\n"
        f"Mean reward when turning:               {mean_reward_turning:6.2f}\n"
        f"Mean reward when aligned (err < 60°):   {mean_reward_aligned:6.2f}\n"
        f"Mean reward when closing distance:      {mean_reward_closing:6.2f}\n"
        f"Mean reward when distance increasing:   {mean_reward_increasing:6.2f}\n"
        "\n"
        "Most likely failure mode:\n"
        f"  [{'x' if reward_punishes_turning else ' '}] REWARD_PUNISHES_TURNING   (mean reward turning < -0.5)\n"
        f"  [{'x' if heading_not_tracking else ' '}] HEADING_NOT_TRACKING      (mean heading error > 1.5 rad)\n"
        f"  [{'x' if policy_not_converged else ' '}] POLICY_NOT_CONVERGED      (intercept rate < 5%, both above OK)\n"
        f"  [{'x' if turn_rate_too_low else ' '}] TURN_RATE_TOO_LOW         (heading tracks bearing but no intercept)\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )

    print(summary)
    print(f"[Diagnosis] Saved: {heading_plot}")
    print(f"[Diagnosis] Saved: {geometry_plot}")
    print(f"[Diagnosis] Saved: {reward_plot}")

    _append_summary_to_memory(summary)


if __name__ == "__main__":
    main()
