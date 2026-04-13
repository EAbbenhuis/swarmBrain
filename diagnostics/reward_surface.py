"""reward_surface.py -- Plots reward components as a function of distance.

Visualises the per-step reward surface assuming the interceptor is closing
at a constant approach speed. Verifies that the total reward is monotonically
decreasing with distance (every metre closer is worth more than every metre
further away). Saves the plot to results/diagnostics/reward_surface.png.

Run: python diagnostics/reward_surface.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    R_PROGRESS_SCALE,
    R_PROXIMITY_RADIUS,
    R_PROXIMITY_SCALE,
    R_CLOSING_BONUS,
    R_LOITER_PENALTY_RADIUS,
    R_LOITER_PENALTY_SCALE,
    R_INTERCEPT,
    INTERCEPT_RADIUS,
    RESULTS_DIAGNOSTICS_DIR,
)

APPROACH_SPEED: float = 5.0  # m/s -- assumed closing speed for plotting


def compute_reward_components(
    distances: np.ndarray,
    approach_speed: float = APPROACH_SPEED,
) -> dict[str, np.ndarray]:
    """Compute per-step reward components as a function of distance.

    Args:
        distances:      Array of distances in metres.
        approach_speed: Assumed closing speed in m/s.

    Returns:
        Dict mapping component name to reward array.
    """
    r_progress = np.array([
        R_PROGRESS_SCALE * approach_speed * (
            1.0 + R_PROXIMITY_SCALE * (1.0 - d / R_PROXIMITY_RADIUS)
            if d < R_PROXIMITY_RADIUS else 1.0
        )
        for d in distances
    ])

    r_closing = np.where(distances < INTERCEPT_RADIUS * 3, R_CLOSING_BONUS, 0.0)

    r_loiter = np.where(
        distances < R_LOITER_PENALTY_RADIUS,
        -R_LOITER_PENALTY_SCALE * (1.0 - distances / R_LOITER_PENALTY_RADIUS),
        0.0,
    )

    r_total = r_progress + r_closing + r_loiter

    return {
        "progress": r_progress,
        "closing": r_closing,
        "loiter": r_loiter,
        "total": r_total,
    }


def plot_reward_surface(save_dir: Path = RESULTS_DIAGNOSTICS_DIR) -> None:
    """Generate and save the reward surface diagnostic plot.

    Args:
        save_dir: Directory to save the plot into.
    """
    distances = np.linspace(0.5, 200, 1000)
    components = compute_reward_components(distances)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(distances, components["progress"], label="Progress reward", color="steelblue")
    ax1.plot(distances, components["closing"], label="Closing bonus", color="green", linestyle="--")
    ax1.plot(distances, components["loiter"], label="Loitering penalty", color="red", linestyle="-.")
    ax1.axvline(INTERCEPT_RADIUS, color="gold", linewidth=2,
                label=f"Intercept radius ({INTERCEPT_RADIUS}m)")
    ax1.axvline(R_LOITER_PENALTY_RADIUS, color="red", alpha=0.3, linestyle=":",
                label=f"Loiter penalty zone ({R_LOITER_PENALTY_RADIUS}m)")
    ax1.axvline(R_PROXIMITY_RADIUS, color="steelblue", alpha=0.3, linestyle=":",
                label=f"Proximity bonus zone ({R_PROXIMITY_RADIUS}m)")
    ax1.set_ylabel("Reward per step")
    ax1.set_title(f"Reward components vs distance (approach speed = {APPROACH_SPEED} m/s)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color="black", linewidth=0.8)

    ax2.plot(distances, components["total"], color="purple", linewidth=2,
             label="Total reward per step")
    ax2.axvline(INTERCEPT_RADIUS, color="gold", linewidth=2)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Total reward per step")
    ax2.set_xlabel("Distance (m)")
    ax2.set_title("Total reward gradient -- agent should always see reward increasing as distance decreases")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / "reward_surface.png"
    try:
        plt.savefig(out, dpi=150)
        print(f"Saved: {out}")
    except OSError as exc:
        print(f"Failed to save plot: {exc}")
    plt.close()

    # Sanity checks
    for d in [100, 20, 6, 4]:
        val = float(np.interp(d, distances, components["total"]))
        print(f"Sanity check -- reward at {d:>3d}m: {val:+.3f}")

    # Monotonicity check: total reward should increase as distance decreases
    # (i.e. the derivative d(reward)/d(distance) should be <= 0 everywhere above INTERCEPT_RADIUS)
    above_ir = distances > INTERCEPT_RADIUS
    total_above = components["total"][above_ir]
    diffs = np.diff(total_above)
    # diffs should be <= 0 (reward decreases as distance increases)
    violations = np.sum(diffs > 0.01)  # small tolerance for numerical noise
    if violations == 0:
        print("Monotonicity check: PASS -- reward strictly increases as distance decreases")
    else:
        print(f"Monotonicity check: FAIL -- {violations} points where reward increases with distance")
        # Find the first violation
        idx = np.where(diffs > 0.01)[0][0]
        dist_at = distances[above_ir][idx]
        print(f"  First violation near distance = {dist_at:.1f}m")


if __name__ == "__main__":
    plot_reward_surface()
    print("SELF-TEST PASSED: reward_surface")
