"""Plot training-curve comparison figure for paper outputs.

Reads available metrics CSV files from logs/ and writes:
    results/paper_figures/fig_training_curves_comparison.png

Usage:
    python evaluation/plot_training_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import LOGS_DIR, RESULTS_DIR


def _candidate_series() -> list[tuple[str, Path]]:
    """Return labeled metrics CSV candidates in preferred order."""
    return [
        ("Dubins v4", LOGS_DIR / "metrics_dubins_v4.csv"),
        ("Dubins v3", LOGS_DIR / "metrics_dubins_v3.csv"),
        ("Dubins v2", LOGS_DIR / "metrics_dubins_v2.csv"),
        ("Omni v2", LOGS_DIR / "metrics_v2.csv"),
        ("Legacy Dubins", LOGS_DIR / "metrics_dubins.csv"),
    ]


def _load_metrics(path: Path) -> pd.DataFrame | None:
    """Load one metrics CSV if present and usable."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"[training_plot] failed to read {path.name}: {exc}")
        return None

    required = {"timestep", "mean_reward", "ep_len_mean"}
    if not required.issubset(df.columns):
        print(f"[training_plot] skipping {path.name}: missing columns")
        return None
    if df.empty:
        print(f"[training_plot] skipping {path.name}: empty")
        return None

    return df


def main() -> None:
    """Generate the comparison figure."""
    series = []
    for label, path in _candidate_series():
        df = _load_metrics(path)
        if df is not None:
            series.append((label, df))

    if not series:
        raise RuntimeError("No metrics CSV files available for plotting")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=160, sharex=False)

    for label, df in series:
        ax1.plot(df["timestep"], df["mean_reward"], linewidth=1.8, label=label)
        ax2.plot(df["timestep"], df["ep_len_mean"], linewidth=1.8, label=label)

    ax1.set_title("Training Reward Curves")
    ax1.set_ylabel("Mean reward")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Episode Length Curves")
    ax2.set_xlabel("Timesteps")
    ax2.set_ylabel("Mean episode length (steps)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()

    out_dir = RESULTS_DIR / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig_training_curves_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)

    print(f"[training_plot] series plotted: {len(series)}")
    print(f"[training_plot] wrote: {out_path}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: plot_training_comparison")
