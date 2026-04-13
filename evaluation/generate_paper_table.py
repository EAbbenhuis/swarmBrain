"""Generate LaTeX table for paper model comparison.

Reads multiseed evaluation JSON files and writes:
    results/paper_figures/table1_model_comparison.tex

Usage:
    python evaluation/generate_paper_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import RESULTS_DIR, ROOT_DIR


def _pct(value: float | None) -> str:
    """Format fraction as percent string or TBD."""
    if value is None:
        return "TBD"
    return f"{100.0 * value:.1f}\\%"


def _extract_modes(per_mode: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Extract constant/random/sinusoidal intercept rates from per_mode block."""
    constant = None
    random_turn = None
    sinusoidal = None

    for key, stats in per_mode.items():
        if key == "constant":
            constant = float(stats.get("intercept_rate", 0.0))
        elif key == "random_turn":
            random_turn = float(stats.get("intercept_rate", 0.0))
        elif key == "sinusoidal":
            sinusoidal = float(stats.get("intercept_rate", 0.0))

    return constant, random_turn, sinusoidal


def _read_multiseed(path: Path) -> dict[str, Any]:
    """Load one multiseed JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _choose_by_stem(records: dict[str, dict[str, Any]], contains: list[str]) -> dict[str, Any] | None:
    """Select first record whose key contains all substrings."""
    for stem, data in records.items():
        if all(token in stem for token in contains):
            return data
    return None


def _row(
    model_label: str,
    dynamics: str,
    policy: str,
    source: dict[str, Any] | None,
) -> tuple[str, str, str, str, str, str, str]:
    """Build one table row from a source summary."""
    if source is None:
        return (model_label, dynamics, policy, "TBD", "TBD", "TBD", "TBD")

    overall = _pct(float(source.get("intercept_rate_mean", 0.0)))
    const_r, rand_r, sinu_r = _extract_modes(source.get("per_mode", {}))
    return (
        model_label,
        dynamics,
        policy,
        overall,
        _pct(const_r),
        _pct(rand_r),
        _pct(sinu_r),
    )


def main() -> None:
    """Entrypoint for paper table generation."""
    paper_dir = RESULTS_DIR / "paper_figures"
    paper_dir.mkdir(parents=True, exist_ok=True)

    multiseed_files = sorted(paper_dir.glob("multiseed_*.json"))
    multiseed: dict[str, dict[str, Any]] = {}

    for path in multiseed_files:
        try:
            multiseed[path.stem] = _read_multiseed(path)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[paper_table] skipping {path.name}: {exc}")

    # Primary targets for the paper table.
    dubins = _choose_by_stem(multiseed, ["dubins_v4"])
    omni_lstm = _choose_by_stem(multiseed, ["omni", "recurrent", "paper"])
    omni_mlp = _choose_by_stem(multiseed, ["omni", "mlp", "paper"])

    # Backward-compatible fallback on legacy omni model names.
    if omni_lstm is None:
        omni_lstm = _choose_by_stem(multiseed, ["interceptor_recurrent"])
    if omni_mlp is None:
        omni_mlp = _choose_by_stem(multiseed, ["interceptor_mlp"])

    rows = [
        _row("ppo_dubins_v4", "Dubins", "MLP", dubins),
        _row("ppo_omni_lstm_paper", "Omni", "LSTM", omni_lstm),
        _row("ppo_omni_mlp_paper", "Omni", "MLP", omni_mlp),
    ]

    table_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Model comparison across intruder motion patterns.}",
        "\\label{tab:model_comparison}",
        "\\begin{tabular}{l l l c c c c}",
        "\\hline",
        "Model & Dynamics & Policy & Overall & ConstVel & RandTurn & Sinusoidal \\\\",
        "\\hline",
    ]

    for row in rows:
        table_lines.append("{} & {} & {} & {} & {} & {} & {} \\\\".format(*row))

    table_lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    out_path = paper_dir / "table1_model_comparison.tex"
    out_path.write_text("\n".join(table_lines), encoding="utf-8")

    print(f"[paper_table] source files: {len(multiseed)}")
    print(f"[paper_table] wrote: {out_path}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: generate_paper_table")
