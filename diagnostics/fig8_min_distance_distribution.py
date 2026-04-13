"""Standalone generator for FIG8 (minimum-distance distribution)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import MODELS_DIR
from diagnostics.paper_figures import ensure_output_dir, generate_fig8_min_distance_distribution


def main() -> None:
    """Run standalone FIG8 generation.

    Returns:
        None.
    """
    output_dir = ensure_output_dir()
    registry_path = MODELS_DIR / "registry.json"
    result = generate_fig8_min_distance_distribution(output_dir=output_dir, registry_path=registry_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
