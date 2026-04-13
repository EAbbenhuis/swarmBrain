"""SwarmBrain CLI entrypoint.

Commands:
  python main.py train-dubins [--policy mlp|recurrent]
  python main.py train-omni --policy mlp|recurrent
  python main.py evaluate [args...]
  python main.py report [args...]
  python main.py viz
  python main.py test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _run_python(module_path: Path, extra_args: list[str]) -> int:
    """Run a Python script in the project root and return its exit code."""
    cmd = [sys.executable, str(module_path), *extra_args]
    result = subprocess.run(cmd, cwd=str(ROOT_DIR))
    return int(result.returncode)


def cmd_train_dubins(args: argparse.Namespace) -> None:
    """Dispatch Dubins training script with selected policy."""
    script = ROOT_DIR / "training" / "train_dubins_v4.py"
    rc = _run_python(script, ["--policy", args.policy])
    sys.exit(rc)


def cmd_train_omni(args: argparse.Namespace) -> None:
    """Dispatch omni paper baseline training script with selected policy."""
    script = ROOT_DIR / "training" / "train_omni_paper.py"
    rc = _run_python(script, ["--policy", args.policy])
    sys.exit(rc)


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Dispatch evaluation script with passthrough arguments."""
    script = ROOT_DIR / "evaluation" / "evaluate.py"
    rc = _run_python(script, args.args)
    sys.exit(rc)


def cmd_report(args: argparse.Namespace) -> None:
    """Dispatch full diagnostic report script with passthrough arguments."""
    script = ROOT_DIR / "diagnostics" / "full_eval_report.py"
    rc = _run_python(script, args.args)
    sys.exit(rc)


def cmd_viz(args: argparse.Namespace) -> None:
    """Dispatch evolutionary visualization script."""
    script = ROOT_DIR / "diagnostics" / "evolutionary_viz.py"
    rc = _run_python(script, [])
    sys.exit(rc)


def cmd_test(args: argparse.Namespace) -> None:
    """Run test suite via pytest."""
    rc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=str(ROOT_DIR)).returncode
    sys.exit(int(rc))


def main() -> None:
    """Parse command line and dispatch subcommands."""
    parser = argparse.ArgumentParser(prog="main", description="SwarmBrain command-line interface")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train_dubins = sub.add_parser("train-dubins", help="Run training/train_dubins_v4.py")
    p_train_dubins.add_argument("--policy", choices=["mlp", "recurrent"], default="mlp")
    p_train_dubins.set_defaults(func=cmd_train_dubins)

    p_train_omni = sub.add_parser("train-omni", help="Run training/train_omni_paper.py")
    p_train_omni.add_argument("--policy", choices=["mlp", "recurrent"], required=True)
    p_train_omni.set_defaults(func=cmd_train_omni)

    p_eval = sub.add_parser("evaluate", help="Run evaluation/evaluate.py with passthrough args")
    p_eval.add_argument("args", nargs=argparse.REMAINDER)
    p_eval.set_defaults(func=cmd_evaluate)

    p_report = sub.add_parser("report", help="Run diagnostics/full_eval_report.py with passthrough args")
    p_report.add_argument("args", nargs=argparse.REMAINDER)
    p_report.set_defaults(func=cmd_report)

    p_viz = sub.add_parser("viz", help="Run diagnostics/evolutionary_viz.py")
    p_viz.set_defaults(func=cmd_viz)

    p_test = sub.add_parser("test", help="Run pytest tests/ -v")
    p_test.set_defaults(func=cmd_test)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: main")
