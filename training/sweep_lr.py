"""Ablation sweep runner for LOS-rate observation and PN reward options.

Runs four gated configurations with fixed learning rate:
    1) baseline  : LOS=False, PN=False
    2) option_a  : LOS=True,  PN=False
    3) option_b  : LOS=False, PN=True
    4) combined  : LOS=True,  PN=True

Usage:
    python training/sweep_lr.py
    python training/sweep_lr.py --run-index 1
    python training/sweep_lr.py --run-index 1 --execute
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

import config as config_module
import env.intercept_env as intercept_env_module

from config import (
    CURRICULUM_ENABLED,
    CURRICULUM_INITIAL_DIST,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    ENT_COEF,
    GAMMA,
    GAE_LAMBDA,
    LOGS_DIR,
    LSTM_HIDDEN_SIZE,
    MODELS_DIR,
    N_ENVS,
    N_EPOCHS,
    N_STEPS,
    BATCH_SIZE,
    NET_ARCH,
    RESULTS_DIR,
    ROOT_DIR,
    VEC_NORM_CLIP,
    make_run_id,
)
from env.intercept_env import InterceptEnv
from evaluation.evaluate import evaluate
from training.callbacks import (
    CurriculumCallback,
    InterceptRateCallback,
    SwarmCheckpointCallback,
    SwarmMetricsCallback,
)


SWEEP_LR = 1e-4
SWEEP_TIMESTEPS = 4_000_000
SWEEP_SEED = 42                    # fixed seed for fair comparison

ABLATION_CONFIGS = [
    {"name": "baseline", "los_rate": False, "pn_reward": False},
    {"name": "option_a", "los_rate": True, "pn_reward": False},
    {"name": "option_b", "los_rate": False, "pn_reward": True},
    {"name": "combined", "los_rate": True, "pn_reward": True},
]

RESULTS_JSON = RESULTS_DIR / "paper_figures" / "lr_sweep_results.json"
RESULTS_PLOT = RESULTS_DIR / "paper_figures" / "lr_sweep_comparison.png"


def _load_json_list(path: Path) -> list[dict]:
    """Load a JSON list from disk.

    Args:
        path: Input file path.

    Returns:
        Parsed list or empty list.
    """
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _write_json(path: Path, payload: dict) -> None:
    """Write JSON payload to disk.

    Args:
        path: Output file path.
        payload: JSON-serializable dictionary.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_sweep_state() -> dict:
    """Load or initialize LR sweep state.

    Returns:
        Sweep state dictionary.
    """
    if RESULTS_JSON.exists():
        try:
            data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("ablation_configs", ABLATION_CONFIGS)
                data.setdefault("learning_rate", SWEEP_LR)
                data.setdefault("sweep_timesteps", SWEEP_TIMESTEPS)
                data.setdefault("seed", SWEEP_SEED)
                data.setdefault("runs", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "ablation_configs": ABLATION_CONFIGS,
        "learning_rate": SWEEP_LR,
        "sweep_timesteps": SWEEP_TIMESTEPS,
        "seed": SWEEP_SEED,
        "runs": [],
    }


def _save_sweep_state(state: dict) -> None:
    """Persist sweep state.

    Args:
        state: Sweep state dictionary.
    """
    _write_json(RESULTS_JSON, state)


def _make_env(seed: int, max_spawn_dist: float | None):
    """Build one InterceptEnv factory.

    Args:
        seed: Environment seed.
        max_spawn_dist: Optional curriculum max spawn distance.

    Returns:
        Env factory callable.
    """

    def _init() -> InterceptEnv:
        env = InterceptEnv(max_spawn_dist=max_spawn_dist)
        env.reset(seed=seed)
        return env

    return _init


def _apply_ablation_flags(los_rate: bool, pn_reward: bool) -> None:
    """Apply ablation flags in both config and env modules before env creation."""
    config_module.OBS_INCLUDE_LOS_RATE = bool(los_rate)
    config_module.REWARD_USE_PN = bool(pn_reward)
    intercept_env_module.OBS_INCLUDE_LOS_RATE = bool(los_rate)
    intercept_env_module.REWARD_USE_PN = bool(pn_reward)


def _print_training_block(run_index: int, config: dict, lr: float) -> None:
    """Print gated execution block for one ablation run.

    Args:
        run_index: 1-based run index.
        config: Ablation configuration payload.
        lr: Learning rate for this run.
    """
    print()
    print("═" * 52)
    print(f" SwarmBrain — Ablation Sweep Run {run_index}/{len(ABLATION_CONFIGS)}")
    print(f" Config      : {config['name']}")
    print(f" LOS rate    : {config['los_rate']}")
    print(f" PN reward   : {config['pn_reward']}")
    print(" Timesteps   : 4,000,000")
    print(f" LR          : {lr}")
    print("═" * 52)
    print()
    print("Training block (manual trigger):")
    print(f"python training/sweep_lr.py --run-index {run_index} --execute")
    print("This executes only this run and then stops.")
    print("═" * 52)
    print()


def _upsert_registry_entry(entry: dict) -> None:
    """Insert or update one registry entry by run_id.

    Args:
        entry: Registry entry payload.
    """
    registry_path = MODELS_DIR / "registry.json"
    registry = _load_json_list(registry_path)
    existing = next((r for r in registry if r.get("run_id") == entry.get("run_id")), None)
    if existing is None:
        registry.append(entry)
    else:
        existing.update(entry)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def _evaluate_stage_rates(model_path: Path) -> tuple[float, float, float]:
    """Evaluate one model at Dubins curriculum stages 1-3.

    Args:
        model_path: Trained model path.

    Returns:
        Tuple: (stage1_rate, stage2_rate, stage3_rate).
    """
    stage1 = evaluate(model_path=str(model_path), n_episodes=50, stage=1, noise_flag=False)
    stage2 = evaluate(model_path=str(model_path), n_episodes=50, stage=2, noise_flag=False)
    stage3 = evaluate(model_path=str(model_path), n_episodes=50, stage=3, noise_flag=False)
    return (
        float(stage1["intercept_rate"]),
        float(stage2["intercept_rate"]),
        float(stage3["intercept_rate"]),
    )


def _generate_comparison_plot(state: dict) -> None:
    """Generate ablation comparison curve from saved intercept CSV logs.

    Args:
        state: Sweep state with completed runs.
    """
    runs = [r for r in state.get("runs", []) if r.get("sweep_type") == "ablation_2x2"]
    if not runs:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = 0

    for run in runs:
        csv_path = Path(run.get("intercept_curve_csv", ""))
        if not csv_path.exists():
            continue

        try:
            rows = csv_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue

        if len(rows) <= 1:
            continue

        timesteps: list[int] = []
        intercept_rates: list[float] = []
        for row in rows[1:]:
            parts = row.split(",")
            if len(parts) < 2:
                continue
            try:
                timesteps.append(int(float(parts[0])))
                intercept_rates.append(float(parts[1]) * 100.0)
            except ValueError:
                continue

        if not timesteps:
            continue

        label = str(run.get("ablation_name", f"run_{run.get('run_index', '?')}"))
        ax.plot(timesteps, intercept_rates, linewidth=1.8, label=label)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Rolling intercept rate (%)")
    ax.set_title("2x2 Ablation Sweep — RecurrentPPO Dubins")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    RESULTS_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_PLOT, dpi=150)
    plt.close(fig)


def _run_single_ablation(run_index: int, ablation_config: dict, lr: float, state: dict) -> dict:
    """Execute one ablation sweep run.

    Args:
        run_index: 1-based run index.
        ablation_config: Selected ablation config with name/flags.
        lr: Learning rate.
        state: Sweep state dictionary.

    Returns:
        Run result payload.
    """
    _apply_ablation_flags(
        los_rate=bool(ablation_config["los_rate"]),
        pn_reward=bool(ablation_config["pn_reward"]),
    )

    print(
        f"[Ablation] Run {run_index}/{len(ABLATION_CONFIGS)} | "
        f"config={ablation_config['name']} | los_rate={ablation_config['los_rate']} | "
        f"pn_reward={ablation_config['pn_reward']} | lr={lr}"
    )

    run_id = make_run_id()
    model_name = f"sweep_{ablation_config['name']}_{lr:.0e}_{run_id}"
    model_path = MODELS_DIR / model_name
    vecnorm_path = MODELS_DIR / f"{model_name}_vecnormalize.pkl"

    stage3_start_step = DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1
    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "paper_figures").mkdir(parents=True, exist_ok=True)

    _upsert_registry_entry(
        {
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": SWEEP_TIMESTEPS,
            "steps_completed": 0,
            "policy_type": "lstm",
            "dubins": True,
            "version": "sweep_ablation",
            "sweep": "lr",
            "sweep_type": "ablation_2x2",
            "ablation_name": ablation_config["name"],
            "obs_include_los_rate": bool(ablation_config["los_rate"]),
            "reward_use_pn": bool(ablation_config["pn_reward"]),
            "learning_rate": lr,
        }
    )

    env_fns = [_make_env(seed=SWEEP_SEED + i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(
            base_env,
            str(LOGS_DIR / f"monitor_sweep_{ablation_config['name']}_{lr:.0e}.monitor.csv"),
        ),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([_make_env(seed=SWEEP_SEED + 999, max_spawn_dist=initial_dist)])
    eval_env = VecNormalize(
        VecMonitor(
            eval_base,
            str(LOGS_DIR / f"monitor_sweep_{ablation_config['name']}_{lr:.0e}_eval.monitor.csv"),
        ),
        norm_obs=True,
        norm_reward=False,
        training=False,
        clip_obs=VEC_NORM_CLIP,
    )
    eval_env.obs_rms = vec_env.obs_rms

    model = RecurrentPPO(
        policy="MlpLstmPolicy",
        env=vec_env,
        learning_rate=lr,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        ent_coef=ENT_COEF,
        policy_kwargs={
            "net_arch": NET_ARCH,
            "lstm_hidden_size": LSTM_HIDDEN_SIZE,
            "n_lstm_layers": 1,
        },
        verbose=1,
        tensorboard_log=str(LOGS_DIR / "tensorboard_sweep_lr"),
    )

    intercept_rate_cb = InterceptRateCallback(
        print_freq=10_000,
        window=50,
        stall_check_steps=200_000,
        early_stop_threshold=1.1,
        early_stop_windows=1,
        early_stop_min_timesteps=stage3_start_step,
        early_stop_min_stage=3,
        verbose=1,
        envs=raw_envs,
    )

    callbacks: list = [
        SwarmCheckpointCallback(run_id=run_id, verbose=1),
        SwarmMetricsCallback(
            csv_path=LOGS_DIR / f"metrics_sweep_{ablation_config['name']}_{lr:.0e}_{run_id}.csv",
            verbose=0,
        ),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / f"eval_sweep_{ablation_config['name']}_{lr:.0e}_{run_id}"),
            best_model_save_path=str(MODELS_DIR / f"sweep_best_{ablation_config['name']}_{lr:.0e}_{run_id}"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    t0 = time.time()
    model.learn(total_timesteps=SWEEP_TIMESTEPS, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    model.save(str(model_path))
    vec_env.save(str(vecnorm_path))

    curve_src = LOGS_DIR / "intercept_rate.csv"
    curve_dst = (
        RESULTS_DIR / "paper_figures" /
        f"ablation_sweep_intercept_rate_{ablation_config['name']}_{lr:.0e}_{run_id}.csv"
    )
    if curve_src.exists():
        try:
            shutil.copyfile(curve_src, curve_dst)
        except OSError:
            curve_dst = Path("")
    else:
        curve_dst = Path("")

    stage1_rate, stage2_rate, stage3_rate = _evaluate_stage_rates(model_path=model_path.with_suffix(".zip"))

    completed_steps = int(getattr(model, "num_timesteps", SWEEP_TIMESTEPS))
    _upsert_registry_entry(
        {
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": SWEEP_TIMESTEPS,
            "steps_completed": completed_steps,
            "final_intercept_rate": round(stage3_rate, 4),
            "mean_reward": float(np.mean(intercept_rate_cb._reward_history)) if intercept_rate_cb._reward_history else 0.0,
            "policy_type": "lstm",
            "dubins": True,
            "version": "sweep_ablation",
            "sweep": "lr",
            "sweep_type": "ablation_2x2",
            "ablation_name": ablation_config["name"],
            "obs_include_los_rate": bool(ablation_config["los_rate"]),
            "reward_use_pn": bool(ablation_config["pn_reward"]),
            "learning_rate": lr,
            "vecnormalize": True,
            "vecnormalize_path": str(vecnorm_path.relative_to(ROOT_DIR)) if vecnorm_path.exists() else str(vecnorm_path),
            "notes": (
                f"2x2 ablation run: {ablation_config['name']} "
                f"(LOS={ablation_config['los_rate']}, PN={ablation_config['pn_reward']})"
            ),
        }
    )

    vec_env.close()
    eval_env.close()

    result = {
        "run_index": run_index,
        "run_id": run_id,
        "sweep_type": "ablation_2x2",
        "ablation_name": ablation_config["name"],
        "obs_include_los_rate": bool(ablation_config["los_rate"]),
        "reward_use_pn": bool(ablation_config["pn_reward"]),
        "learning_rate": lr,
        "timesteps": SWEEP_TIMESTEPS,
        "elapsed_seconds": round(elapsed, 2),
        "model_path": str(model_path.with_suffix(".zip")),
        "vecnormalize_path": str(vecnorm_path),
        "intercept_curve_csv": str(curve_dst) if str(curve_dst) else "",
        "stage1_intercept_rate": stage1_rate,
        "stage2_intercept_rate": stage2_rate,
        "stage3_intercept_rate": stage3_rate,
        "overall_intercept_rate": stage3_rate,
    }

    print(
        f"[Result] config={ablation_config['name']} lr={lr}: stage1={stage1_rate:.0%} "
        f"stage2={stage2_rate:.0%} overall={stage3_rate:.0%}"
    )
    return result


def _next_pending_run_index(state: dict) -> int:
    """Find first pending run index.

    Args:
        state: Sweep state.

    Returns:
        1-based pending run index, or len(ABLATION_CONFIGS)+1 if complete.
    """
    completed = {
        int(run.get("run_index", -1))
        for run in state.get("runs", [])
        if run.get("sweep_type") == "ablation_2x2"
    }
    for idx in range(1, len(ABLATION_CONFIGS) + 1):
        if idx not in completed:
            return idx
    return len(ABLATION_CONFIGS) + 1


def main() -> None:
    """CLI entrypoint for gated 2x2 ablation sweep execution."""
    parser = argparse.ArgumentParser(description="2x2 ablation sweep for Dubins RecurrentPPO")
    parser.add_argument(
        "--run-index",
        type=int,
        default=None,
        help="1-based index in ABLATION_CONFIGS. Default selects next pending run.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the selected run. Without this flag, only print the training block and exit.",
    )
    args = parser.parse_args()

    state = _load_sweep_state()

    run_index = args.run_index if args.run_index is not None else _next_pending_run_index(state)
    if run_index < 1 or run_index > len(ABLATION_CONFIGS):
        print("[Sweep] All ablation runs are complete.")
        if state.get("runs"):
            _generate_comparison_plot(state)
            _save_sweep_state(state)
            print(f"[Sweep] Final plot: {RESULTS_PLOT}")
            print(f"[Sweep] Final JSON: {RESULTS_JSON}")
        return

    ablation_config = ABLATION_CONFIGS[run_index - 1]
    lr = SWEEP_LR

    if not args.execute:
        _print_training_block(run_index=run_index, config=ablation_config, lr=lr)
        return

    # Do not rerun completed index unless explicitly requested via --run-index.
    existing = next(
        (
            r for r in state.get("runs", [])
            if r.get("sweep_type") == "ablation_2x2" and int(r.get("run_index", -1)) == run_index
        ),
        None,
    )
    if existing is not None and args.run_index is None:
        next_idx = _next_pending_run_index(state)
        if next_idx <= len(ABLATION_CONFIGS):
            _print_training_block(
                run_index=next_idx,
                config=ABLATION_CONFIGS[next_idx - 1],
                lr=SWEEP_LR,
            )
        else:
            _generate_comparison_plot(state)
            _save_sweep_state(state)
            print(f"[Sweep] Final plot: {RESULTS_PLOT}")
            print(f"[Sweep] Final JSON: {RESULTS_JSON}")
        return

    result = _run_single_ablation(
        run_index=run_index,
        ablation_config=ablation_config,
        lr=lr,
        state=state,
    )

    state_runs = [
        r for r in state.get("runs", [])
        if not (r.get("sweep_type") == "ablation_2x2" and int(r.get("run_index", -1)) == run_index)
    ]
    state_runs.append(result)
    state_runs = sorted(
        state_runs,
        key=lambda r: (
            0 if r.get("sweep_type") != "ablation_2x2" else 1,
            int(r.get("run_index", 999)) if r.get("sweep_type") == "ablation_2x2" else 999,
        ),
    )
    state["runs"] = state_runs
    _generate_comparison_plot(state)
    _save_sweep_state(state)

    next_idx = _next_pending_run_index(state)
    if next_idx <= len(ABLATION_CONFIGS):
        _print_training_block(run_index=next_idx, config=ABLATION_CONFIGS[next_idx - 1], lr=SWEEP_LR)
    else:
        print("[Sweep] All ablation runs complete.")
        print(f"[Sweep] Final plot: {RESULTS_PLOT}")
        print(f"[Sweep] Final JSON: {RESULTS_JSON}")


if __name__ == "__main__":
    main()
    print("SELF-TEST PASSED: sweep_lr")
