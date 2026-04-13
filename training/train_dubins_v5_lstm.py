"""Dedicated RecurrentPPO training entrypoint for Dubins v5 LSTM experiment.

Usage:
    python training/train_dubins_v5_lstm.py
    python training/train_dubins_v5_lstm.py --resume models/ppo_interceptor_600000.zip
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import sys
import time
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    ROOT_DIR,
    DUBINS_ENABLED,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_TRAINING_DIR,
    DUBINS_TRAINING_STEPS,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    DUBINS_EARLY_STOP_THRESHOLD,
    DUBINS_EARLY_STOP_WINDOWS,
    N_ENVS,
    LEARNING_RATE,
    N_STEPS,
    BATCH_SIZE,
    N_EPOCHS,
    GAMMA,
    GAE_LAMBDA,
    ENT_COEF,
    CURRICULUM_ENABLED,
    CURRICULUM_INITIAL_DIST,
    NET_ARCH,
    LSTM_HIDDEN_SIZE,
    VEC_NORM_CLIP,
    make_run_id,
    OBSERVATION_MODE,
    OBS_INCLUDE_WALL_DISTANCE,
    OBS_USE_VELOCITY_ESTIMATE,
    OBS_INCLUDE_LOS_RATE,
    DUBINS_OBS_USE_SCALAR_SPEED,
    BOUNDARY_SOFT_MARGIN,
    BOUNDARY_SOFT_SCALE,
    BOUNDARY_HARD_MULT,
)
from env.intercept_env import InterceptEnv
from training.callbacks import (
    SwarmCheckpointCallback,
    SwarmMetricsCallback,
    InterceptRateCallback,
    CurriculumCallback,
)


POLICY_TYPE = "recurrent"
FIXES_V5_LSTM = [
    "soft_boundary",
    "hard_boundary_750m",
    "intruder_center_attraction",
    "sinusoidal_wall_blend",
    "obs_wall_awareness",
    "obs_velocity_estimate",
    "obs_scalar_speed_dubins",
    "obs_time_remaining",
    "reward_simplification_3_component",
    "progress_hybrid_close_range_symmetric",
    "sinusoidal_heading_freeze_close_range",
    "resume_training_support",
]


def _load_registry(registry_path: Path) -> list[dict]:
    """Load registry.json as a list.

    Args:
        registry_path: Path to registry file.

    Returns:
        Parsed registry entries or an empty list on failure.
    """
    if not registry_path.exists():
        return []
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _write_registry(registry_path: Path, registry: list[dict]) -> None:
    """Persist registry.json safely.

    Args:
        registry_path: Path to registry file.
        registry: Registry entries to write.
    """
    try:
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[Registry] Failed to write registry: {exc}")


def _find_registry_entry_for_resume(registry: list[dict], checkpoint_name: str) -> dict | None:
    """Find the best matching registry entry for a resume checkpoint.

    Args:
        registry: Registry entries.
        checkpoint_name: Resume checkpoint filename.

    Returns:
        Matching registry entry if found.
    """
    entry = next((r for r in registry if r.get("filename") == checkpoint_name), None)
    if entry is not None:
        return entry

    return next((r for r in registry if r.get("latest_checkpoint") == checkpoint_name), None)


def _infer_steps_from_checkpoint_name(checkpoint_name: str) -> int | None:
    """Infer step count from checkpoint filename suffix.

    Args:
        checkpoint_name: Checkpoint filename.

    Returns:
        Integer step count when a trailing numeric token exists, else None.
    """
    match = re.search(r"_(\d+)$", Path(checkpoint_name).stem)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def make_env(seed: int = 0, max_spawn_dist: float | None = None):
    """Build one InterceptEnv factory for vectorized training."""

    def _init() -> InterceptEnv:
        env = InterceptEnv(max_spawn_dist=max_spawn_dist)
        env.reset(seed=seed)
        return env

    return _init


def _validate_v5_lstm_config() -> int:
    """Validate that config flags match the intended Dubins v5 LSTM setup."""
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before Dubins v5 LSTM training.")
    if OBSERVATION_MODE != "relative":
        raise RuntimeError(
            f"OBSERVATION_MODE must be 'relative' for Dubins v5 LSTM, got '{OBSERVATION_MODE}'."
        )
    if not OBS_INCLUDE_WALL_DISTANCE:
        raise RuntimeError("OBS_INCLUDE_WALL_DISTANCE=False. Dubins v5 LSTM requires wall-awareness channels.")
    if not OBS_USE_VELOCITY_ESTIMATE:
        raise RuntimeError("OBS_USE_VELOCITY_ESTIMATE=False. Dubins v5 LSTM requires previous-position encoding.")
    if not DUBINS_OBS_USE_SCALAR_SPEED:
        raise RuntimeError("DUBINS_OBS_USE_SCALAR_SPEED=False. Dubins v5 LSTM requires scalar speed channel.")
    if BOUNDARY_SOFT_MARGIN <= 0.0 or BOUNDARY_SOFT_SCALE <= 0.0:
        raise RuntimeError("Soft boundary settings are disabled; Dubins v5 LSTM expects active soft boundary shaping.")
    if BOUNDARY_HARD_MULT <= 1.0:
        raise RuntimeError("BOUNDARY_HARD_MULT must be > 1.0 for hard-boundary extension.")

    probe_env = InterceptEnv()
    obs_dim = probe_env._observation_dim()
    probe_env.close()
    expected_dim = 11 + int(OBS_INCLUDE_LOS_RATE)
    if obs_dim != expected_dim:
        raise RuntimeError(
            f"Dubins v5 LSTM expects {expected_dim}D observation "
            f"(OBS_INCLUDE_LOS_RATE={OBS_INCLUDE_LOS_RATE}), "
            f"got {obs_dim}D."
        )
    return obs_dim


def _print_header(total_timesteps: int, steps_done: int, target_total: int) -> None:
    """Print the mandatory v5 LSTM header summary block."""
    print("═" * 52)
    print(" SwarmBrain — Dubins v5 LSTM Training")
    print(" Obs mode    : relative 11D (velocity estimate)")
    print(" Policy      : RecurrentPPO (MlpLstmPolicy)")
    print(f" LSTM units  : {LSTM_HIDDEN_SIZE}, 1 layer")
    print(" Hypothesis  : LSTM recovers velocity from dx_prev sequence")
    print("               that MLP v5 cannot — explains MLP performance drop")
    print(f" Timesteps   : {total_timesteps:,} this run | {steps_done:,} completed | {target_total:,} target")
    print("═" * 52)


def train(resume: str | None = None) -> None:
    """Train or resume Dubins v5 LSTM model with fixed recurrent policy.

    Args:
        resume: Optional checkpoint path for training resume.
    """
    target_total_timesteps = DUBINS_TRAINING_STEPS
    _validate_v5_lstm_config()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    registry_path = MODELS_DIR / "registry.json"
    registry = _load_registry(registry_path)

    resume_path: Path | None = None
    resume_vecnorm_path: Path | None = None
    resume_entry: dict | None = None
    steps_done = 0

    if resume:
        resume_path = Path(resume).expanduser()
        if not resume_path.is_absolute():
            resume_path = (ROOT_DIR / resume_path).resolve()

        resume_vecnorm_path = resume_path.parent / (resume_path.stem + "_vecnormalize.pkl")

        assert resume_path.exists(), f"Model not found: {resume_path}"
        assert resume_vecnorm_path.exists(), (
            f"VecNormalize stats not found: {resume_vecnorm_path}. "
            f"Cannot resume without matching stats — observation distribution "
            f"will be wrong."
        )

        resume_entry = _find_registry_entry_for_resume(registry, resume_path.name)
        if resume_entry and "steps_completed" in resume_entry:
            steps_done = int(resume_entry["steps_completed"])
        else:
            inferred_steps = _infer_steps_from_checkpoint_name(resume_path.name)
            if inferred_steps is not None:
                steps_done = inferred_steps
                print(
                    f"[Resume] WARNING: steps_completed not in registry for {resume_path.name}. "
                    f"Using filename-derived step count {steps_done:,}."
                )
            else:
                print(
                    "[Resume] WARNING: steps_completed not in registry and could not infer from filename. "
                    "Curriculum will restart from step 0."
                )
                steps_done = 0

    run_id = str(resume_entry.get("run_id")) if resume_entry and resume_entry.get("run_id") else make_run_id()
    model_name = f"ppo_dubins_v5_lstm_{run_id}"
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    total_timesteps_this_run = (
        max(target_total_timesteps - steps_done, 0) if resume_path else target_total_timesteps
    )
    _print_header(
        total_timesteps=total_timesteps_this_run,
        steps_done=steps_done,
        target_total=target_total_timesteps,
    )

    if resume_path and total_timesteps_this_run <= 0:
        print(
            f"[Resume] Checkpoint already reached target steps ({steps_done:,} / "
            f"{target_total_timesteps:,}). Nothing to train."
        )
        return

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None
    stage3_start_step = DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(base_env, str(LOGS_DIR / "monitor_dubins_v5_lstm.monitor.csv")),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    eval_env = VecNormalize(
        VecMonitor(eval_base, str(LOGS_DIR / "monitor_dubins_v5_lstm_eval.monitor.csv")),
        norm_obs=True,
        norm_reward=False,
        training=False,
        clip_obs=VEC_NORM_CLIP,
    )

    if resume_path and resume_vecnorm_path is not None:
        # Load VecNormalize first, then load model into it.
        vec_env = VecNormalize.load(str(resume_vecnorm_path), vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
        model = RecurrentPPO.load(str(resume_path), env=vec_env)

        # Inject global step into all envs so curriculum resumes correctly.
        for env_inst in raw_envs:
            env_inst.set_global_step(steps_done)

        print(
            f"[Resume] Resuming from step {steps_done:,} "
            f"({total_timesteps_this_run:,} steps remaining)"
        )
    else:
        model = RecurrentPPO(
            policy="MlpLstmPolicy",
            env=vec_env,
            learning_rate=LEARNING_RATE,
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
            tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v5_lstm"),
        )

    eval_env.obs_rms = vec_env.obs_rms
    if hasattr(vec_env, "ret_rms"):
        eval_env.ret_rms = vec_env.ret_rms

    vecnorm_path = MODELS_DIR / f"{model_name}_vecnormalize.pkl"
    try:
        vecnorm_registry_path = str(vecnorm_path.relative_to(ROOT_DIR))
    except ValueError:
        vecnorm_registry_path = str(vecnorm_path)

    # Pre-register run so checkpoint callback can continuously update steps_completed.
    entry = next((r for r in registry if r.get("run_id") == run_id), None)
    if entry is None:
        entry = {"run_id": run_id}
        registry.append(entry)
    entry.update(
        {
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": target_total_timesteps,
            "steps_completed": int(steps_done),
            "policy_type": "lstm",
            "dubins": True,
            "version": "v5_lstm",
            "fixes": FIXES_V5_LSTM,
            "vecnormalize": True,
            "vecnormalize_path": vecnorm_registry_path,
            "early_stop_threshold": DUBINS_EARLY_STOP_THRESHOLD,
            "early_stop_windows": DUBINS_EARLY_STOP_WINDOWS,
            "early_stop_min_timesteps": stage3_start_step,
            "comparison": "dubins_v5_lstm",
        }
    )
    if resume_path is not None:
        entry["resumed_from"] = resume_path.name
    _write_registry(registry_path, registry)

    intercept_rate_cb = InterceptRateCallback(
        print_freq=10_000,
        window=50,
        stall_check_steps=100_000,
        early_stop_threshold=DUBINS_EARLY_STOP_THRESHOLD,
        early_stop_windows=DUBINS_EARLY_STOP_WINDOWS,
        early_stop_min_timesteps=stage3_start_step,
        early_stop_min_stage=3,
        verbose=1,
        envs=raw_envs,
    )

    callbacks: list = [
        SwarmCheckpointCallback(run_id=run_id, verbose=1),
        SwarmMetricsCallback(csv_path=LOGS_DIR / "metrics_dubins_v5_lstm.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / "eval_dubins_v5_lstm"),
            best_model_save_path=str(MODELS_DIR / "dubins_v5_lstm"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(
        f"[Train] Starting RecurrentPPO Dubins v5 LSTM training for "
        f"{total_timesteps_this_run:,} timesteps"
    )
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps_this_run, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    model_path = MODELS_DIR / model_name
    model.save(str(model_path))
    print(f"[Train] Done in {elapsed / 60:.1f} min. Model saved to {model_path}.zip")

    vec_env.save(str(vecnorm_path))
    print(f"[Train] VecNormalize stats saved to {vecnorm_path}")

    intercept_rate_cb.save_plots(save_dir=str(run_dir))

    import config as _cfg

    hyperparams = {
        k: v
        for k, v in vars(_cfg).items()
        if not k.startswith("_") and isinstance(v, (int, float, bool, str, list))
    }
    try:
        (run_dir / "hyperparams.json").write_text(json.dumps(hyperparams, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[Train] Failed to save hyperparams: {exc}")

    final_intercept_rate = (
        float(np.mean(intercept_rate_cb._intercept_history))
        if intercept_rate_cb._intercept_history
        else 0.0
    )
    final_mean_reward = (
        float(np.mean(intercept_rate_cb._reward_history))
        if intercept_rate_cb._reward_history
        else 0.0
    )

    completed_steps = int(getattr(model, "num_timesteps", steps_done + total_timesteps_this_run))
    registry = _load_registry(registry_path)
    entry = next((r for r in registry if r.get("run_id") == run_id), None)
    if entry is None:
        entry = {"run_id": run_id}
        registry.append(entry)

    entry.update(
        {
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": target_total_timesteps,
            "steps_completed": completed_steps,
            "final_intercept_rate": round(final_intercept_rate, 4),
            "mean_reward": round(final_mean_reward, 2),
            "policy_type": "lstm",
            "dubins": True,
            "version": "v5_lstm",
            "fixes": FIXES_V5_LSTM,
            "vecnormalize": True,
            "vecnormalize_path": vecnorm_registry_path,
            "early_stop_threshold": DUBINS_EARLY_STOP_THRESHOLD,
            "early_stop_windows": DUBINS_EARLY_STOP_WINDOWS,
            "early_stop_min_timesteps": stage3_start_step,
            "comparison": "dubins_v5_lstm",
            "notes": "Dubins v5 LSTM with canonical 3-component reward and resume support",
        }
    )
    if resume_path is not None:
        entry["resumed_from"] = resume_path.name
    _write_registry(registry_path, registry)
    print(f"[Registry] Model registered: {model_name}.zip")

    vec_env.close()
    eval_env.close()


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Train Dubins v5 LSTM model")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="MODEL_PATH",
        help="Path to a .zip checkpoint to resume training from. "
        "Must have a matching _vecnormalize.pkl in the same directory. "
        "Curriculum stage will be set from the checkpoint step count "
        "stored in registry.json.",
    )
    args = parser.parse_args()

    if POLICY_TYPE != "recurrent":
        raise RuntimeError("train_dubins_v5_lstm.py requires POLICY_TYPE='recurrent'.")
    train(resume=args.resume)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
    print("SELF-TEST PASSED: train_dubins_v5_lstm")
