"""Omnidirectional PPO training v2 for SwarmBrain.

Changes from v1 (train.py):
- Delta-distance progress reward (Fix B): +R_PROGRESS_SCALE per metre closed per step.
  Replaces absolute distance penalty that accumulated to ~-1000/episode vs +100 intercept.
- Rescaled reward params (Fix A): R_FUEL_SCALE 0.001→0.0001, R_INTERCEPT 100→200,
  R_BOUNDARY 50→20. See VARIABLES.md for full rationale.
- Curriculum spawning (Fix C): starts at CURRICULUM_INITIAL_DIST=60m, advances to
  CURRICULUM_MAX_DIST=400m as intercept rate exceeds CURRICULUM_THRESHOLD.
- Tuned hyperparameters (Fix D): LR 3e-4→1e-4, N_STEPS 2048→1024, BATCH_SIZE 64→256,
  N_EPOCHS 10→5, added GAMMA=0.995, ENT_COEF=0.01.
- InterceptRateCallback: live rolling intercept rate, stall warnings, early stopping at 75%.
- All hyperparameters read from config.py. No inline literals.

All parameters: config.py. Change log: VARIABLES.md. Session log: SESSION_LOG.md.

Usage:
    python training/train_omni_v2.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import multiprocessing

import numpy as np  # noqa
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    DummyVecEnv,
    VecMonitor,
    VecNormalize,
    VecFrameStack,
)
from stable_baselines3.common.callbacks import EvalCallback
from sb3_contrib import RecurrentPPO

from config import (
    ROOT_DIR,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_TRAINING_DIR,
    TOTAL_TIMESTEPS,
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
    make_run_id,
    POLICY_TYPE,
    NET_ARCH,
    LSTM_HIDDEN_SIZE,
    USE_VEC_NORMALIZE,
    VEC_NORM_CLIP,
    USE_FRAME_STACK,
    FRAME_STACK_N,
    OBSERVATION_MODE,
    REWARD_MODE,
)
from env.intercept_env import InterceptEnv
from training.callbacks import (
    SwarmCheckpointCallback,
    SwarmMetricsCallback,
    InterceptRateCallback,
    CurriculumCallback,
)


def make_env(seed: int = 0, max_spawn_dist: float | None = None):
    """Factory for a single InterceptEnv instance.

    Args:
        seed:           Environment seed.
        max_spawn_dist: Initial max spawn distance override (curriculum start).

    Returns:
        Callable returning an InterceptEnv.
    """
    def _init() -> InterceptEnv:
        env = InterceptEnv(max_spawn_dist=max_spawn_dist)
        env.reset(seed=seed)
        return env
    return _init


def _wrap_vec_env(vec_env, training: bool) -> tuple:
    """Apply VecMonitor, optional frame stacking, and VecNormalize.

    Args:
        vec_env: Base VecEnv instance.
        training: True for training env, False for eval env.

    Returns:
        Tuple of (wrapped_env, vecnorm_wrapper_or_none).
    """
    suffix = "omni_v2"
    vec_env = VecMonitor(vec_env, str(LOGS_DIR / f"monitor_{suffix}"))

    if USE_FRAME_STACK and POLICY_TYPE == "mlp":
        vec_env = VecFrameStack(vec_env, n_stack=FRAME_STACK_N)
    elif USE_FRAME_STACK and POLICY_TYPE != "mlp":
        print("[Train] USE_FRAME_STACK ignored for recurrent policy")

    vec_norm = None
    if USE_VEC_NORMALIZE:
        vec_env = VecNormalize(
            vec_env,
            norm_obs=True,
            norm_reward=training,
            training=training,
            gamma=GAMMA,
            clip_obs=VEC_NORM_CLIP,
            clip_reward=VEC_NORM_CLIP,
        )
        vec_norm = vec_env

    return vec_env, vec_norm


def train(use_subprocess: bool = True) -> None:
    """Run PPO training v2 with tuned reward shaping and curriculum.

    Args:
        use_subprocess: Use SubprocVecEnv if True, else DummyVecEnv.
    """
    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None

    print("=" * 40)
    print("SwarmBrain Omni Training v2")
    print(f"Total timesteps : {TOTAL_TIMESTEPS:,}")
    print(f"N envs          : {N_ENVS}")
    print(f"Curriculum      : {'ENABLED' if CURRICULUM_ENABLED else 'DISABLED'}")
    print(f"Reward shaping  : {REWARD_MODE}")
    print(f"Policy type     : {POLICY_TYPE}")
    print("=" * 40)

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]

    print(f"[Train] Creating {'SubprocVecEnv' if use_subprocess else 'DummyVecEnv'} with {N_ENVS} envs")
    try:
        if use_subprocess:
            vec_env = SubprocVecEnv(env_fns)
        else:
            vec_env = DummyVecEnv(env_fns)
    except Exception as exc:
        print(f"[Train] SubprocVecEnv failed ({exc}), falling back to DummyVecEnv")
        vec_env = DummyVecEnv(env_fns)

    vec_env, vec_norm = _wrap_vec_env(vec_env, training=True)

    eval_env = DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    eval_env, eval_vec_norm = _wrap_vec_env(eval_env, training=False)

    if USE_VEC_NORMALIZE and vec_norm is not None and eval_vec_norm is not None:
        eval_vec_norm.obs_rms = vec_norm.obs_rms
        eval_vec_norm.ret_rms = vec_norm.ret_rms

    if POLICY_TYPE == "recurrent":
        policy_kwargs = {
            "net_arch": NET_ARCH,
            "lstm_hidden_size": LSTM_HIDDEN_SIZE,
            "n_lstm_layers": 1,
        }
        model_cls = RecurrentPPO
        policy_name = "MlpLstmPolicy"
    elif POLICY_TYPE == "mlp":
        policy_kwargs = {"net_arch": NET_ARCH}
        model_cls = PPO
        policy_name = "MlpPolicy"
    else:
        raise ValueError(f"Unknown POLICY_TYPE: {POLICY_TYPE}")

    model = model_cls(
        policy=policy_name,
        env=vec_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        ent_coef=ENT_COEF,
        verbose=1,
        tensorboard_log=str(LOGS_DIR / "tensorboard_omni_v2"),
        policy_kwargs=policy_kwargs,
    )

    intercept_rate_cb = InterceptRateCallback(
        print_freq=10_000,
        window=50,
        stall_check_steps=100_000,
        early_stop_threshold=0.75,
        early_stop_windows=3,
        verbose=1,
    )

    callbacks: list = [
        SwarmCheckpointCallback(verbose=1),
        SwarmMetricsCallback(
            csv_path=LOGS_DIR / "metrics_omni_v2.csv",
            verbose=0,
        ),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=50_000 // N_ENVS,
            log_path=str(LOGS_DIR / "eval_omni_v2"),
            best_model_save_path=str(MODELS_DIR / "omni_v2"),
            verbose=1,
        ),
    ]

    # Curriculum callback — unwrap VecEnv to access raw envs on DummyVecEnv
    if CURRICULUM_ENABLED and not use_subprocess:
        raw_envs = [vec_env.envs[i] for i in range(N_ENVS)]
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))
    elif CURRICULUM_ENABLED:
        print("[Train] Note: CurriculumCallback skipped for SubprocVecEnv "
              "(use DummyVecEnv to enable env-method curriculum).")

    print(f"[Train] Starting PPO v2 training for {TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks, progress_bar=True)
    elapsed = time.time() - t0

    model_name = f"ppo_omni_{POLICY_TYPE}_{run_id}"
    final_path = MODELS_DIR / model_name
    model.save(str(final_path))
    print(f"[Train] Done in {elapsed/60:.1f} min. Model saved to {final_path}.zip")

    vecnorm_path = None
    if USE_VEC_NORMALIZE and isinstance(vec_env, VecNormalize):
        vecnorm_path = MODELS_DIR / f"{model_name}_vecnormalize.pkl"
        try:
            vec_env.save(str(vecnorm_path))
            print(f"[Train] VecNormalize stats saved to {vecnorm_path}")
        except OSError as exc:
            print(f"[Train] Failed to save VecNormalize stats: {exc}")

    # Save training curves to run dir
    intercept_rate_cb.save_plots(save_dir=str(run_dir))

    # Save hyperparameters snapshot to run dir
    import config as _cfg
    hyperparams = {
        k: v for k, v in vars(_cfg).items()
        if not k.startswith("_") and isinstance(v, (int, float, bool, str, list))
    }
    try:
        (run_dir / "hyperparams.json").write_text(json.dumps(hyperparams, indent=2))
        print(f"[Train] Hyperparams saved to {run_dir / 'hyperparams.json'}")
    except OSError as exc:
        print(f"[Train] Failed to save hyperparams: {exc}")

    # Copy intercept_rate.csv to run dir
    src_csv = LOGS_DIR / "intercept_rate.csv"
    if src_csv.exists():
        import shutil
        try:
            shutil.copy(src_csv, run_dir / "intercept_rate.csv")
        except OSError as exc:
            print(f"[Train] Failed to copy CSV: {exc}")

    # Compute final stats for registry
    final_intercept_rate = (
        float(np.mean(intercept_rate_cb._intercept_history))
        if intercept_rate_cb._intercept_history else 0.0
    )
    final_mean_reward = (
        float(np.mean(intercept_rate_cb._reward_history))
        if intercept_rate_cb._reward_history else 0.0
    )

    # Append to models/registry.json
    registry_path = MODELS_DIR / "registry.json"
    vecnorm_registry_path = ""
    if vecnorm_path is not None:
        try:
            vecnorm_registry_path = str(vecnorm_path.relative_to(ROOT_DIR))
        except ValueError:
            vecnorm_registry_path = str(vecnorm_path)
    try:
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
        registry.append({
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": TOTAL_TIMESTEPS,
            "final_intercept_rate": round(final_intercept_rate, 4),
            "mean_reward": round(final_mean_reward, 2),
            "policy_type": POLICY_TYPE,
            "observation_mode": OBSERVATION_MODE,
            "reward_mode": REWARD_MODE,
            "vecnormalize": bool(USE_VEC_NORMALIZE),
            "vecnormalize_path": vecnorm_registry_path,
            "fixes_applied": ["boundary_reflect", "delta_reward", "arena_aware_intruder"],
            "notes": "",
        })
        registry_path.write_text(json.dumps(registry, indent=2))
        print(f"[Registry] Model registered: {model_name}.zip "
              f"(intercept rate: {final_intercept_rate*100:.1f}%)")
    except OSError as exc:
        print(f"[Registry] Failed to update registry: {exc}")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    train(use_subprocess=False)  # DummyVecEnv enables CurriculumCallback on Windows
    print("SELF-TEST PASSED: train_omni_v2")
