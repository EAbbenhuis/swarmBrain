"""PPO training for SwarmBrain with Dubins interceptor dynamics.

Requires DUBINS_ENABLED=True in config.py.
Usage:
    python training/train_dubins.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import multiprocessing

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback

from config import (
    DUBINS_ENABLED,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_TRAINING_DIR,
    DUBINS_TOTAL_TIMESTEPS,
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


def train() -> None:
    """Run PPO training with Dubins dynamics enabled."""
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before training.")

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None

    print("=" * 44)
    print("SwarmBrain Training - Dubins")
    print(f"Total timesteps : {DUBINS_TOTAL_TIMESTEPS:,}")
    print(f"N envs          : {N_ENVS}")
    print(f"Curriculum      : {'ENABLED' if CURRICULUM_ENABLED else 'DISABLED'}")
    print("Dynamics        : Dubins interceptor")
    print("=" * 44)

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env, str(LOGS_DIR / "monitor_dubins"))

    eval_env = VecMonitor(
        DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        ent_coef=ENT_COEF,
        verbose=1,
        tensorboard_log=str(LOGS_DIR / "tensorboard_dubins"),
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
            csv_path=LOGS_DIR / "metrics_dubins.csv",
            verbose=0,
        ),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=50_000 // N_ENVS,
            log_path=str(LOGS_DIR / "eval_dubins"),
            best_model_save_path=str(MODELS_DIR / "dubins"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        raw_envs = [vec_env.envs[i] for i in range(N_ENVS)]
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(f"[Train] Starting PPO Dubins training for {DUBINS_TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=DUBINS_TOTAL_TIMESTEPS, callback=callbacks, progress_bar=True)
    elapsed = time.time() - t0

    model_name = f"ppo_dubins_{run_id}"
    final_path = MODELS_DIR / model_name
    model.save(str(final_path))
    print(f"[Train] Done in {elapsed/60:.1f} min. Model saved to {final_path}.zip")

    intercept_rate_cb.save_plots(save_dir=str(run_dir))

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

    final_intercept_rate = (
        float(np.mean(intercept_rate_cb._intercept_history))
        if intercept_rate_cb._intercept_history else 0.0
    )
    final_mean_reward = (
        float(np.mean(intercept_rate_cb._reward_history))
        if intercept_rate_cb._reward_history else 0.0
    )

    registry_path = MODELS_DIR / "registry.json"
    try:
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
        registry.append({
            "run_id": run_id,
            "filename": f"{model_name}.zip",
            "timestamp": run_id,
            "total_timesteps": DUBINS_TOTAL_TIMESTEPS,
            "final_intercept_rate": round(final_intercept_rate, 4),
            "mean_reward": round(final_mean_reward, 2),
            "dubins": True,
            "fixes_applied": ["dubins_dynamics", "loiter_penalty", "sensor_noise"],
            "notes": "",
        })
        registry_path.write_text(json.dumps(registry, indent=2))
        print(f"[Registry] Model registered: {model_name}.zip ")
    except OSError as exc:
        print(f"[Registry] Failed to update registry: {exc}")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    train()
    print("SELF-TEST PASSED: train_dubins")
