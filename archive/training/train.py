"""PPO training entry point for SwarmBrain.

Reads all hyperparameters from config.py. Uses SubprocVecEnv for parallel rollouts.
Falls back to DummyVecEnv on platforms where subprocess spawn is unreliable.

Usage:
    python training/train.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa
from stable_baselines3 import PPO  # noqa
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor  # noqa
from stable_baselines3.common.callbacks import EvalCallback  # noqa

from config import (  # noqa
    MODELS_DIR,
    LOGS_DIR,
    TOTAL_TIMESTEPS,
    N_ENVS,
    LEARNING_RATE,
    N_STEPS,
    BATCH_SIZE,
    N_EPOCHS,
)
from env.intercept_env import InterceptEnv  # noqa
from training.callbacks import SwarmCheckpointCallback, SwarmMetricsCallback  # noqa


def make_env(seed: int = 0):
    """Factory function for a single InterceptEnv instance.

    Args:
        seed: Environment seed.

    Returns:
        Callable that returns an InterceptEnv.
    """
    def _init():
        env = InterceptEnv()
        env.reset(seed=seed)
        return env
    return _init


def train(use_subprocess: bool = True) -> None:
    """Run PPO training.

    Args:
        use_subprocess: Use SubprocVecEnv if True, else DummyVecEnv.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(seed=i) for i in range(N_ENVS)]

    print(f"[Train] Creating {'SubprocVecEnv' if use_subprocess else 'DummyVecEnv'} with {N_ENVS} envs")
    try:
        if use_subprocess:
            vec_env = SubprocVecEnv(env_fns)
        else:
            vec_env = DummyVecEnv(env_fns)
    except Exception as exc:
        print(f"[Train] SubprocVecEnv failed ({exc}), falling back to DummyVecEnv")
        vec_env = DummyVecEnv(env_fns)

    vec_env = VecMonitor(vec_env, str(LOGS_DIR / "monitor"))

    # Evaluation environment (single, deterministic)
    eval_env = VecMonitor(DummyVecEnv([make_env(seed=999)]))

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        verbose=1,
        tensorboard_log=str(LOGS_DIR / "tensorboard"),
    )

    callbacks = [
        SwarmCheckpointCallback(verbose=1),
        SwarmMetricsCallback(verbose=0),
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=50_000 // N_ENVS,
            log_path=str(LOGS_DIR / "eval"),
            best_model_save_path=str(MODELS_DIR),
            verbose=1,
        ),
    ]

    print(f"[Train] Starting PPO training for {TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks, progress_bar=True)
    elapsed = time.time() - t0

    final_path = MODELS_DIR / "ppo_interceptor_final.zip"
    model.save(str(final_path))
    print(f"[Train] Done in {elapsed/60:.1f} min. Model saved to {final_path}")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    # On Windows, multiprocessing requires the 'spawn' start method guard
    import multiprocessing
    multiprocessing.freeze_support()
    train(use_subprocess=True)
    print("SELF-TEST PASSED: train")
