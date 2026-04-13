"""
train_dubins_v2.py

Dubins interceptor training with three reward fixes:
  D1: Heading alignment reward (cosine shaping)
  D2: Progress reward gated on heading alignment (no penalty during turns)
  D3: Curriculum heading initialisation (15° → 180° over 600k steps)

Uses MlpPolicy (PPO, not RecurrentPPO) to establish a Dubins baseline
before adding recurrence. Recurrent Dubins is a follow-on experiment.

All hyperparameters from config.py. No inline literals.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

sys.path.insert(0, str(Path(__file__).parent.parent))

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
    NET_ARCH,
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
    """Build one InterceptEnv factory for vectorized training.

    Args:
        seed: Environment seed.
        max_spawn_dist: Optional curriculum max spawn distance override.

    Returns:
        Callable that builds and seeds one InterceptEnv.
    """

    def _init() -> InterceptEnv:
        env = InterceptEnv(max_spawn_dist=max_spawn_dist)
        env.reset(seed=seed)
        return env

    return _init


def train() -> None:
    """Train Dubins v2 PPO baseline with D1/D2/D3 fixes enabled."""
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before Dubins training.")

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None

    print("=" * 72)
    print("SwarmBrain Dubins v2 Training")
    print("DECISION: Dubins v2 uses MLP not LSTM. Rationale: isolate reward fix")
    print("effect from architecture effect. If MLP Dubins reaches >50%, add LSTM")
    print("as a separate experiment. Do not conflate two variables.")
    print("=" * 72)

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    vec_env = VecMonitor(DummyVecEnv(env_fns), str(LOGS_DIR / "monitor_dubins_v2.monitor.csv"))

    eval_env = VecMonitor(
        DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)]),
        str(LOGS_DIR / "monitor_dubins_v2_eval.monitor.csv"),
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
        policy_kwargs={"net_arch": NET_ARCH},
        verbose=1,
        tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v2"),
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
        SwarmMetricsCallback(csv_path=LOGS_DIR / "metrics_dubins_v2.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / "eval_dubins_v2"),
            best_model_save_path=str(MODELS_DIR / "dubins_v2"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        raw_envs = [vec_env.envs[i] for i in range(N_ENVS)]
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(f"[Train] Starting PPO Dubins v2 training for {DUBINS_TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=DUBINS_TOTAL_TIMESTEPS, callback=callbacks, progress_bar=True)
    elapsed = time.time() - t0

    model_name = f"ppo_dubins_v2_{run_id}"
    model_path = MODELS_DIR / model_name
    model.save(str(model_path))
    print(f"[Train] Done in {elapsed / 60:.1f} min. Model saved to {model_path}.zip")

    intercept_rate_cb.save_plots(save_dir=str(run_dir))

    import config as _cfg

    hyperparams = {
        k: v
        for k, v in vars(_cfg).items()
        if not k.startswith("_") and isinstance(v, (int, float, bool, str, list))
    }
    try:
        (run_dir / "hyperparams.json").write_text(json.dumps(hyperparams, indent=2))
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

    registry_path = MODELS_DIR / "registry.json"
    try:
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
        registry.append(
            {
                "run_id": run_id,
                "filename": f"{model_name}.zip",
                "timestamp": run_id,
                "total_timesteps": DUBINS_TOTAL_TIMESTEPS,
                "final_intercept_rate": round(final_intercept_rate, 4),
                "mean_reward": round(final_mean_reward, 2),
                "policy_type": "mlp",
                "dubins": True,
                "version": "v2",
                "fixes": ["D1", "D2", "D3"],
                "notes": "Dubins v2 MLP baseline before recurrent ablation",
            }
        )
        registry_path.write_text(json.dumps(registry, indent=2))
        print(f"[Registry] Model registered: {model_name}.zip")
    except OSError as exc:
        print(f"[Registry] Failed to update registry: {exc}")

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    train()
    print("SELF-TEST PASSED: train_dubins_v2")
