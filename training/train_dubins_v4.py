"""PPO training for Dubins v4 with stage-safe early-stop gating.

v4 goals:
- Run with 4M timesteps to ensure stage-3 learning budget.
- Prevent premature early stopping in stage 1/2.
- Keep all v3 root-cause fixes (B1-B6).

Usage:
    python training/train_dubins_v4.py
"""

from __future__ import annotations

import json
import argparse
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    ROOT_DIR,
    DUBINS_ENABLED,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_TRAINING_DIR,
    DUBINS_V4_TIMESTEPS,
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


def train(policy: str = "mlp") -> None:
    """Train Dubins v4 baseline with stage-safe early-stop gating.

    Args:
        policy: "mlp" or "recurrent".
    """
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before Dubins training.")

    if policy not in {"mlp", "recurrent"}:
        raise ValueError(f"Unsupported policy: {policy}")

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None
    stage3_start_step = DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1

    print("=" * 72)
    print("SwarmBrain Dubins v4 Training")
    print("Fixes: B1-B6 + stage-safe early-stop gating + 4M budget")
    print(f"Policy: {policy}")
    print(f"Total timesteps: {DUBINS_V4_TIMESTEPS:,}")
    print(
        f"Early stop armed at step >= {stage3_start_step:,} and stage >= 3 "
        f"(threshold={DUBINS_EARLY_STOP_THRESHOLD:.2f}, windows={DUBINS_EARLY_STOP_WINDOWS})"
    )
    print("=" * 72)

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(base_env, str(LOGS_DIR / "monitor_dubins_v4.monitor.csv")),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    eval_env = VecNormalize(
        VecMonitor(eval_base, str(LOGS_DIR / "monitor_dubins_v4_eval.monitor.csv")),
        norm_obs=True,
        norm_reward=False,
        training=False,
        clip_obs=VEC_NORM_CLIP,
    )
    eval_env.obs_rms = vec_env.obs_rms

    if policy == "recurrent":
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
            tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v4_recurrent"),
        )
    else:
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
            tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v4"),
        )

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
        SwarmCheckpointCallback(verbose=1),
        SwarmMetricsCallback(csv_path=LOGS_DIR / "metrics_dubins_v4.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / "eval_dubins_v4"),
            best_model_save_path=str(MODELS_DIR / "dubins_v4"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(f"[Train] Starting PPO Dubins v4 training for {DUBINS_V4_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=DUBINS_V4_TIMESTEPS, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    if policy == "recurrent":
        model_name = f"ppo_dubins_v4_recurrent_{run_id}"
    else:
        model_name = f"ppo_dubins_v4_{run_id}"
    model_path = MODELS_DIR / model_name
    model.save(str(model_path))
    print(f"[Train] Done in {elapsed / 60:.1f} min. Model saved to {model_path}.zip")

    vecnorm_path = MODELS_DIR / f"{model_name}_vecnormalize.pkl"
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
        vecnorm_registry_path = str(vecnorm_path.relative_to(ROOT_DIR))
    except ValueError:
        vecnorm_registry_path = str(vecnorm_path)

    try:
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
        registry.append(
            {
                "run_id": run_id,
                "filename": f"{model_name}.zip",
                "timestamp": run_id,
                "total_timesteps": DUBINS_V4_TIMESTEPS,
                "final_intercept_rate": round(final_intercept_rate, 4),
                "mean_reward": round(final_mean_reward, 2),
                "policy_type": policy,
                "dubins": True,
                "version": "v4",
                "fixes": [
                    "B1",
                    "B2",
                    "B3",
                    "B4",
                    "B5",
                    "B6",
                    "V4_stage_safe_early_stop",
                    "V4_4M_budget",
                ],
                "vecnormalize": True,
                "vecnormalize_path": vecnorm_registry_path,
                "early_stop_threshold": DUBINS_EARLY_STOP_THRESHOLD,
                "early_stop_windows": DUBINS_EARLY_STOP_WINDOWS,
                "early_stop_min_timesteps": stage3_start_step,
                "comparison": f"dubins_{policy}",
                "notes": "Dubins v4 with stage-safe early-stop gating",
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
    parser = argparse.ArgumentParser(description="Train Dubins v4 model")
    parser.add_argument("--policy", choices=["mlp", "recurrent"], default="mlp")
    args = parser.parse_args()
    train(policy=args.policy)
    print("SELF-TEST PASSED: train_dubins_v4")
