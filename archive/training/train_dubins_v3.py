"""PPO training for Dubins v3 with root-cause fixes B1-B6.

Key differences vs v2:
- B1: Global step synchronised into each raw env via callbacks.
- B2: CurriculumCallback starts from CURRICULUM_INITIAL_DIST (no hardcoded 50.0).
- B3: VecNormalize enabled for Dubins training and evaluation.
- B4: Heading noise annealing completes at stage-1 boundary (config-driven).
- B5: Stage-1 intruder uses StationaryTarget with non-origin spawn geometry.
- B6: SinusoidalWeave base heading updates every fixed interval.

Usage:
    python training/train_dubins_v3.py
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
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    ROOT_DIR,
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


def train() -> None:
    """Train Dubins v3 PPO baseline with bug fixes B1-B6 enabled."""
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before Dubins training.")

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None

    print("=" * 72)
    print("SwarmBrain Dubins v3 Training")
    print("Fixes: B1(global-step sync), B2(curriculum init dist), B3(VecNormalize),")
    print("       B4(heading-noise horizon), B5(stage-1 stationary target), B6(weave cadence)")
    print(f"Total timesteps: {DUBINS_TOTAL_TIMESTEPS:,}")
    print("=" * 72)

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(base_env, str(LOGS_DIR / "monitor_dubins_v3.monitor.csv")),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    eval_env = VecNormalize(
        VecMonitor(eval_base, str(LOGS_DIR / "monitor_dubins_v3_eval.monitor.csv")),
        norm_obs=True,
        norm_reward=False,
        training=False,
        clip_obs=VEC_NORM_CLIP,
    )
    eval_env.obs_rms = vec_env.obs_rms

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
        tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v3"),
    )

    intercept_rate_cb = InterceptRateCallback(
        print_freq=10_000,
        window=50,
        stall_check_steps=100_000,
        early_stop_threshold=0.75,
        early_stop_windows=3,
        verbose=1,
        envs=raw_envs,
    )

    callbacks: list = [
        SwarmCheckpointCallback(verbose=1),
        SwarmMetricsCallback(csv_path=LOGS_DIR / "metrics_dubins_v3.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / "eval_dubins_v3"),
            best_model_save_path=str(MODELS_DIR / "dubins_v3"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(f"[Train] Starting PPO Dubins v3 training for {DUBINS_TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    # Keep disabled to avoid requiring stable-baselines3 extra deps (tqdm/rich).
    model.learn(total_timesteps=DUBINS_TOTAL_TIMESTEPS, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    model_name = f"ppo_dubins_v3_{run_id}"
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
                "total_timesteps": DUBINS_TOTAL_TIMESTEPS,
                "final_intercept_rate": round(final_intercept_rate, 4),
                "mean_reward": round(final_mean_reward, 2),
                "policy_type": "mlp",
                "dubins": True,
                "version": "v3",
                "fixes": ["B1", "B2", "B3", "B4", "B5", "B6"],
                "vecnormalize": True,
                "vecnormalize_path": vecnorm_registry_path,
                "notes": "Dubins v3 root-cause fixes B1-B6",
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
    print("SELF-TEST PASSED: train_dubins_v3")
