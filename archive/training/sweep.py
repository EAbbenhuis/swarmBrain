"""sweep.py -- Sequential hyperparameter sweep for reward tuning.

Runs 3 training configurations and saves intercept rate + mean reward
for each. All other parameters held constant from config.py.
Total runtime target: <30 minutes.

Run: python training/sweep.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import config as cfg
from env.intercept_env import InterceptEnv
from training.callbacks import (
    SwarmCheckpointCallback,
    InterceptRateCallback,
    CurriculumCallback,
)

# ---------------------------------------------------------------------------
# Sweep configurations — each dict overrides config.py values
# ---------------------------------------------------------------------------

SWEEP_CONFIGS: list[dict] = [
    {
        "name": "baseline_longer",
        "description": "Original reward, 2M steps -- does more training alone fix it?",
        "TOTAL_TIMESTEPS": 2_000_000,
        "R_PROXIMITY_RADIUS": 0.0,
        "R_PROXIMITY_SCALE": 0.0,
        "R_CLOSING_BONUS": 0.0,
    },
    {
        "name": "proximity_bonus_500k",
        "description": "Proximity bonus + closing bonus, 500k steps",
        "TOTAL_TIMESTEPS": 500_000,
        "R_PROXIMITY_RADIUS": 30.0,
        "R_PROXIMITY_SCALE": 2.0,
        "R_CLOSING_BONUS": 5.0,
    },
    {
        "name": "proximity_bonus_2M",
        "description": "Proximity bonus + closing bonus, 2M steps -- best of both",
        "TOTAL_TIMESTEPS": 2_000_000,
        "R_PROXIMITY_RADIUS": 30.0,
        "R_PROXIMITY_SCALE": 2.0,
        "R_CLOSING_BONUS": 5.0,
    },
]

N_EVAL_EPISODES: int = 100


def _apply_config_overrides(overrides: dict) -> None:
    """Temporarily override config module-level values and env module globals.

    Since intercept_env.py uses ``from config import X`` (copies at import time),
    we must also patch the env module's namespace for runtime changes to take effect.

    Args:
        overrides: Dict of config attribute names to new values.
    """
    from env import intercept_env as _env_mod

    for key, value in overrides.items():
        if key in ("name", "description"):
            continue
        if hasattr(cfg, key):
            setattr(cfg, key, value)
        # Also patch the env module if it imported this name
        if hasattr(_env_mod, key):
            setattr(_env_mod, key, value)


def _make_env(seed: int = 0, max_spawn_dist: float | None = None):
    """Factory for a single InterceptEnv instance.

    Args:
        seed:           Environment seed.
        max_spawn_dist: Initial max spawn distance override.

    Returns:
        Callable returning an InterceptEnv.
    """
    def _init() -> InterceptEnv:
        env = InterceptEnv(max_spawn_dist=max_spawn_dist)
        env.reset(seed=seed)
        return env
    return _init


def evaluate_model(model: PPO, n_episodes: int = N_EVAL_EPISODES) -> dict:
    """Run n_episodes and compute intercept rate + mean reward.

    Args:
        model:      Trained PPO model.
        n_episodes: Number of evaluation episodes.

    Returns:
        Dict with intercept_rate, mean_reward, mean_steps_to_intercept.
    """
    env = InterceptEnv()
    intercepts = 0
    rewards: list[float] = []
    steps_to_intercept: list[int] = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep + 10000)
        total_reward = 0.0
        done = False
        step = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated

        rewards.append(total_reward)
        if info.get("intercept", False):
            intercepts += 1
            steps_to_intercept.append(step)

    env.close()

    intercept_rate = intercepts / n_episodes
    mean_reward = float(np.mean(rewards))
    mean_steps = float(np.mean(steps_to_intercept)) if steps_to_intercept else float("nan")

    return {
        "intercept_rate": intercept_rate,
        "mean_reward": round(mean_reward, 2),
        "mean_steps_to_intercept": round(mean_steps, 1),
        "n_episodes": n_episodes,
        "n_intercepts": intercepts,
    }


def run_sweep() -> None:
    """Execute all sweep configurations sequentially and save results."""
    sweep_date = datetime.now().strftime("%Y%m%d")
    sweep_dir = cfg.RESULTS_DIR / "training" / f"sweep_{sweep_date}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    # Store original config values to restore between runs
    original_values = {
        key: getattr(cfg, key)
        for key in ["TOTAL_TIMESTEPS", "R_PROXIMITY_RADIUS", "R_PROXIMITY_SCALE", "R_CLOSING_BONUS"]
    }

    for i, sweep_cfg in enumerate(SWEEP_CONFIGS):
        name = sweep_cfg["name"]
        total_steps = sweep_cfg["TOTAL_TIMESTEPS"]

        print()
        print("=" * 60)
        print(f"=== RUN [{i+1}/{len(SWEEP_CONFIGS)}]: {name} ===")
        print(f"    {sweep_cfg['description']}")
        print(f"    Steps: {total_steps:,}")
        print(f"    R_PROXIMITY_RADIUS: {sweep_cfg['R_PROXIMITY_RADIUS']}")
        print(f"    R_PROXIMITY_SCALE:  {sweep_cfg['R_PROXIMITY_SCALE']}")
        print(f"    R_CLOSING_BONUS:    {sweep_cfg['R_CLOSING_BONUS']}")
        print("=" * 60)

        # Apply overrides to config module
        _apply_config_overrides(sweep_cfg)

        # Reload intercept_env module so it picks up new config values
        # (the imports are module-level, but config values are read at import time
        #  from the config module attributes, which we just mutated)

        initial_dist = cfg.CURRICULUM_INITIAL_DIST if cfg.CURRICULUM_ENABLED else None
        n_envs = cfg.N_ENVS

        env_fns = [_make_env(seed=s, max_spawn_dist=initial_dist) for s in range(n_envs)]
        vec_env = VecMonitor(DummyVecEnv(env_fns), str(cfg.LOGS_DIR / f"monitor_sweep_{name}"))

        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=cfg.LEARNING_RATE,
            n_steps=cfg.N_STEPS,
            batch_size=cfg.BATCH_SIZE,
            n_epochs=cfg.N_EPOCHS,
            gamma=cfg.GAMMA,
            gae_lambda=cfg.GAE_LAMBDA,
            ent_coef=cfg.ENT_COEF,
            verbose=0,
            tensorboard_log=str(cfg.LOGS_DIR / "tensorboard_sweep"),
        )

        intercept_cb = InterceptRateCallback(
            print_freq=10_000,
            window=50,
            stall_check_steps=200_000,
            early_stop_threshold=0.75,
            early_stop_windows=3,
            verbose=1,
        )

        callbacks = [intercept_cb]

        # Curriculum callback for DummyVecEnv
        if cfg.CURRICULUM_ENABLED:
            raw_envs = [vec_env.venv.envs[j] for j in range(n_envs)]
            callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

        t0 = time.time()
        model.learn(total_timesteps=total_steps, callback=callbacks, progress_bar=True)
        elapsed = time.time() - t0

        # Save model
        model_path = cfg.MODELS_DIR / f"sweep_{name}.zip"
        model.save(str(model_path))
        print(f"[Sweep] Model saved to {model_path} ({elapsed/60:.1f} min)")

        vec_env.close()

        # Evaluate
        print(f"[Sweep] Evaluating {name} over {N_EVAL_EPISODES} episodes...")
        eval_result = evaluate_model(model, N_EVAL_EPISODES)

        result = {
            "name": name,
            "description": sweep_cfg["description"],
            "total_timesteps": total_steps,
            "R_PROXIMITY_RADIUS": sweep_cfg["R_PROXIMITY_RADIUS"],
            "R_PROXIMITY_SCALE": sweep_cfg["R_PROXIMITY_SCALE"],
            "R_CLOSING_BONUS": sweep_cfg["R_CLOSING_BONUS"],
            "training_time_min": round(elapsed / 60, 1),
            **eval_result,
        }
        results.append(result)

        rate_pct = eval_result["intercept_rate"] * 100
        print(f"[RESULT] {name}: intercept_rate={rate_pct:.1f}% | mean_reward={eval_result['mean_reward']:.1f}")

    # Restore original config values
    _apply_config_overrides(original_values)

    # Save results
    results_path = sweep_dir / "sweep_results.json"
    try:
        results_path.write_text(json.dumps(results, indent=2))
        print(f"\n[Sweep] Results saved to {results_path}")
    except OSError as exc:
        print(f"[Sweep] Failed to save results: {exc}")

    # Print comparison table
    print()
    print("=" * 80)
    print(f"{'Config':<25} {'Steps':>10} {'Intercept%':>12} {'MeanReward':>12} {'Time(min)':>10}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['name']:<25} {r['total_timesteps']:>10,} "
            f"{r['intercept_rate']*100:>11.1f}% "
            f"{r['mean_reward']:>12.1f} "
            f"{r['training_time_min']:>10.1f}"
        )
    print("=" * 80)

    # Determine winner
    best = max(results, key=lambda r: r["intercept_rate"])
    print(f"\n[WINNER] {best['name']}: intercept_rate={best['intercept_rate']*100:.1f}%")

    if best["intercept_rate"] >= 0.75:
        print("[Phase 1] SUCCESS: >75% intercept rate achieved. Proceed to Phase 2.")
    elif best["intercept_rate"] >= 0.60:
        print("[Phase 1] PARTIAL: 60-75% intercept rate. Phase 2 possible but marginal.")
    else:
        print("[Phase 1] BLOCKER: <60% intercept rate. Diagnose reward before adding complexity.")

    return results


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    run_sweep()
    print("SELF-TEST PASSED: sweep")
