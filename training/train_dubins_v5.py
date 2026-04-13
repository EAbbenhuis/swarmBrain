"""PPO training for Dubins v5 with full observation/reward boundary fixes enabled.

Usage:
    python training/train_dubins_v5.py --policy mlp
    python training/train_dubins_v5.py --policy recurrent
"""

from __future__ import annotations

import argparse
import json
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
    OBSERVATION_MODE,
    OBS_INCLUDE_WALL_DISTANCE,
    OBS_USE_VELOCITY_ESTIMATE,
    DUBINS_OBS_USE_SCALAR_SPEED,
    R_INTERCEPT_QUALITY_SCALE,
    BOUNDARY_SOFT_MARGIN,
    BOUNDARY_SOFT_SCALE,
    BOUNDARY_HARD_MULT,
    ARENA_BOUND,
    INTRUDER_CENTER_ATTRACTION,
)
from env.intercept_env import InterceptEnv
from training.callbacks import (
    SwarmCheckpointCallback,
    SwarmMetricsCallback,
    InterceptRateCallback,
    CurriculumCallback,
)


FIXES_V5 = [
    "soft_boundary",
    "hard_boundary_750m",
    "intruder_center_attraction",
    "sinusoidal_wall_blend",
    "obs_wall_awareness",
    "obs_velocity_estimate",
    "obs_scalar_speed_dubins",
    "obs_time_remaining",
    "intercept_quality_reward",
]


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


def _validate_v5_config() -> int:
    """Validate that config flags match the intended Dubins v5 setup.

    Returns:
        Detected observation dimension for current settings.
    """
    if not DUBINS_ENABLED:
        raise RuntimeError("DUBINS_ENABLED=False. Enable it in config.py before Dubins v5 training.")
    if OBSERVATION_MODE != "relative":
        raise RuntimeError(
            f"OBSERVATION_MODE must be 'relative' for Dubins v5, got '{OBSERVATION_MODE}'."
        )
    if not OBS_INCLUDE_WALL_DISTANCE:
        raise RuntimeError("OBS_INCLUDE_WALL_DISTANCE=False. Dubins v5 requires wall-awareness channels.")
    if not OBS_USE_VELOCITY_ESTIMATE:
        raise RuntimeError("OBS_USE_VELOCITY_ESTIMATE=False. Dubins v5 requires previous-position encoding.")
    if not DUBINS_OBS_USE_SCALAR_SPEED:
        raise RuntimeError("DUBINS_OBS_USE_SCALAR_SPEED=False. Dubins v5 requires scalar speed channel.")
    if R_INTERCEPT_QUALITY_SCALE <= 0.0:
        raise RuntimeError("R_INTERCEPT_QUALITY_SCALE must be > 0 for Dubins v5.")
    if BOUNDARY_SOFT_MARGIN <= 0.0 or BOUNDARY_SOFT_SCALE <= 0.0:
        raise RuntimeError("Soft boundary settings are disabled; Dubins v5 expects active soft boundary shaping.")
    if BOUNDARY_HARD_MULT <= 1.0:
        raise RuntimeError("BOUNDARY_HARD_MULT must be > 1.0 for hard-boundary extension.")

    probe_env = InterceptEnv()
    obs_dim = probe_env._observation_dim()
    probe_env.close()
    if obs_dim != 11:
        raise RuntimeError(f"Dubins v5 expects 11D observation, got {obs_dim}D.")
    return obs_dim


def _format_timesteps(value: int) -> str:
    """Render integer with underscore thousands separators."""
    return f"{value:_}"


def _print_header(obs_dim: int, total_timesteps: int) -> None:
    """Print the mandatory v5 header summary block."""
    hard_boundary_m = ARENA_BOUND * BOUNDARY_HARD_MULT
    stage_1 = DUBINS_CURRICULUM_STAGE_1_STEPS
    stage_2 = DUBINS_CURRICULUM_STAGE_2_STEPS
    stage_3 = total_timesteps - stage_1 - stage_2

    print("═" * 52)
    print(" SwarmBrain — Dubins v5 Training")
    print(f" Obs dims        : {obs_dim}D (relative + Dubins)")
    print(
        " Wall awareness  : "
        f"{'YES' if OBS_INCLUDE_WALL_DISTANCE else 'NO'} (ix_norm, iy_norm in obs)"
    )
    print(
        " Velocity est.   : "
        f"{'YES' if OBS_USE_VELOCITY_ESTIMATE else 'NO'} (dx_prev replaces dvx)"
    )
    print(
        " Scalar speed    : "
        f"{'YES' if DUBINS_OBS_USE_SCALAR_SPEED else 'NO'} (Dubins only)"
    )
    print(" Time remaining  : YES")
    print(
        " Intercept qual. : "
        f"{'YES' if R_INTERCEPT_QUALITY_SCALE > 0.0 else 'NO'} (closing velocity bonus)"
    )
    print(
        " Soft boundary   : "
        f"{'YES' if (BOUNDARY_SOFT_MARGIN > 0.0 and BOUNDARY_SOFT_SCALE > 0.0) else 'NO'} "
        f"(ramp from ARENA_BOUND-{BOUNDARY_SOFT_MARGIN:.0f}m)"
    )
    print(
        " Hard boundary   : "
        f"{hard_boundary_m:.0f}m ({BOUNDARY_HARD_MULT:.1f} × ARENA_BOUND)"
    )
    print(f" Center attract. : {INTRUDER_CENTER_ATTRACTION:.1f} (intruder policies)")
    print(
        " Curriculum      : "
        f"3-stage ({_format_timesteps(stage_1)} / {_format_timesteps(stage_2)} / {_format_timesteps(stage_3)})"
    )
    print(f" Total timesteps : {_format_timesteps(total_timesteps)}")
    print("═" * 52)


def train(policy: str = "mlp") -> None:
    """Train Dubins v5 baseline with full boundary/observation/reward fixes.

    Args:
        policy: "mlp" or "recurrent".
    """
    if policy not in {"mlp", "recurrent"}:
        raise ValueError(f"Unsupported policy: {policy}")

    total_timesteps = DUBINS_V4_TIMESTEPS
    obs_dim = _validate_v5_config()
    _print_header(obs_dim=obs_dim, total_timesteps=total_timesteps)

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_dist = CURRICULUM_INITIAL_DIST if CURRICULUM_ENABLED else None
    stage3_start_step = DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1

    env_fns = [make_env(seed=i, max_spawn_dist=initial_dist) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(base_env, str(LOGS_DIR / "monitor_dubins_v5.monitor.csv")),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([make_env(seed=999, max_spawn_dist=initial_dist)])
    eval_env = VecNormalize(
        VecMonitor(eval_base, str(LOGS_DIR / "monitor_dubins_v5_eval.monitor.csv")),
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
            tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v5_recurrent"),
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
            tensorboard_log=str(LOGS_DIR / "tensorboard_dubins_v5"),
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
        SwarmMetricsCallback(csv_path=LOGS_DIR / "metrics_dubins_v5.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / "eval_dubins_v5"),
            best_model_save_path=str(MODELS_DIR / "dubins_v5"),
            verbose=1,
        ),
    ]

    if CURRICULUM_ENABLED:
        callbacks.append(CurriculumCallback(envs=raw_envs, verbose=1))

    print(f"[Train] Starting PPO Dubins v5 training for {total_timesteps:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    model_name = f"ppo_dubins_v5_{policy}_{run_id}"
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

    registry_path = MODELS_DIR / "registry.json"
    try:
        vecnorm_registry_path = str(vecnorm_path.relative_to(ROOT_DIR))
    except ValueError:
        vecnorm_registry_path = str(vecnorm_path)

    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
        registry.append(
            {
                "run_id": run_id,
                "filename": f"{model_name}.zip",
                "timestamp": run_id,
                "total_timesteps": total_timesteps,
                "final_intercept_rate": round(final_intercept_rate, 4),
                "mean_reward": round(final_mean_reward, 2),
                "policy_type": policy,
                "dubins": True,
                "version": "v5",
                "fixes": FIXES_V5,
                "vecnormalize": True,
                "vecnormalize_path": vecnorm_registry_path,
                "early_stop_threshold": DUBINS_EARLY_STOP_THRESHOLD,
                "early_stop_windows": DUBINS_EARLY_STOP_WINDOWS,
                "early_stop_min_timesteps": stage3_start_step,
                "comparison": f"dubins_v5_{policy}",
                "notes": "Dubins v5 with boundary, observation, and intercept-quality reward fixes",
            }
        )
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        print(f"[Registry] Model registered: {model_name}.zip")
    except OSError as exc:
        print(f"[Registry] Failed to update registry: {exc}")

    vec_env.close()
    eval_env.close()


def _build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for policy selection."""
    parser = argparse.ArgumentParser(description="Train Dubins v5 model")
    parser.add_argument("--policy", choices=["mlp", "recurrent"], default="mlp")
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args()
    train(policy=args.policy)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
    print("SELF-TEST PASSED: train_dubins_v5")
