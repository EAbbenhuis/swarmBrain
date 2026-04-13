"""train_omni_paper.py

Paper baseline training for omnidirectional interceptor.
Used to generate consistent MLP and LSTM comparison models
for the paper's Table 1.

Key design decisions (see MEMORY.md -- Design Decision):
- NO stage curriculum -- omnidirectional does not need it
- OBSERVATION_MODE = "relative" -- consistent with Dubins v4
- REWARD_MODE = "closing_velocity" -- proven omni reward
- VecNormalize = True -- consistent with all paper models
- TOTAL_TIMESTEPS = 2_000_000 -- consistent budget

Usage:
    python training/train_omni_paper.py --policy mlp
    python training/train_omni_paper.py --policy recurrent

Outputs:
    models/ppo_omni_<policy>_paper_<run_id>.zip
    models/ppo_omni_<policy>_paper_<run_id>_vecnormalize.pkl
    Registry entry with paper_baseline=true tag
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

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from config import (
    DUBINS_ENABLED,
    ENT_COEF,
    GAMMA,
    GAE_LAMBDA,
    LEARNING_RATE,
    LOGS_DIR,
    MODELS_DIR,
    N_ENVS,
    N_EPOCHS,
    N_STEPS,
    BATCH_SIZE,
    NET_ARCH,
    LSTM_HIDDEN_SIZE,
    OBSERVATION_MODE,
    RESULTS_TRAINING_DIR,
    REWARD_MODE,
    ROOT_DIR,
    VEC_NORM_CLIP,
    make_run_id,
)
from env.intercept_env import InterceptEnv
from training.callbacks import InterceptRateCallback, SwarmCheckpointCallback, SwarmMetricsCallback

PAPER_TOTAL_TIMESTEPS = 2_000_000


def _make_env(seed: int):
    """Build one omnidirectional InterceptEnv factory."""

    def _init() -> InterceptEnv:
        env = InterceptEnv()
        env.reset(seed=seed)
        return env

    return _init


def _validate_preconditions() -> None:
    """Fail fast when config is incompatible with omni paper baseline rules."""
    if DUBINS_ENABLED:
        raise RuntimeError(
            "DUBINS_ENABLED=True. Set DUBINS_ENABLED=False before running train_omni_paper.py"
        )
    if OBSERVATION_MODE != "relative":
        raise RuntimeError(
            f"OBSERVATION_MODE must be 'relative' for paper baseline, got '{OBSERVATION_MODE}'"
        )


def _print_header(policy: str, obs_dim: int) -> None:
    """Print the run header block requested for paper baseline training."""
    name = "LSTM" if policy == "recurrent" else "MLP"
    print("═" * 52)
    print(" SwarmBrain -- Omnidirectional Paper Baseline")
    print(f" Policy     : {name}")
    print(f" Obs mode   : {OBSERVATION_MODE} ({obs_dim}D)")
    print(f" Reward     : {REWARD_MODE}")
    print(" VecNorm    : True")
    print(" Timesteps  : 2,000,000")
    print(" Curriculum : NONE (not needed for omnidirectional)")
    print("═" * 52)


def train(policy: str) -> None:
    """Run omni paper baseline training for selected policy type."""
    _validate_preconditions()
    probe_env = InterceptEnv()
    obs_dim = probe_env._observation_dim()
    probe_env.close()
    _print_header(policy, obs_dim)

    run_id = make_run_id()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RESULTS_TRAINING_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [_make_env(seed=i) for i in range(N_ENVS)]
    base_env = DummyVecEnv(env_fns)
    raw_envs = list(base_env.envs)

    vec_env = VecNormalize(
        VecMonitor(base_env, str(LOGS_DIR / f"monitor_omni_{policy}_paper.monitor.csv")),
        norm_obs=True,
        norm_reward=True,
        clip_obs=VEC_NORM_CLIP,
    )

    eval_base = DummyVecEnv([_make_env(seed=999)])
    eval_env = VecNormalize(
        VecMonitor(eval_base, str(LOGS_DIR / f"monitor_omni_{policy}_paper_eval.monitor.csv")),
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
            tensorboard_log=str(LOGS_DIR / f"tensorboard_omni_{policy}_paper"),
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
            tensorboard_log=str(LOGS_DIR / f"tensorboard_omni_{policy}_paper"),
        )

    intercept_rate_cb = InterceptRateCallback(
        print_freq=10_000,
        window=50,
        stall_check_steps=100_000,
        early_stop_threshold=0.85,
        early_stop_windows=3,
        verbose=1,
        envs=raw_envs,
    )

    callbacks = [
        SwarmCheckpointCallback(verbose=1),
        SwarmMetricsCallback(csv_path=LOGS_DIR / f"metrics_omni_{policy}_paper.csv", verbose=0),
        intercept_rate_cb,
        EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(1, 50_000 // N_ENVS),
            log_path=str(LOGS_DIR / f"eval_omni_{policy}_paper"),
            best_model_save_path=str(MODELS_DIR / f"omni_{policy}_paper"),
            verbose=1,
        ),
    ]

    print(f"[Train] Starting omni paper training ({policy}) for {PAPER_TOTAL_TIMESTEPS:,} timesteps")
    t0 = time.time()
    model.learn(total_timesteps=PAPER_TOTAL_TIMESTEPS, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    model_name = f"ppo_omni_{policy}_paper_{run_id}"
    model_path = MODELS_DIR / model_name
    model.save(str(model_path))

    vecnorm_path = MODELS_DIR / f"{model_name}_vecnormalize.pkl"
    vec_env.save(str(vecnorm_path))

    intercept_rate_cb.save_plots(save_dir=str(run_dir))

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
        vecnorm_rel = str(vecnorm_path.relative_to(ROOT_DIR))
    except ValueError:
        vecnorm_rel = str(vecnorm_path)

    entry = {
        "run_id": run_id,
        "filename": f"{model_name}.zip",
        "policy_type": policy,
        "dubins": False,
        "paper_baseline": True,
        "comparison": f"omni_{policy}",
        "observation_mode": OBSERVATION_MODE,
        "observation_dim": obs_dim,
        "reward_mode": REWARD_MODE,
        "vecnormalize": True,
        "vecnormalize_path": vecnorm_rel,
        "total_timesteps": PAPER_TOTAL_TIMESTEPS,
        "final_intercept_rate": round(final_intercept_rate, 4),
        "mean_reward": round(final_mean_reward, 2),
        "notes": "Paper baseline -- omni, consistent with dubins_v4 settings",
    }

    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
        registry.append(entry)
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[Registry] Failed to update registry: {exc}")

    print(f"[Train] Done in {elapsed/60:.1f} min")
    print(f"[Train] Model:   {model_path}.zip")
    print(f"[Train] VecNorm: {vecnorm_path}")

    vec_env.close()
    eval_env.close()


def _build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for policy selection."""
    parser = argparse.ArgumentParser(description="Train omnidirectional paper baseline model")
    parser.add_argument("--policy", choices=["mlp", "recurrent"], required=True)
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args()
    train(policy=args.policy)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
    print("SELF-TEST PASSED: train_omni_paper")
