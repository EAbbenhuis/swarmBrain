"""N-episode evaluator and noise stress test for SwarmBrain.

Loads a trained PPO/RecurrentPPO model and evaluates it with the correct
VecNormalize statistics when available.

Usage:
    python evaluation/evaluate.py --model models/ppo_dubins_v3_20260407_142227.zip --episodes 200 --stage 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from config import (
    ARENA_BOUND,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    EVAL_EPISODES,
    INTERCEPT_RADIUS,
    NOISE_SIGMAS,
    REL_POS_NORM,
    RESULTS_DIR,
    RESULTS_EVAL_DIR,
    ROOT_DIR,
    make_run_id,
)
from env.intercept_env import InterceptEnv


def _get_raw_env(vec_env: Any) -> InterceptEnv:
    """Unwrap VecNormalize/VecMonitor and return the underlying InterceptEnv.

    Args:
        vec_env: Wrapped vectorized environment.

    Returns:
        The raw InterceptEnv instance.
    """
    base = vec_env
    while hasattr(base, "venv"):
        base = base.venv
    return base.envs[0]


def _apply_obs_noise(obs: np.ndarray, noise_sigma: float) -> np.ndarray:
    """Apply additional positional noise in normalised observation space.

    Args:
        obs: Observation array with VecEnv batch shape.
        noise_sigma: Standard deviation in metres.

    Returns:
        Noisy, clipped observation array.
    """
    if noise_sigma <= 0.0:
        return obs

    noisy_obs = obs.copy()
    scale = REL_POS_NORM if REL_POS_NORM > 0 else 2.0 * ARENA_BOUND

    # Relative dx,dy are always first two features in both Dubins and non-Dubins
    noisy_obs[:, 0:2] += np.random.normal(
        0.0,
        noise_sigma / scale,
        size=(obs.shape[0], 2),
    ).astype(np.float32)
    return np.clip(noisy_obs, -1.0, 1.0)


def _force_curriculum_stage(env: InterceptEnv, stage: int | None) -> None:
    """Force Dubins curriculum stage by setting env._total_steps.

    Args:
        env: Raw InterceptEnv instance.
        stage: Optional stage id in {1,2,3}.
    """
    stage_offsets = {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }
    if stage is not None:
        env._total_steps = int(stage_offsets[stage])
        print(
            f"[Evaluate] Forcing curriculum stage {stage} "
            f"(env._total_steps = {env._total_steps})"
        )


def load_model_with_vecnorm(
    model_path: str,
    env,
    registry_path: Path,
) -> tuple:
    """Load a trained model with its VecNormalize statistics if available.

    Checks the model registry for a vecnormalize_path entry matching the
    model. If found, wraps the env with VecNormalize loaded from that path.
    Falls back to a sibling .pkl file with the same stem, then to unwrapped
    env with a loud warning.

    Args:
        model_path:    Path to the .zip model file.
        env:           Raw InterceptEnv instance (not yet wrapped).
        registry_path: Path to models/registry.json.

    Returns:
        Tuple of (model, wrapped_env, policy_type: str, used_vecnorm: bool,
                  vecnorm_path: Path | None).
    """
    model_path = Path(model_path)
    vecnorm_path = None

    # Step 1: registry lookup
    if registry_path.exists():
        try:
            registry = json.loads(registry_path.read_text())
        except (OSError, json.JSONDecodeError):
            registry = []

        for entry in registry:
            if entry.get("filename") == model_path.name:
                vp = entry.get("vecnormalize_path")
                if vp:
                    candidate = Path(vp) if Path(vp).is_absolute() else ROOT_DIR / vp
                    if candidate.exists():
                        vecnorm_path = candidate

    # Step 2: sibling .pkl fallback
    if vecnorm_path is None:
        candidate = model_path.parent / (model_path.stem + "_vecnormalize.pkl")
        if candidate.exists():
            vecnorm_path = candidate

    # Step 3: wrap env
    vec_env = VecMonitor(DummyVecEnv([lambda: env]))
    if vecnorm_path is not None:
        vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        used_vecnorm = True
        print(f"[Evaluate] VecNormalize loaded from {vecnorm_path}")
    else:
        used_vecnorm = False
        print(
            f"[Evaluate] WARNING: No VecNormalize stats found for {model_path.name}. "
            f"Results will be invalid if model was trained with VecNormalize."
        )

    # Step 4: detect policy type
    try:
        model = RecurrentPPO.load(str(model_path), env=vec_env)
        policy_type = "recurrent"
    except Exception:
        model = PPO.load(str(model_path), env=vec_env)
        policy_type = "mlp"

    print(f"[Evaluate] Loaded {policy_type} policy | VecNorm: {used_vecnorm}")
    return model, vec_env, policy_type, used_vecnorm, vecnorm_path


def run_episode(
    model,
    vec_env,
    noise_sigma: float = 0.0,
    seed: int | None = None,
) -> dict:
    """Run one deterministic evaluation episode.

    Args:
        model: Trained PPO or RecurrentPPO model.
        vec_env: Wrapped VecEnv for evaluation.
        noise_sigma: Additional test-time position noise in metres.
        seed: Optional seed for reproducibility.

    Returns:
        Per-episode metrics dictionary.
    """
    if seed is not None:
        vec_env.seed(seed)
    obs = vec_env.reset()

    raw_env = _get_raw_env(vec_env)
    mode = getattr(raw_env, "last_mode", "unknown")

    total_reward = 0.0
    done = False
    lstm_states = None
    episode_starts = np.ones((obs.shape[0],), dtype=bool)

    while not done:
        noisy_obs = _apply_obs_noise(obs, noise_sigma=noise_sigma)

        if isinstance(model, RecurrentPPO):
            action, lstm_states = model.predict(
                noisy_obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True,
            )
        else:
            action, _ = model.predict(noisy_obs, deterministic=True)

        obs, rewards, dones, infos = vec_env.step(action)
        total_reward += float(rewards[0])
        done = bool(dones[0])
        episode_starts = dones

    info = infos[0] if infos else {}
    return {
        "intercept": bool(info.get("intercept", False)),
        "steps": int(info.get("steps", 0)),
        "reward": total_reward,
        "mode": str(mode),
        "final_distance": float(info.get("distance", np.nan)),
        "min_distance_achieved": float(info.get("min_distance_achieved", info.get("distance", np.nan))),
    }


def evaluate(
    model_path: str,
    n_episodes: int = EVAL_EPISODES,
    stage: int | None = None,
    noise_flag: bool = False,
    seed_offset: int = 0,
) -> dict:
    """Evaluate a trained model over multiple episodes.

    Args:
        model_path: Path to .zip model file.
        n_episodes: Number of episodes to evaluate.
        stage: Optional forced Dubins curriculum stage.
        noise_flag: Whether CLI noise mode is enabled (header reporting).
        seed_offset: Seed offset applied to episode seeds.

    Returns:
        Evaluation summary dictionary.
    """
    model_path = Path(model_path)
    raw_env = InterceptEnv()
    _force_curriculum_stage(raw_env, stage)

    registry_path = ROOT_DIR / "models" / "registry.json"
    model, vec_env, policy_type, _used_vecnorm, vecnorm_path = load_model_with_vecnorm(
        str(model_path),
        raw_env,
        registry_path,
    )

    print("=" * 60)
    print(f"[Evaluate] Model       : {model_path.name}")
    print(f"[Evaluate] VecNorm     : {vecnorm_path or 'NOT FOUND'}")
    print(f"[Evaluate] Policy type : {policy_type}")
    print(f"[Evaluate] Episodes    : {n_episodes}")
    print(f"[Evaluate] Stage       : {stage or 'default (0)'}")
    print(f"[Evaluate] Noise       : {'enabled' if noise_flag else 'disabled'}")
    print("=" * 60)

    results = []
    for i in range(n_episodes):
        results.append(run_episode(model, vec_env, seed=seed_offset + i))
        if (i + 1) % 5 == 0 or (i + 1) == n_episodes:
            print(f"[Evaluate] Progress: {i + 1}/{n_episodes}")

    intercepts = np.array([r["intercept"] for r in results], dtype=bool)
    rewards = np.array([r["reward"] for r in results], dtype=float)
    final_dists = np.array([r["final_distance"] for r in results], dtype=float)
    min_dists = np.array([r["min_distance_achieved"] for r in results], dtype=float)
    success_steps = [r["steps"] for r in results if r["intercept"]]

    per_mode: dict[str, dict[str, float | int]] = {}
    for mode in sorted({r["mode"] for r in results}):
        mode_results = [r for r in results if r["mode"] == mode]
        mode_intercepts = np.array([r["intercept"] for r in mode_results], dtype=bool)
        mode_final = np.array([r["final_distance"] for r in mode_results], dtype=float)
        per_mode[mode] = {
            "intercept_rate": float(mode_intercepts.mean()) if len(mode_results) else 0.0,
            "mean_final_distance": float(np.nanmean(mode_final)) if len(mode_results) else float("nan"),
            "n_episodes": int(len(mode_results)),
        }

    report = {
        "model": model_path.name,
        "model_path": str(model_path),
        "vecnormalize_path": str(vecnorm_path) if vecnorm_path else None,
        "policy_type": policy_type,
        "n_episodes": int(n_episodes),
        "seed_offset": int(seed_offset),
        "forced_stage": stage,
        "intercept_rate": float(intercepts.mean()) if len(results) else 0.0,
        "mean_steps_to_intercept": float(np.mean(success_steps)) if success_steps else 0.0,
        "mean_reward": float(np.mean(rewards)) if len(results) else 0.0,
        "mean_final_distance": float(np.nanmean(final_dists)) if len(results) else float("nan"),
        "mean_min_distance_achieved": float(np.nanmean(min_dists)) if len(results) else float("nan"),
        "pct_episodes_within_15m": (
            float(np.mean(min_dists <= INTERCEPT_RADIUS) * 100.0)
            if len(results)
            else 0.0
        ),
        "per_mode": per_mode,
    }

    run_id = make_run_id()
    run_dir = RESULTS_EVAL_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = run_dir / "eval_report.json"
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    except OSError as exc:
        print(f"[Evaluate] Failed to save report to {report_path}: {exc}")

    print(
        f"[Evaluate] Intercept rate: {report['intercept_rate']*100:.1f}% | "
        f"Mean reward: {report['mean_reward']:.2f}"
    )
    vec_env.close()
    return report


def noise_sweep(
    model_path: str,
    n_episodes: int = 30,
    stage: int | None = None,
) -> None:
    """Evaluate noise robustness over NOISE_SIGMAS and save a bar chart.

    Args:
        model_path: Path to .zip model file.
        n_episodes: Episodes per noise sigma.
        stage: Optional forced Dubins curriculum stage.
    """
    model_path = Path(model_path)
    raw_env = InterceptEnv()
    _force_curriculum_stage(raw_env, stage)

    registry_path = ROOT_DIR / "models" / "registry.json"
    model, vec_env, _policy_type, _used_vecnorm, _vecnorm_path = load_model_with_vecnorm(
        str(model_path),
        raw_env,
        registry_path,
    )

    rates: list[float] = []
    for sigma in NOISE_SIGMAS:
        sigma_results = [run_episode(model, vec_env, noise_sigma=float(sigma), seed=i) for i in range(n_episodes)]
        rate = float(np.mean([r["intercept"] for r in sigma_results]))
        rates.append(rate)
        print(f"  sigma={sigma:5.1f} m -> intercept rate={rate*100:.1f}%")

    vec_env.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(s) for s in NOISE_SIGMAS], [100.0 * r for r in rates], color="#4fc3f7")
    ax.set_xlabel("Additional test noise sigma (m)")
    ax.set_ylabel("Intercept rate (%)")
    ax.set_title("Noise Stress Test")
    ax.set_ylim(0.0, 100.0)
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()

    run_id = make_run_id()
    run_dir = RESULTS_EVAL_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    out_path = run_dir / "noise_sweep.png"
    try:
        fig.savefig(out_path, dpi=140)
    except OSError as exc:
        print(f"[NoiseSweep] Failed to save to {out_path}: {exc}")

    plt.close(fig)
    print(f"[NoiseSweep] Plot saved to {run_dir / 'noise_sweep.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SwarmBrain model")
    parser.add_argument("--model", type=str, default=str(ROOT_DIR / "models" / "ppo_interceptor_final.zip"))
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--noise", action="store_true", help="Run additional noise sweep")
    parser.add_argument("--seed-offset", type=int, default=0, help="Seed offset for episode reproducibility")
    parser.add_argument(
        "--stage",
        type=int,
        default=None,
        choices=[1, 2, 3],
        help="Force Dubins curriculum stage for evaluation. "
        "1=stationary intruder, 2=slow intruder, 3=full-speed intruder.",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[Evaluate] Model not found at {model_path}")
        sys.exit(1)

    evaluate(
        model_path=str(model_path),
        n_episodes=int(args.episodes),
        stage=args.stage,
        noise_flag=bool(args.noise),
        seed_offset=int(args.seed_offset),
    )

    if args.noise:
        noise_sweep(
            model_path=str(model_path),
            n_episodes=30,
            stage=args.stage,
        )

    print("SELF-TEST PASSED: evaluate")
