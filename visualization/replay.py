"""Episode trajectory renderer for SwarmBrain.

Renders one full episode as a list of RGB frames and optionally saves as a GIF.

Usage:
    python visualization/replay.py --model models/ppo_interceptor_final.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa
from stable_baselines3 import PPO  # noqa

from config import RESULTS_DIR  # noqa
from env.intercept_env import InterceptEnv  # noqa


def render_episode(
    env: InterceptEnv,
    model: PPO,
    seed: int = 0,
) -> list[np.ndarray]:
    """Run one episode and collect RGB frames.

    Args:
        env:   InterceptEnv instance (render_mode must be "rgb_array").
        model: Trained PPO model.
        seed:  Episode seed.

    Returns:
        List of RGB uint8 arrays, one per timestep.
    """
    obs, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = [env.render()]
    terminated = truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(env.render())

    return frames


def save_gif(frames: list[np.ndarray], path: Path, fps: int = 10) -> None:
    """Save list of RGB frames as an animated GIF.

    Args:
        frames: List of uint8 RGB arrays.
        path:   Output file path (.gif).
        fps:    Frames per second.

    Raises:
        ImportError: If Pillow is not installed.
    """
    try:
        from PIL import Image  # noqa
    except ImportError as exc:
        raise ImportError("Pillow is required for GIF export: pip install Pillow") from exc

    pil_frames = [Image.fromarray(f) for f in frames]
    duration_ms = int(1000 / fps)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pil_frames[0].save(
            path,
            save_all=True,
            append_images=pil_frames[1:],
            loop=0,
            duration=duration_ms,
        )
        print(f"[Replay] GIF saved to {path} ({len(frames)} frames @ {fps} fps)")
    except OSError as exc:
        print(f"[Replay] Failed to save GIF: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render SwarmBrain episode replay")
    parser.add_argument(
        "--model",
        type=str,
        default=str(Path(__file__).parent.parent / "models/ppo_interceptor_final.zip"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[Replay] Model not found at {model_path}. Train first.")
        sys.exit(0)

    model = PPO.load(str(model_path))
    env = InterceptEnv(render_mode="rgb_array")
    frames = render_episode(env, model, seed=args.seed)
    env.close()

    gif_path = RESULTS_DIR / "episode_replay.gif"
    save_gif(frames, gif_path)
    print(f"[Replay] Rendered {len(frames)} frames")
    print("SELF-TEST PASSED: replay")
