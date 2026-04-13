"""Tests for env/intercept_env.py.

Runs gymnasium env_checker and three explicit scenario tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.intercept_env import InterceptEnv
from config import INTERCEPT_RADIUS, ARENA_BOUND, BOUNDARY_HARD_MULT, MAX_THRUST


def test_env_checker():
    """gymnasium env_checker must pass with zero errors."""
    from gymnasium.utils.env_checker import check_env
    env = InterceptEnv()
    check_env(env, warn=True)  # raises on error
    env.close()


def test_reset_reproducible():
    """Same seed must produce identical initial state."""
    env = InterceptEnv()
    obs1, _ = env.reset(seed=7)
    obs2, _ = env.reset(seed=7)
    np.testing.assert_array_equal(obs1, obs2, err_msg="Same seed -> same initial obs")
    env.close()


def test_intercept_terminates():
    """Agents placed within INTERCEPT_RADIUS must terminate as intercepted on first step."""
    env = InterceptEnv()
    env.reset(seed=0)

    # Manually place interceptor directly on top of intruder (within intercept radius)
    env._state[0] = 0.0           # ix
    env._state[1] = 0.0           # iy
    env._state[4] = INTERCEPT_RADIUS * 0.5   # ex (within radius)
    env._state[5] = 0.0           # ey

    action = np.zeros(2, dtype=np.float32)
    _, _, terminated, _, info = env.step(action)
    assert terminated, "Episode must terminate when agents are within INTERCEPT_RADIUS"
    assert info["intercept"], "info['intercept'] must be True on successful intercept"
    env.close()


def test_boundary_terminates():
    """Interceptor pushed outside hard boundary must terminate promptly."""
    env = InterceptEnv()
    env.reset(seed=0)
    hard_bound = ARENA_BOUND * BOUNDARY_HARD_MULT

    # Place interceptor near hard edge, give it outward velocity
    env._state[0] = hard_bound - 1.0
    env._state[1] = 0.0
    env._state[2] = MAX_THRUST * 10.0

    # Move intruder far away so intercept does not fire
    env._state[4] = 0.0
    env._state[5] = 0.0

    action = np.array([1.0, 0.0], dtype=np.float32)  # push outward
    terminated = False
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(action)
        if terminated:
            break

    assert terminated, "Hard-boundary exit must terminate the episode within 10 steps"
    assert info.get("out_of_bounds", False), "info['out_of_bounds'] must be True"
    env.close()
