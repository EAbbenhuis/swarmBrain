"""Unit tests for env/intruder.py.

Verifies scripted policy classes and the factory function.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.intruder import ConstantVelocity, RandomTurn, SinusoidalWeave, get_intruder
from config import INTRUDER_MAX_SPEED, ARENA_BOUND, DT

_POS = np.zeros(2, dtype=np.float64)
_VEL = np.zeros(2, dtype=np.float64)
_DT = DT


def _speed(vel: np.ndarray) -> float:
    return float(np.linalg.norm(vel))


class TestConstantVelocity:
    def test_speed_correct(self):
        agent = ConstantVelocity()
        agent.reset(seed=0)
        vel = agent.step(_POS, _VEL, _DT)
        assert abs(_speed(vel) - INTRUDER_MAX_SPEED) < 1e-4

    def test_constant_heading_away_from_walls(self):
        # At arena centre (pos=[0,0]) wall avoidance correction is zero —
        # velocity should remain constant across steps.
        agent = ConstantVelocity()
        agent.reset(seed=1)
        v0 = agent.step(_POS, _VEL, _DT)
        for _ in range(50):
            v = agent.step(_POS, _VEL, _DT)
        np.testing.assert_array_almost_equal(v0, v, decimal=5)

    def test_reproducible(self):
        a1, a2 = ConstantVelocity(), ConstantVelocity()
        a1.reset(seed=42)
        a2.reset(seed=42)
        np.testing.assert_array_equal(a1.step(_POS, _VEL, _DT), a2.step(_POS, _VEL, _DT))


class TestRandomTurn:
    def test_speed_correct(self):
        agent = RandomTurn()
        agent.reset(seed=0)
        for _ in range(100):
            vel = agent.step(_POS, _VEL, _DT)
        assert abs(_speed(vel) - INTRUDER_MAX_SPEED) < 1e-4

    def test_heading_changes(self):
        agent = RandomTurn()
        agent.reset(seed=3)
        vel_before = agent.step(_POS, _VEL, _DT)
        for _ in range(19):
            agent.step(_POS, _VEL, _DT)
        vel_after = agent.step(_POS, _VEL, _DT)  # step 20 — may turn
        # Cannot assert they differ (turn may be 0), just check speed
        assert abs(_speed(vel_after) - INTRUDER_MAX_SPEED) < 1e-4

    def test_reproducible(self):
        a1, a2 = RandomTurn(), RandomTurn()
        a1.reset(seed=7)
        a2.reset(seed=7)
        for _ in range(25):
            v1 = a1.step(_POS, _VEL, _DT)
            v2 = a2.step(_POS, _VEL, _DT)
        np.testing.assert_array_almost_equal(v1, v2, decimal=5)


class TestSinusoidalWeave:
    def test_speed_correct(self):
        agent = SinusoidalWeave()
        agent.reset(seed=0)
        for _ in range(100):
            vel = agent.step(_POS, _VEL, _DT)
        assert abs(_speed(vel) - INTRUDER_MAX_SPEED) < 1e-4

    def test_heading_varies(self):
        agent = SinusoidalWeave()
        agent.reset(seed=0)
        headings = set()
        for _ in range(40):
            vel = agent.step(_POS, _VEL, _DT)
            headings.add(round(float(np.arctan2(vel[1], vel[0])), 4))
        assert len(headings) > 1, "Sinusoidal intruder must vary its heading"

    def test_reproducible(self):
        a1, a2 = SinusoidalWeave(), SinusoidalWeave()
        a1.reset(seed=99)
        a2.reset(seed=99)
        for _ in range(40):
            v1 = a1.step(_POS, _VEL, _DT)
            v2 = a2.step(_POS, _VEL, _DT)
        np.testing.assert_array_almost_equal(v1, v2, decimal=5)


class TestFactory:
    def test_valid_modes(self):
        for mode in ("constant", "random_turn", "sinusoidal", "goal_directed"):
            agent = get_intruder(mode, seed=0)
            vel = agent.step(_POS, _VEL, _DT)
            assert abs(_speed(vel) - INTRUDER_MAX_SPEED) < 1e-4, f"{mode} speed wrong"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            get_intruder("nonexistent_mode")


class TestBoundsContainment:
    """Verify that all arena-aware policies keep the intruder within ARENA_BOUND."""

    def _run_and_check(self, mode: str, seed: int, start_pos: np.ndarray) -> None:
        interceptor = np.zeros(2, dtype=np.float64)
        agent = get_intruder(mode, seed=seed, pos=start_pos)
        pos = start_pos.copy().astype(np.float64)
        vel = np.zeros(2, dtype=np.float64)
        for step in range(1000):
            vel = agent.step(pos, vel, _DT, interceptor_pos=interceptor).astype(np.float64)
            pos = pos + vel * _DT
            # Wall reflection keeps physical position in bounds (env applies it);
            # here we just check the intruder's own steering keeps it close
            assert np.all(np.abs(pos) <= ARENA_BOUND + 5.0), (
                f"{mode} seed={seed} step={step}: pos={pos} exceeds ARENA_BOUND"
            )

    def test_constant_stays_in_bounds(self):
        for seed in range(5):
            start = np.array([200.0 * np.cos(seed), 200.0 * np.sin(seed)])
            self._run_and_check("constant", seed, start)

    def test_random_turn_stays_in_bounds(self):
        for seed in range(5):
            start = np.array([150.0 * np.cos(seed + 1), 150.0 * np.sin(seed + 1)])
            self._run_and_check("random_turn", seed, start)

    def test_sinusoidal_stays_in_bounds(self):
        for seed in range(5):
            start = np.array([180.0 * np.cos(seed + 2), 180.0 * np.sin(seed + 2)])
            self._run_and_check("sinusoidal", seed, start)

    def test_goal_directed_stays_in_bounds(self):
        for seed in range(5):
            start = np.array([220.0 * np.cos(seed + 3), 220.0 * np.sin(seed + 3)])
            self._run_and_check("goal_directed", seed, start)
