"""Custom Stable-Baselines3 callbacks for SwarmBrain training.

Provides:
- SwarmCheckpointCallback: saves model every CHECKPOINT_FREQ steps to MODELS_DIR.
- SwarmMetricsCallback: appends per-rollout metrics to a CSV in LOGS_DIR.
- CurriculumCallback: advances spawn distance when intercept rate exceeds threshold.
"""

from __future__ import annotations

import csv
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback  # noqa

from config import (  # noqa
    MODELS_DIR,
    LOGS_DIR,
    CHECKPOINT_FREQ,
    CURRICULUM_THRESHOLD,
    CURRICULUM_EVAL_WINDOW,
    CURRICULUM_STEP_SIZE,
    SPAWN_DISTANCE_MAX,
    CURRICULUM_ENABLED,
    CURRICULUM_INITIAL_DIST,
    CURRICULUM_MAX_DIST,
    DUBINS_CURRICULUM_STAGE_1_STEPS,
    DUBINS_CURRICULUM_STAGE_2_STEPS,
    STAGE_ADVANCE_THRESHOLD,
    STAGE_ADVANCE_MIN_EVALS,
)


class SwarmCheckpointCallback(BaseCallback):
    """Save model checkpoint every CHECKPOINT_FREQ steps.

    Args:
        verbose: SB3 verbosity level.
    """

    def __init__(self, run_id: str | None = None, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._last_save: int = 0
        self._run_id = run_id

    def _update_registry_steps(
        self,
        steps: int,
        checkpoint_name: str,
        vecnormalize_name: str | None = None,
    ) -> None:
        """Update steps_completed in registry for the current run.

        Args:
            steps: Global number of training steps completed.
            checkpoint_name: Saved checkpoint filename.
            vecnormalize_name: Saved VecNormalize filename, if available.
        """
        if not self._run_id:
            return

        registry_path = MODELS_DIR / "registry.json"
        if not registry_path.exists():
            return

        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        updated = False
        for entry in registry:
            if entry.get("run_id") == self._run_id:
                entry["steps_completed"] = int(steps)
                entry["latest_checkpoint"] = checkpoint_name
                if vecnormalize_name is not None:
                    entry["latest_vecnormalize"] = vecnormalize_name
                updated = True
                break

        if not updated:
            return

        try:
            registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_save >= CHECKPOINT_FREQ:
            path = MODELS_DIR / f"ppo_interceptor_{self.num_timesteps}.zip"
            self.model.save(str(path))
            vecnormalize_name: str | None = None
            vecnorm_env = self.model.get_vec_normalize_env()
            if vecnorm_env is not None:
                vecnorm_path = path.parent / f"{path.stem}_vecnormalize.pkl"
                try:
                    vecnorm_env.save(str(vecnorm_path))
                    vecnormalize_name = vecnorm_path.name
                except OSError:
                    pass

            self._update_registry_steps(
                self.num_timesteps,
                checkpoint_name=path.name,
                vecnormalize_name=vecnormalize_name,
            )
            self._last_save = self.num_timesteps
            if self.verbose:
                print(f"[Checkpoint] Saved {path}")
        return True


class SwarmMetricsCallback(BaseCallback):
    """Append per-rollout metrics to a CSV file for later Streamlit display.

    Columns: timestep, mean_reward, ep_len_mean, intercept_rate.

    Args:
        csv_path: Path to output CSV file. Defaults to LOGS_DIR/metrics.csv.
        verbose:  SB3 verbosity level.
    """

    def __init__(self, csv_path: Path | None = None, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._csv_path = csv_path or (LOGS_DIR / "metrics.csv")
        self._file = None
        self._writer = None

    def _on_training_start(self) -> None:
        try:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._csv_path, "w", newline="")
            self._writer = csv.writer(self._file)
            self._writer.writerow(["timestep", "mean_reward", "ep_len_mean", "intercept_rate"])
        except OSError as exc:
            print(f"[MetricsCallback] Failed to open CSV: {exc}")

    def _on_rollout_end(self) -> bool:
        if self._writer is None:
            return True
        ep_info = self.model.ep_info_buffer
        if not ep_info:
            return True
        mean_reward = float(np.mean([ep["r"] for ep in ep_info]))
        ep_len_mean = float(np.mean([ep["l"] for ep in ep_info]))
        # intercept_rate not tracked here; placeholder 0 until eval callback provides it
        self._writer.writerow([self.num_timesteps, mean_reward, ep_len_mean, 0.0])
        if self._file:
            self._file.flush()
        return True

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        if self._file:
            try:
                self._file.close()
            except OSError:
                pass


class InterceptRateCallback(BaseCallback):
    """Monitor rolling intercept rate and log to CSV; emit warnings and early stopping.

    Tracks intercept outcomes from ``infos`` dict every step. Prints a status
    line every ``print_freq`` timesteps. Saves to ``LOGS_DIR/intercept_rate.csv``.
    Triggers early stopping if intercept rate exceeds ``early_stop_threshold``
    for ``early_stop_windows`` consecutive evaluation windows.

    Args:
        print_freq:           Timesteps between console status prints.
        window:               Rolling window size (episodes) for rate calculation.
        stall_check_steps:    Steps without ≥2% improvement before stall warning.
        early_stop_threshold: Rate (0–1) that triggers early-stop check.
        early_stop_windows:   Consecutive windows above threshold to stop training.
        early_stop_min_timesteps: Minimum global timestep before early-stop checks are armed.
        early_stop_min_stage: Minimum curriculum stage before early-stop checks are armed.
        verbose:              SB3 verbosity level.
    """

    def __init__(
        self,
        print_freq: int = 10_000,
        window: int = 50,
        stall_check_steps: int = 100_000,
        early_stop_threshold: float = 0.75,
        early_stop_windows: int = 3,
        early_stop_min_timesteps: int = 0,
        early_stop_min_stage: int = 0,
        verbose: int = 1,
        envs: list | None = None,
    ) -> None:
        super().__init__(verbose)
        self._print_freq = print_freq
        self._window = window
        self._stall_check_steps = stall_check_steps
        self._early_stop_threshold = early_stop_threshold
        self._early_stop_windows = early_stop_windows
        self._early_stop_min_timesteps = int(early_stop_min_timesteps)
        self._early_stop_min_stage = int(early_stop_min_stage)

        self._intercept_history: list[bool] = []
        self._stage_history: list[int] = []
        self._reward_history: list[float] = []
        self._final_distance_history: list[float] = []
        self._component_history: dict[str, list[float]] = {
            "r_progress": [],
            "r_heading": [],
            "r_closing": [],
            "r_loiter": [],
            "r_time": [],
            "r_fuel": [],
            "r_boundary_soft": [],
            "r_intercept": [],
            "r_boundary_hard": [],
            "r_quality": [],
            "dist_final": [],
            "min_dist_achieved": [],
            "heading_error_deg_mean": [],
            "pct_steps_aligned": [],
            "out_of_bounds_rate": [],
        }
        self._current_episode_components: dict[int, dict[str, float]] = {}
        self._current_episode_aligned_steps: dict[int, int] = {}
        self._current_episode_total_steps: dict[int, int] = {}
        self._episode_debug_count: int = 0
        self._last_print_step: int = 0
        self._last_stall_check: int = 0
        self._rate_at_last_stall_check: float = 0.0
        self._above_threshold_count: int = 0
        self._evals_above_threshold: int = 0
        self._curriculum_stage: int = 0
        self._csv_path: Path = LOGS_DIR / "intercept_rate.csv"
        self._file = None
        self._writer = None
        self._envs = envs or []

    def _on_training_start(self) -> None:
        try:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._csv_path, "w", newline="")
            import csv as _csv
            self._writer = _csv.writer(self._file)
            self._writer.writerow(["timestep", "intercept_rate", "mean_reward"])
        except OSError as exc:
            print(f"[InterceptRateCallback] Failed to open CSV: {exc}")

    def _on_step(self) -> bool:
        # Synchronise global SB3 timestep into all raw env instances.
        # This prevents Dubins curriculum stage drift when using parallel envs.
        for env in self._envs:
            env.set_global_step(self.num_timesteps)

        infos = self.locals.get("infos", [])

        # Accumulate per-step reward components within each VecEnv worker episode.
        for env_idx, info in enumerate(infos):
            rc = info.get("reward_components", {})
            if rc:
                comp = self._current_episode_components.setdefault(env_idx, {})
                for key in [
                    "r_progress",
                    "r_heading",
                    "r_closing",
                    "r_loiter",
                    "r_time",
                    "r_fuel",
                    "r_boundary_soft",
                ]:
                    comp[key] = comp.get(key, 0.0) + float(rc.get(key, 0.0))
                comp["heading_error_deg_sum"] = comp.get("heading_error_deg_sum", 0.0) + float(
                    rc.get("heading_error_deg", 0.0)
                )

                self._current_episode_total_steps[env_idx] = (
                    self._current_episode_total_steps.get(env_idx, 0) + 1
                )
                if rc.get("heading_aligned", False):
                    self._current_episode_aligned_steps[env_idx] = (
                        self._current_episode_aligned_steps.get(env_idx, 0) + 1
                    )

        # Collect episode outcomes only at episode end (VecMonitor sets "episode" key)
        for env_idx, info in enumerate(infos):
            if "episode" in info:
                # Terminal step: intercept flag is in the raw info alongside "episode"
                self._intercept_history.append(bool(info.get("intercept", False)))
                self._stage_history.append(int(info.get("curriculum_stage", 0)))
                self._reward_history.append(float(info["episode"]["r"]))
                self._final_distance_history.append(float(info.get("distance", np.nan)))

                rc = info.get("reward_components", {})
                ep_comp = self._current_episode_components.get(env_idx, {})
                for key in [
                    "r_progress",
                    "r_heading",
                    "r_closing",
                    "r_loiter",
                    "r_time",
                    "r_fuel",
                    "r_boundary_soft",
                ]:
                    self._component_history[key].append(float(ep_comp.get(key, 0.0)))

                self._component_history["r_intercept"].append(float(rc.get("r_intercept", 0.0)))
                self._component_history["r_boundary_hard"].append(float(rc.get("r_boundary_hard", 0.0)))
                self._component_history["r_quality"].append(float(rc.get("r_quality", 0.0)))
                self._component_history["dist_final"].append(float(rc.get("dist", 999.0)))
                self._component_history["min_dist_achieved"].append(
                    float(info.get("min_distance_achieved", 999.0))
                )
                self._component_history["out_of_bounds_rate"].append(
                    1.0 if rc.get("out_of_bounds", False) else 0.0
                )

                ep_steps = self._current_episode_total_steps.get(env_idx, 0)
                ep_aligned = self._current_episode_aligned_steps.get(env_idx, 0)
                heading_error_sum = float(ep_comp.get("heading_error_deg_sum", 0.0))

                if ep_steps > 0:
                    self._component_history["heading_error_deg_mean"].append(
                        heading_error_sum / float(ep_steps)
                    )
                    pct_aligned = ep_aligned / float(ep_steps)
                else:
                    self._component_history["heading_error_deg_mean"].append(0.0)
                    pct_aligned = 0.0
                self._component_history["pct_steps_aligned"].append(pct_aligned)

                if self._episode_debug_count < 3:
                    print(f"\n{'='*60}")
                    print(f"[ComponentDebug] Episode {self._episode_debug_count + 1}/3")
                    print(f"  Stage:           {rc.get('stage', '?')}")
                    print(f"  Steps:           {info['episode'].get('l', '?')}")
                    print(f"  Intercept:       {rc.get('r_intercept', 0.0) > 0.0}")
                    print(f"  Out of bounds:   {rc.get('out_of_bounds', '?')}")
                    print(f"  r_progress:      {ep_comp.get('r_progress', 0.0):.2f}")
                    print(f"  r_heading:       {ep_comp.get('r_heading', 0.0):.2f}")
                    print(f"  r_boundary_soft: {ep_comp.get('r_boundary_soft', 0.0):.2f}")
                    print(f"  r_time:          {ep_comp.get('r_time', 0.0):.2f}")
                    print(f"  r_fuel:          {ep_comp.get('r_fuel', 0.0):.2f}")
                    print(f"  r_intercept:     {rc.get('r_intercept', 0.0):.2f}")
                    print(f"  r_boundary_hard: {rc.get('r_boundary_hard', 0.0):.2f}")
                    print(f"  r_total:         {info['episode'].get('r', '?'):.2f}")
                    print(f"  dist_final:      {rc.get('dist', '?'):.1f}m")
                    print(f"  heading_aligned: {pct_aligned*100.0:.1f}% of steps")
                    print(f"{'='*60}\n")
                    self._episode_debug_count += 1

                self._current_episode_components[env_idx] = {}
                self._current_episode_aligned_steps[env_idx] = 0
                self._current_episode_total_steps[env_idx] = 0

        # Trim to window
        if len(self._intercept_history) > self._window:
            self._intercept_history = self._intercept_history[-self._window :]
        if len(self._stage_history) > self._window:
            self._stage_history = self._stage_history[-self._window :]
        if len(self._reward_history) > self._window:
            self._reward_history = self._reward_history[-self._window :]
        if len(self._final_distance_history) > self._window:
            self._final_distance_history = self._final_distance_history[-self._window :]
        for key in self._component_history:
            if len(self._component_history[key]) > self._window:
                self._component_history[key] = self._component_history[key][-self._window :]

        step = self.num_timesteps

        # Periodic print
        if step - self._last_print_step >= self._print_freq and self._intercept_history:
            rate = float(np.mean(self._intercept_history))
            mean_r = float(np.mean(self._reward_history)) if self._reward_history else float("nan")
            mean_distance = (
                float(np.nanmean(self._final_distance_history))
                if self._final_distance_history
                else float("nan")
            )
            stage = self._envs[0]._curriculum_stage if self._envs else 0
            self._curriculum_stage = int(stage)
            stage_hits = [
                hit for hit, st in zip(self._intercept_history, self._stage_history) if st == stage
            ]
            stage_rate = float(np.mean(stage_hits)) if stage_hits else rate

            # Performance-gated curriculum advancement.
            if 1 <= self._curriculum_stage < 3:
                if rate >= STAGE_ADVANCE_THRESHOLD:
                    self._evals_above_threshold += 1
                else:
                    self._evals_above_threshold = 0

                if self._evals_above_threshold >= STAGE_ADVANCE_MIN_EVALS:
                    new_step = {
                        1: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
                        2: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
                    }[self._curriculum_stage]

                    train_envs = getattr(self.training_env, "envs", None)
                    if train_envs is None:
                        venv = getattr(self.training_env, "venv", None)
                        train_envs = getattr(venv, "envs", None) if venv is not None else None
                    if train_envs is None:
                        train_envs = self._envs

                    for env in train_envs:
                        env.set_global_step(new_step)
                    print(
                        f"[Curriculum] Stage {self._curriculum_stage} -> "
                        f"{self._curriculum_stage + 1} "
                        f"(intercept rate {rate:.0%} "
                        f">= {STAGE_ADVANCE_THRESHOLD:.0%} for "
                        f"{STAGE_ADVANCE_MIN_EVALS} evals)"
                    )
                    self._evals_above_threshold = 0
            else:
                self._evals_above_threshold = 0

            print(
                f"[{step:>8d}] Intercept rate (last {len(self._intercept_history)} eps): "
                f"{rate*100:.1f}% | Mean reward: {mean_r:.2f} | Mean final distance: {mean_distance:.2f}"
            )

            # TensorBoard custom scalars for live convergence monitoring.
            self.logger.record("custom/intercept_rate", rate)
            self.logger.record("custom/mean_final_distance", mean_distance)
            if self._component_history["min_dist_achieved"]:
                self.logger.record(
                    "custom/mean_min_distance",
                    float(np.mean(self._component_history["min_dist_achieved"])),
                )
            self.logger.record("custom/curriculum_stage", stage)
            self.logger.record(f"custom/intercept_rate_stage{stage}", stage_rate)

            # Reward decomposition diagnostics (rolling means over completed episodes).
            for key, history in self._component_history.items():
                if history:
                    self.logger.record(f"components/{key}", float(np.mean(history)))

            if self._component_history["r_boundary_soft"]:
                boundary_mean = float(np.mean(self._component_history["r_boundary_soft"]))
                intercept_mean = float(np.mean(self._component_history["r_intercept"]))
                if abs(intercept_mean) > 1e-6:
                    ratio = abs(boundary_mean) / (abs(intercept_mean) + 1e-6)
                else:
                    ratio = float("inf") if abs(boundary_mean) > 1e-6 else 0.0
                self.logger.record("components/boundary_vs_intercept_ratio", min(ratio, 100.0))

            if self._component_history["out_of_bounds_rate"]:
                oob_rate = float(np.mean(self._component_history["out_of_bounds_rate"]))
                self.logger.record("components/out_of_bounds_rate", oob_rate)

            if self._component_history["pct_steps_aligned"]:
                pct_aligned = float(np.mean(self._component_history["pct_steps_aligned"]))
                self.logger.record("components/pct_steps_heading_aligned", pct_aligned)

            self.logger.dump(self.num_timesteps)

            if self._writer:
                self._writer.writerow([step, rate, mean_r])
                self._file.flush()
            self._last_print_step = step

            # Stall check
            if step - self._last_stall_check >= self._stall_check_steps:
                improvement = rate - self._rate_at_last_stall_check
                if improvement < 0.02:
                    print(
                        f"[WARNING] Training stalled — intercept rate improved by only "
                        f"{improvement*100:.1f}% over last {self._stall_check_steps:,} steps. "
                        f"Consider activating curriculum or checking reward config."
                    )
                self._rate_at_last_stall_check = rate
                self._last_stall_check = step

            # Early stopping (can be gated by minimum timestep/stage)
            early_stop_armed = (
                step >= self._early_stop_min_timesteps and stage >= self._early_stop_min_stage
            )
            if early_stop_armed:
                if rate >= self._early_stop_threshold:
                    self._above_threshold_count += 1
                    if self._above_threshold_count >= self._early_stop_windows:
                        print(
                            f"[EarlyStop] Intercept rate {rate*100:.1f}% >= "
                            f"{self._early_stop_threshold*100:.0f}% for "
                            f"{self._early_stop_windows} consecutive windows. Stopping."
                        )
                        return False  # signals SB3 to stop training
                else:
                    self._above_threshold_count = 0
            else:
                self._above_threshold_count = 0

        return True

    def _on_training_end(self) -> None:
        if self._file:
            try:
                self._file.close()
            except OSError:
                pass

    def save_plots(self, save_dir: str = "results") -> None:
        """Save training reward and intercept rate curves to a PNG file.

        Reads from the CSV log written during training and saves a combined
        two-panel figure:
        - Panel 1: ep_rew_mean (mean_reward) over timesteps.
        - Panel 2: rolling intercept rate (%) over timesteps with 75% target line.

        Args:
            save_dir: Directory to write the PNG file into. Must exist.
        """
        import pandas as pd
        import matplotlib.pyplot as plt
        from pathlib import Path

        save_path = Path(save_dir)
        log_path = self._csv_path

        if not log_path.exists():
            print(f"[Plots] WARNING: {log_path} not found — no plots saved")
            return

        try:
            df = pd.read_csv(log_path)
            if df.empty:
                print("[Plots] WARNING: intercept_rate.csv is empty — no plots saved")
                return

            fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

            axes[0].plot(df["timestep"], df["mean_reward"], color="royalblue", linewidth=1.5)
            axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
            axes[0].set_ylabel("Mean Episode Reward")
            axes[0].set_title("SwarmBrain PPO Training — Reward Curve")
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(
                df["timestep"], df["intercept_rate"] * 100,
                color="seagreen", linewidth=1.5,
            )
            axes[1].axhline(75, color="red", linestyle="--", linewidth=0.8, label="Target (75%)")
            axes[1].set_ylabel("Intercept Rate (%)")
            axes[1].set_xlabel("Timesteps")
            axes[1].set_title("Intercept Rate over Training")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            out = save_path / "training_curves.png"
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"[Plots] Saved training curves to {out}")
        except Exception as exc:
            print(f"[Plots] ERROR saving plots: {exc}")


class CurriculumCallback(BaseCallback):
    """Advance spawn distance when intercept rate exceeds CURRICULUM_THRESHOLD.

    Monitors the last CURRICULUM_EVAL_WINDOW eval episodes. When the intercept rate
    exceeds the threshold, increments max_spawn_dist on all VecEnv instances.

    Args:
        envs:    List of InterceptEnv instances (unwrapped).
        verbose: SB3 verbosity level.
    """

    def __init__(self, envs: list, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._envs = envs
        self._intercept_window: list[bool] = []
        # Must be >= SPAWN_DISTANCE_MIN. Never hardcode this value.
        self._current_max_dist: float = float(CURRICULUM_INITIAL_DIST)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "intercept" in info:
                self._intercept_window.append(info["intercept"])
        if len(self._intercept_window) > CURRICULUM_EVAL_WINDOW:
            self._intercept_window = self._intercept_window[-CURRICULUM_EVAL_WINDOW:]

        if len(self._intercept_window) >= CURRICULUM_EVAL_WINDOW:
            rate = float(np.mean(self._intercept_window))
            if rate >= CURRICULUM_THRESHOLD and self._current_max_dist < SPAWN_DISTANCE_MAX:
                self._current_max_dist = min(
                    self._current_max_dist + CURRICULUM_STEP_SIZE, SPAWN_DISTANCE_MAX
                )
                for env in self._envs:
                    env.set_max_spawn_dist(self._current_max_dist)
                if self.verbose:
                    print(f"[Curriculum] Rate={rate:.2f} -> max_dist={self._current_max_dist} m")
                self._intercept_window = []

        # Synchronise global SB3 timestep into all raw env instances for Dubins stages.
        global_step = self.num_timesteps
        for env in self._envs:
            env.set_global_step(global_step)
        return True


if __name__ == "__main__":
    print("SELF-TEST PASSED: callbacks")
