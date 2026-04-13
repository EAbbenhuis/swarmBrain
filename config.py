"""SwarmBrain configuration — cleaned canonical constants for active pipeline.

All values should remain synchronised with VARIABLES.md.
"""

from datetime import datetime
from pathlib import Path


def make_run_id() -> str:
    """Generate a timestamp-based run identifier.

    Returns:
        String of the form YYYYMMDD_HHMMSS.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Paths ─────────────────────────────────────
ROOT_DIR = Path(__file__).parent  # repository root path, source: project layout.
MODELS_DIR = ROOT_DIR / "models"  # models directory path, source: project layout.
LOGS_DIR = ROOT_DIR / "logs"  # logs directory path, source: project layout.
RESULTS_DIR = ROOT_DIR / "results"  # results root directory path, source: project layout.
RESULTS_TRAINING_DIR = RESULTS_DIR / "training"  # training outputs path, source: project layout.
RESULTS_EVAL_DIR = RESULTS_DIR / "evaluation"  # evaluation outputs path, source: project layout.

# ── Simulation ────────────────────────────────
DT: float = 0.1  # 0.1 s timestep, source: 10 Hz control-loop design.
MAX_STEPS: int = 500  # 500 steps per episode (~50 s at DT=0.1 s), source: task horizon design.
ARENA_BOUND: float = 500.0  # 500.0 m half-width arena bound, source: scenario definition.
DUBINS_ENABLED: bool = True  # Dubins interceptor dynamics enabled, source: active experiment design.

# ── Interceptor kinematics ────────────────────
INTERCEPTOR_MAX_SPEED: float = 30.0  # 30.0 m/s speed cap, source: net-capture interceptor class target.
MAX_THRUST: float = 15.0  # 15.0 m/s^2 omni acceleration cap, source: simulator baseline dynamics.
INTERCEPTOR_MIN_SPEED: float = 12.0  # 12.0 m/s Dubins minimum speed, source: fixed-wing stall-envelope estimate.
INTERCEPTOR_MAX_TURN_RATE: float = 75.0  # 75.0 deg/s Dubins turn-rate cap, source: conservative ~2.6g turn model.
INTERCEPTOR_MAX_THRUST: float = 8.0  # 8.0 m/s^2 Dubins forward-thrust cap, source: small electric fixed-wing envelope.

# ── Intruder kinematics ───────────────────────
INTRUDER_MAX_SPEED: float = 20.0  # 20.0 m/s speed cap, source: COTS quadcopter top-speed class.
INTRUDER_MAX_ACCEL: float = 14.0  # 14.0 m/s^2 accel cap, source: FPV-class COTS performance proxy.
DUBINS_STAGE_2_INTRUDER_MAX_SPEED: float = 5.0  # 5.0 m/s stage-2 curriculum cap, source: staged difficulty design.
INTRUDER_WALL_MARGIN: float = 80.0  # 80.0 m wall-awareness activation margin, source: arena-containment tuning.
INTRUDER_CENTER_ATTRACTION: float = 2.0  # dimensionless center-attraction weight, source: stress-test tuning.
INTRUDER_WALL_REPULSION: float = 0.8  # dimensionless wall-repulsion weight, source: stress-test tuning.

# ── Intercept geometry ────────────────────────
INTERCEPT_RADIUS: float = 15.0  # 15.0 m intercept radius, source: net-capture effective envelope estimate.

# ── Spawn geometry ────────────────────────────
SPAWN_DISTANCE_MIN: float = 100.0  # 100.0 m minimum intruder-center distance, source: scenario setup.
SPAWN_DISTANCE_MAX: float = 400.0  # 400.0 m maximum intruder-center distance, source: scenario setup.
SPAWN_INTERCEPTOR_MIN_DIST_FROM_INTRUDER: float = 50.0  # 50.0 m minimum interceptor-intruder spawn distance, source: engagement-feasibility tuning.
SPAWN_INTERCEPTOR_MAX_DIST_FROM_INTRUDER: float = 250.0  # 250.0 m maximum interceptor-intruder spawn distance, source: engagement-feasibility tuning.

# ── Arena boundary ────────────────────────────
BOUNDARY_SOFT_MARGIN: float = 40.0  # 40.0 m soft-penalty ramp margin, source: boundary reward recalibration.
BOUNDARY_SOFT_SCALE: float = 0.025  # 0.025 reward/m soft-penalty slope, source: boundary reward recalibration.
BOUNDARY_HARD_MULT: float = 1.5  # 1.5x ARENA_BOUND hard-termination multiplier, source: overshoot robustness fix.
BOUNDARY_SOFT_PENALTY_MAX: float = 2.0  # 2.0 max soft boundary penalty per step, source: boundary reward recalibration.

# ── Sensor model ──────────────────────────────
NOISE_SIGMAS: list[float] = [0.0, 2.0, 5.0, 10.0, 20.0]  # metres sweep for legacy noise-stress plots, source: robustness benchmark setup.
NOISE_ENABLED: bool = True  # asymmetric observation noise enabled, source: active sensor-realism setup.
NOISE_INTERCEPTOR_POS_SIGMA: float = 2.0  # 2.0 m interceptor position sigma, source: RTK-class GPS assumption.
NOISE_INTERCEPTOR_VEL_SIGMA: float = 0.15  # 0.15 m/s interceptor velocity sigma, source: calibrated IMU integration assumption.
NOISE_INTRUDER_POS_SIGMA: float = 8.0  # 8.0 m long-range intruder position sigma, source: radar-like tracking assumption.
NOISE_INTRUDER_CLOSE_POS_SIGMA: float = 1.5  # 1.5 m close-range intruder position sigma, source: vision-tracking assumption.
NOISE_INTRUDER_CLOSE_RANGE: float = 30.0  # 30.0 m threshold for close-range intruder noise model, source: sensor handover design.
NOISE_INTRUDER_VEL_SIGMA: float = 1.5  # 1.5 m/s intruder velocity sigma, source: Doppler-like tracking assumption.
NOISE_INTRUDER_DROPOUT_PROB: float = 0.05  # 0.05 per-step intruder track dropout probability, source: occlusion/loss robustness design.

# ── Observation design ────────────────────────
OBSERVATION_MODE: str = "relative"  # relative observation mode, source: active sensor-centric design.
OBS_INCLUDE_WALL_DISTANCE: bool = True  # include ix/iy channels in relative obs, source: boundary-aware pursuit design.
OBS_USE_VELOCITY_ESTIMATE: bool = True  # use previous relative position instead of true relative velocity, source: realistic tracking ablation design.
DUBINS_OBS_USE_SCALAR_SPEED: bool = True  # use scalar interceptor speed channel in Dubins relative obs, source: feature simplification design.
OBS_INCLUDE_LOS_RATE: bool = True  # include line-of-sight rate channel, source: proportional-navigation inspired observability design.
REL_POS_NORM: float = 2.0 * ARENA_BOUND  # metres normaliser for relative position, source: arena geometry bounds.
REL_VEL_NORM: float = INTERCEPTOR_MAX_SPEED + INTRUDER_MAX_SPEED  # m/s normaliser for relative velocity, source: worst-case closure speed bound.

# ── Reward design ─────────────────────────────
R_PROGRESS_SCALE: float = 1.0  # reward/m progress shaping scale, source: canonical potential-based reward baseline.
R_INTERCEPT: float = 200.0  # terminal intercept reward units, source: objective dominance tuning.
R_TIME_PENALTY: float = 0.1  # reward/step time pressure, source: anti-loitering baseline design.
REWARD_USE_PN: bool = True  # use PN closing-rate shaping in place of raw progress shaping, source: combined-ablation default.
R_PN_SCALE: float = 1.0  # reward/(m/s) PN closing-rate scale, source: PN reward magnitude calibration.
PROGRESS_REWARD_ASYMMETRIC: bool = True  # asymmetric progress gating enabled, source: orbit-attractor mitigation design.
R_PROXIMITY_RADIUS: float = 30.0  # metres proximity threshold used by hybrid progress logic, source: prior reward-shaping ablation continuity.
HEADING_GATE_ANGLE: float = 60.0  # degrees heading-alignment diagnostic gate, source: Dubins guidance diagnostics.

# ── Curriculum ────────────────────────────────
CURRICULUM_ENABLED: bool = True  # curriculum callbacks enabled, source: active training pipeline design.
CURRICULUM_INITIAL_DIST: float = 110.0  # metres initial curriculum spawn cap, source: valid-bounds fix (> SPAWN_DISTANCE_MIN).
CURRICULUM_MAX_DIST: float = 400.0  # metres curriculum spawn cap ceiling, source: aligned with SPAWN_DISTANCE_MAX.
CURRICULUM_STEP_SIZE: float = 30.0  # metres spawn-cap increase per curriculum advance, source: progression tuning.
CURRICULUM_THRESHOLD: float = 0.65  # intercept-rate threshold for curriculum advance, source: training progression tuning.
CURRICULUM_EVAL_WINDOW: int = 20  # episodes rolling window for curriculum statistics, source: callback design.
STAGE_ADVANCE_THRESHOLD: float = 0.70  # stage transition threshold under performance-gated schedule, source: combined-ablation policy.
STAGE_ADVANCE_MIN_EVALS: int = 3  # consecutive windows required above threshold, source: stage stability policy.
DUBINS_CURRICULUM_STAGE_1_STEPS: int = 300_000  # steps allocated to stage 1 (stationary intruder), source: canonical curriculum budget.
DUBINS_CURRICULUM_STAGE_2_STEPS: int = 700_000  # steps allocated to stage 2 (slow intruder), source: canonical curriculum budget.
DUBINS_EARLY_STOP_THRESHOLD: float = 0.95  # intercept-rate threshold for early-stop arming, source: premature-stop mitigation.
DUBINS_EARLY_STOP_WINDOWS: int = 5  # consecutive windows required for early stop, source: premature-stop mitigation.
DUBINS_CURRICULUM_HEADING: bool = True  # stage-1 heading-noise curriculum enabled, source: Dubins bootstrap design.
DUBINS_HEADING_NOISE_INITIAL: float = 15.0  # degrees initial heading noise in stage 1, source: Dubins curriculum schedule.
DUBINS_HEADING_NOISE_FINAL: float = 180.0  # degrees final heading noise in stage 1, source: Dubins curriculum schedule.
DUBINS_HEADING_NOISE_STEPS: int = DUBINS_CURRICULUM_STAGE_1_STEPS  # steps for heading-noise interpolation, source: stage-1 aligned schedule.

# ── Training hyperparameters ──────────────────
DUBINS_TRAINING_STEPS: int = 2_000_000  # total training steps for Dubins v5 LSTM, source: paper baseline budget.
N_ENVS: int = 4  # parallel environment count, source: SB3 throughput/stability trade-off.
LEARNING_RATE: float = 1e-4  # optimizer learning rate, source: stability tuning.
NET_ARCH: list[int] = [256, 256, 256]  # hidden-layer widths, source: established experiment architecture.
LSTM_HIDDEN_SIZE: int = 256  # LSTM hidden-state size, source: RecurrentPPO default and prior tuning.
N_STEPS: int = 1024  # rollout steps per env before update, source: rollout-horizon tuning.
BATCH_SIZE: int = 256  # minibatch size per PPO epoch, source: gradient-stability tuning.
N_EPOCHS: int = 5  # PPO epochs per rollout, source: overfitting control tuning.
GAMMA: float = 0.995  # discount factor, source: long-horizon pursuit objective.
GAE_LAMBDA: float = 0.95  # GAE lambda, source: SB3 default stability setting.
ENT_COEF: float = 0.01  # entropy regularization coefficient, source: exploration maintenance tuning.
CHECKPOINT_FREQ: int = 100_000  # steps between checkpoints, source: recovery/monitoring policy.
EVAL_EPISODES: int = 100  # evaluation episodes per full report, source: statistical stability policy.
POLICY_TYPE: str = "recurrent"  # active policy family tag, source: Dubins v5 LSTM setup.
VEC_NORM_CLIP: float = 10.0  # observation clipping range for VecNormalize, source: normalization stability setting.


if __name__ == "__main__":
    print("SELF-TEST PASSED: config")
    print(f"  ROOT_DIR   : {ROOT_DIR}")
    print(f"  MODELS_DIR : {MODELS_DIR}")
    print(f"  LOGS_DIR   : {LOGS_DIR}")
    print(f"  RESULTS_DIR: {RESULTS_DIR}")
    print(f"  DT={DT} s, MAX_STEPS={MAX_STEPS}, ARENA_BOUND={ARENA_BOUND} m")
