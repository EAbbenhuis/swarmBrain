## SwarmBrain

SwarmBrain is a reinforcement learning environment for autonomous counter-drone interception with Dubins-constrained interceptor dynamics, scripted intruder policies, and a reproducible training and evaluation pipeline. Under the current canonical setup, the paper model reaches 92% intercept rate on Stage 3 (full-speed intruder), and the key empirical finding is that training distribution design strongly changes measured capability: the same policy family can underperform in biased stage exposure and recover significantly under unbiased stage evaluation.

---

## Results

| Model | Architecture | Obs | Reward | Stage 1 | Stage 2 | Stage 3 |
|-------|-------------|-----|--------|---------|---------|---------|
| MLP baseline | PPO MLP | 11D delta-dist | delta-dist | ~50% | ~35% | ~48% |
| LSTM baseline | RecurrentPPO | 11D | delta-dist | 78% | 42% | 48% |
| LSTM combined | RecurrentPPO | 12D+LOS | PN reward | 74% | 80% | 56% |
| LSTM combined (zero-shot, unbiased env) | same model | same | same | 74% | 70% | 76% |
| **Paper model** | RecurrentPPO | 12D+LOS | PN reward | **84%** | **42%** | **92%** |

All results use canonical environment: INTRUDER_MAX_SPEED=20 m/s, INTERCEPT_RADIUS=15m, INTERCEPTOR_MAX_SPEED=30 m/s. Models trained on earlier environment configurations are not directly comparable.

Stage 2 performance of the paper model (42%) reflects the performance-gated curriculum advancing to Stage 3 before Stage 2 fully converged. Stage 3 is the operationally relevant scenario.

---

## Environment

### Physical parameters

| Group | Parameter | Value | Unit | Physical source |
|------|-----------|-------|------|-----------------|
| Interceptor | DT | 0.1 | s | 10 Hz guidance loop assumption |
| Interceptor | MAX_STEPS | 500 | steps | 50 s tactical horizon design |
| Interceptor | INTERCEPTOR_MIN_SPEED | 12.0 | m/s | fixed-wing stall-envelope estimate |
| Interceptor | INTERCEPTOR_MAX_SPEED | 30.0 | m/s | net-capture interceptor class envelope |
| Interceptor | INTERCEPTOR_MAX_TURN_RATE | 75.0 | deg/s | conservative ~2.6g coordinated turn model |
| Interceptor | INTERCEPTOR_MAX_THRUST | 8.0 | m/s^2 | small electric fixed-wing thrust envelope |
| Intruder | INTRUDER_MAX_SPEED | 20.0 | m/s | COTS quadcopter top-speed class |
| Intruder | INTRUDER_MAX_ACCEL | 14.0 | m/s^2 | FPV-class acceleration proxy |
| Intruder | DUBINS_STAGE_2_INTRUDER_MAX_SPEED | 5.0 | m/s | staged curriculum difficulty cap |
| Geometry | INTERCEPT_RADIUS | 15.0 | m | net-capture engagement envelope estimate |
| Geometry | ARENA_BOUND | 500.0 | m | scenario definition |
| Geometry | SPAWN_DISTANCE_MIN | 100.0 | m | scenario setup |
| Geometry | SPAWN_DISTANCE_MAX | 400.0 | m | scenario setup |
| Geometry | SPAWN_INTERCEPTOR_MIN_DIST_FROM_INTRUDER | 50.0 | m | engagement-feasibility tuning |
| Geometry | SPAWN_INTERCEPTOR_MAX_DIST_FROM_INTRUDER | 250.0 | m | engagement-feasibility tuning |
| Geometry | BOUNDARY_SOFT_MARGIN | 40.0 | m | boundary reward recalibration |
| Geometry | BOUNDARY_SOFT_SCALE | 0.025 | reward/m | boundary reward recalibration |
| Geometry | BOUNDARY_SOFT_PENALTY_MAX | 2.0 | reward | soft boundary penalty cap |
| Geometry | BOUNDARY_HARD_MULT | 1.5 | - | hard boundary extension for overshoot robustness |
| Sensor model | NOISE_ENABLED | True | bool | active asymmetric observation noise |
| Sensor model | NOISE_INTERCEPTOR_POS_SIGMA | 2.0 | m | RTK-class self-position uncertainty |
| Sensor model | NOISE_INTERCEPTOR_VEL_SIGMA | 0.15 | m/s | IMU integration uncertainty |
| Sensor model | NOISE_INTRUDER_POS_SIGMA | 8.0 | m | radar-like long-range target uncertainty |
| Sensor model | NOISE_INTRUDER_CLOSE_POS_SIGMA | 1.5 | m | vision-style close-range uncertainty |
| Sensor model | NOISE_INTRUDER_CLOSE_RANGE | 30.0 | m | sensor handover threshold |
| Sensor model | NOISE_INTRUDER_VEL_SIGMA | 1.5 | m/s | Doppler-like target velocity uncertainty |
| Sensor model | NOISE_INTRUDER_DROPOUT_PROB | 0.05 | prob/step | intermittent tracking dropout model |

### Observation space (12D)

| Dim | Name | Formula | Range | Physical meaning |
|-----|------|---------|-------|------------------|
| 0 | dx_now_norm | clip((e_x_noisy - i_x_noisy) / REL_POS_NORM, -1.5, 1.5) | [-1.5, 1.5] | current relative x |
| 1 | dy_now_norm | clip((e_y_noisy - i_y_noisy) / REL_POS_NORM, -1.5, 1.5) | [-1.5, 1.5] | current relative y |
| 2 | dx_prev_norm | clip(dx_prev / REL_POS_NORM, -1.5, 1.5) | [-1.5, 1.5] | previous-step relative x memory |
| 3 | dy_prev_norm | clip(dy_prev / REL_POS_NORM, -1.5, 1.5) | [-1.5, 1.5] | previous-step relative y memory |
| 4 | speed_norm | clip(||v_i|| / INTERCEPTOR_MAX_SPEED, 0, 1) | [0, 1] | interceptor scalar speed |
| 5 | speed_pad | 0.0 | {0} | reserved scalar-speed pad channel |
| 6 | sin_heading | sin(heading_i) | [-1, 1] | interceptor heading sine |
| 7 | cos_heading | cos(heading_i) | [-1, 1] | interceptor heading cosine |
| 8 | ix_norm | clip(i_x_noisy / ARENA_BOUND, -1.5, 1.5) | [-1.5, 1.5] | absolute interceptor x for wall awareness |
| 9 | iy_norm | clip(i_y_noisy / ARENA_BOUND, -1.5, 1.5) | [-1.5, 1.5] | absolute interceptor y for wall awareness |
| 10 | time_remaining | clip((MAX_STEPS - step_count) / MAX_STEPS, 0, 1) | [0, 1] | remaining horizon fraction |
| 11 | los_rate | clip((dx_now*dvy_est - dy_now*dvx_est)/(dx_now^2 + dy_now^2 + 1e-6), -0.2, 0.2), dv_est = (d_now - d_prev)/DT | [-0.2, 0.2] rad/s | line-of-sight angular rate |

When OBS_INCLUDE_LOS_RATE=False, observation is 11D (dimension 11 omitted).

### Reward design

Active shaping and terminal terms:

- r_progress: PN closing-rate progress when REWARD_USE_PN=True, otherwise delta-distance progress fallback
- r_time: per-step time pressure term, r_time = -R_TIME_PENALTY
- r_intercept: sparse terminal bonus added when distance < INTERCEPT_RADIUS

Boundary constraint term:

- r_boundary_soft: soft boundary penalty, r_boundary_soft = -min(BOUNDARY_SOFT_SCALE * penetration_sum, BOUNDARY_SOFT_PENALTY_MAX)

The shaping follows potential-based reward-design principles from Ng et al. (1999), with minimal active reward components in line with Sutton and Barto (2018).

### Intruder policies

| Mode | Behavior | Threat archetype |
|------|----------|------------------|
| constant | fixed preferred heading with arena-aware center attraction and wall repulsion | straight ingress scout |
| random_turn | heading updates every 20 steps with bounded random turns and wall-aware correction | jinking evasive quadcopter |
| sinusoidal | mission-bearing sinusoidal weave (30 deg amplitude, 40 step period) with wall-reflection handling | weaving evader |
| goal_directed | target-seeking waypoint flight with periodic stochastic jinks | mission-seeking attacker |

All four active training intruders are non-reactive to interceptor position by design. They follow pre-programmed trajectories plus arena-containment logic.

### Curriculum

Training uses three Dubins stages: Stage 1 stationary intruder, Stage 2 intruder capped at 5 m/s, Stage 3 full-speed intruder at 20 m/s. Performance-gated progression uses intercept rate >= 70% for 3 consecutive evaluations as the promotion criterion used during monitored runs.

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.12.6 was used for the recorded runs and evaluations in this repository.

---

## Training

```bash
# Primary training command
python training/train_dubins_v5_lstm.py

# Monitor in a second terminal
tensorboard --logdir logs/
```

Resume interrupted training:

```bash
python training/train_dubins_v5_lstm.py \
    --resume models/ppo_interceptor_<STEP>.zip
```

Key metrics to watch:

| Metric | Interpretation |
|--------|----------------|
| custom/intercept_rate | primary success metric |
| custom/curriculum_stage | active curriculum stage |
| rollout/ep_rew_mean | reward trend |
| train/explained_variance | critic quality, target > 0.7 |

Do not run training autonomously. Monitor checkpoint progress and stop manually if intercept rate does not improve by step 400k.

---

## Evaluation

```bash
# Evaluate paper model on all stages
python evaluation/evaluate.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --episodes 100 --stage 1

python evaluation/evaluate.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --episodes 100 --stage 2

python evaluation/evaluate.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --episodes 100 --stage 3
```

VecNormalize statistics are loaded automatically from the matching _vecnormalize.pkl file or the registry entry. Results are invalid without those statistics.

---

## Visualization

```bash
# Generate trajectory GIFs for all stages and modes
python diagnostics/trajectory_gifs.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip

# Stage 3 only
python diagnostics/trajectory_gifs.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --stage 3

# Single mode
python diagnostics/trajectory_gifs.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --stage 3 --mode sinusoidal
```

Output: results/trajectory_gifs/stage{1,2,3}/

```bash
# Generate reward component breakdown
python diagnostics/episode_breakdown.py \
    --model models/ppo_dubins_v5_lstm_20260412_130742.zip \
    --episodes 5 --stage 3
```

---

## Tests

```bash
python -m pytest tests/ -v
```

19 tests must pass. Run tests before training to confirm the environment is configured correctly.

---

## Project structure

```text
swarmBrain/
├── env/                  # environment dynamics and intruder policies
│   ├── intercept_env.py
│   └── intruder.py
├── training/             # training entrypoints and callbacks
│   └── train_dubins_v5_lstm.py
├── evaluation/           # evaluation pipeline and report generation
│   └── evaluate.py
├── diagnostics/          # GIFs, breakdowns, and full diagnostics
│   ├── trajectory_gifs.py
│   ├── episode_breakdown.py
│   └── full_eval_report.py
├── tests/                # unit and environment tests
│   ├── test_env.py
│   └── test_intruder.py
├── models/               # trained checkpoints and model registry
├── logs/                 # training and TensorBoard logs
├── results/              # evaluation, figure, and diagnostic outputs
├── config.py             # canonical experiment parameters
├── requirements.txt      # pinned Python dependencies
└── README.md             # project documentation
```

---

## Key findings

- The paper model reaches 84% on Stage 1, 42% on Stage 2, and 92% on Stage 3 under canonical evaluation settings.
- The combined LOS plus PN setup achieved 74%, 80%, 56% in one curriculum-conditioned run, and 74%, 70%, 76% in zero-shot unbiased stage evaluation, confirming strong sensitivity to training distribution.
- LSTM baseline results (78%, 42%, 48%) are stronger than the MLP baseline on Stage 2, with comparable Stage 3 under the older delta-distance setup.
- PN closing-rate reward plus LOS-rate observation improves recovery during pursuit-arc timing errors seen in trajectory diagnostics.
- Stage 2 underperformance in the paper model is consistent with curriculum promotion before full Stage 2 convergence, while Stage 3 remains the operational target scenario.

---

## Limitations

- 2D planar abstraction
- no wind or turbulence model
- scripted intruder policies only
- no battery or energy constraints
- Stage 2 performance is sensitive to curriculum promotion timing

---

## Citation

If you use this work, cite as:

Abbenhuis, E. (2026). SwarmBrain: Autonomous Counter-Drone Interception via Deep Reinforcement Learning. TU Delft MSc Aerospace Engineering.
