# SwarmBrain

Version: accurate as of April 2026.

## 1. Project description

SwarmBrain is a 2D pursuit-evasion reinforcement learning simulation for autonomous counter-UAS interception. The interceptor is modeled as a Dubins fixed-wing vehicle in a net-capture interceptor class, and the policy is trained with PPO/RecurrentPPO (MlpLstmPolicy). Training uses a 3-stage curriculum with a performance gate so stage transitions happen only after demonstrated competence. The current best setting combines LOS-rate observation with a proportional-navigation-inspired progress reward under literature-grounded physical parameters.

## 2. Current best results

All results use canonical environment: INTRUDER_MAX_SPEED=20 m/s, INTERCEPT_RADIUS=15 m, INTERCEPTOR_MAX_SPEED=30 m/s. Earlier runs used different parameters and are not directly comparable.

| Model | Policy | Obs | Reward | Stage1 | Stage2 | Stage3 |
|-------|--------|-----|--------|--------|--------|--------|
| `ppo_dubins_v5_mlp` | MLP | 11D relative (no LOS rate) | Delta-distance progress (no PN) | 35% (n=20) | 35% (n=20) | 45% (n=20) |
| `sweep_lr_1e-04` | LSTM | 11D relative (no LOS rate) | Delta-distance progress (no PN) | 78% (n=50) | 42% (n=50) | 48% (n=50) |
| `sweep_combined` | LSTM | 12D relative (+ LOS rate) | PN closing-rate progress | 74% (n=50) | 80% (n=50) | 56% (n=50) |

Stage rates are taken from latest `results/evaluation/*/eval_report.json` per model and forced stage.

Legacy runs (not in primary table):
- `ppo_dubins_v3_20260407_142227.zip` final_intercept_rate=0.86
- `ppo_dubins_v4_20260407_155257.zip` final_intercept_rate=0.84

These legacy runs were produced before the current canonical parameter set and are not directly comparable.

## 3. Canonical environment parameters

### Interceptor kinematics (6 params)

| Name | Value | Unit | Physical source |
|------|-------|------|-----------------|
| `DT` | 0.1 | s | 10 Hz guidance/control loop assumption for short-range C-UAS simulation |
| `INTERCEPTOR_MAX_SPEED` | 30.0 | m/s | Net-capture interceptor class target envelope (DroneHunter-class reference in project notes) |
| `INTERCEPTOR_MIN_SPEED` | 12.0 | m/s | Fixed-wing stall envelope from literature summary (MDPI Drones 2024, JAFM 2024) |
| `INTERCEPTOR_MAX_TURN_RATE` | 75.0 | deg/s | Coordinated-turn bound at 30 m/s using flight mechanics relation (Anderson, *Introduction to Flight*) |
| `INTERCEPTOR_MAX_THRUST` | 8.0 | m/s^2 | Small electric fixed-wing acceleration range from literature review |
| `MAX_STEPS` | 500 | steps | 50 s tactical engagement horizon at 10 Hz |

### Intruder kinematics (2 params)

| Name | Value | Unit | Physical source |
|------|-------|------|-----------------|
| `INTRUDER_MAX_SPEED` | 20.0 | m/s | COTS quadcopter max-speed class (DJI Mavic 3 Pro, Autel EVO II specs) |
| `INTRUDER_MAX_ACCEL` | 14.0 | m/s^2 | FPV-class acceleration from published 0-100 km/h performance data |

### Intercept geometry (3 params)

| Name | Value | Unit | Physical source |
|------|-------|------|-----------------|
| `INTERCEPT_RADIUS` | 15.0 | m | Net-capture system class engagement envelope (10-20 m class midpoint) |
| `ARENA_BOUND` | 500.0 | m | Short-range 2D engagement box design choice |
| `BOUNDARY_HARD_MULT` | 1.5 | - | Hard termination extension to 750 m for realistic overshoot tolerance |

### Sensor model (6 params)

| Name | Value | Unit | Physical source |
|------|-------|------|-----------------|
| `NOISE_INTERCEPTOR_POS_SIGMA` | 2.0 | m | RTK/GNSS class self-position uncertainty |
| `NOISE_INTERCEPTOR_VEL_SIGMA` | 0.15 | m/s | IMU-fused self-velocity uncertainty |
| `NOISE_INTRUDER_POS_SIGMA` | 8.0 | m | Radar-like target localization uncertainty at range |
| `NOISE_INTRUDER_CLOSE_POS_SIGMA` | 1.5 | m | Close-range vision tracking uncertainty |
| `NOISE_INTRUDER_VEL_SIGMA` | 1.5 | m/s | Doppler/track-derived target velocity uncertainty |
| `NOISE_INTRUDER_DROPOUT_PROB` | 0.05 | probability/step | Intermittent track loss/occlusion model |

Note: close-range handover threshold is `NOISE_INTRUDER_CLOSE_RANGE=30.0 m`.

### Curriculum thresholds (3)

| Threshold | Value | Unit | Source |
|-----------|-------|------|--------|
| Stage 1 end | `DUBINS_CURRICULUM_STAGE_1_STEPS=300000` | steps | Canonical 3-stage schedule in `config.py` |
| Stage 2 end | `300000 + 700000 = 1000000` | steps | `DUBINS_CURRICULUM_STAGE_2_STEPS=700000` |
| Performance gate | `intercept_rate >= 0.70` for `3` consecutive evaluations | rate + windows | `STAGE_ADVANCE_THRESHOLD=0.70`, `STAGE_ADVANCE_MIN_EVALS=3` |

## 4. Observation design

Current Dubins observation uses 12 dimensions when `OBS_INCLUDE_LOS_RATE=True`.

| Dim | Name | Formula | Range | Physical meaning |
|-----|------|---------|-------|------------------|
| 0 | `dx_now_norm` | `dx_now / REL_POS_NORM` | `[-1.5, 1.5]` | Current relative x from interceptor to intruder |
| 1 | `dy_now_norm` | `dy_now / REL_POS_NORM` | `[-1.5, 1.5]` | Current relative y from interceptor to intruder |
| 2 | `dx_prev_norm` | `dx_prev / REL_POS_NORM` | `[-1.5, 1.5]` | Previous-step relative x (velocity estimate memory) |
| 3 | `dy_prev_norm` | `dy_prev / REL_POS_NORM` | `[-1.5, 1.5]` | Previous-step relative y (velocity estimate memory) |
| 4 | `speed_norm` | `||v_i|| / INTERCEPTOR_MAX_SPEED` | `[0, 1]` | Interceptor scalar speed |
| 5 | `speed_pad` | `0.0` | `{0}` | Reserved pad channel for Dubins scalar-speed layout |
| 6 | `sin_heading` | `sin(heading_i)` | `[-1, 1]` | Interceptor heading sine |
| 7 | `cos_heading` | `cos(heading_i)` | `[-1, 1]` | Interceptor heading cosine |
| 8 | `ix_norm` | `ix / ARENA_BOUND` | `[-1.5, 1.5]` | Absolute interceptor x for wall awareness |
| 9 | `iy_norm` | `iy / ARENA_BOUND` | `[-1.5, 1.5]` | Absolute interceptor y for wall awareness |
| 10 | `time_remaining` | `(MAX_STEPS - step_count) / MAX_STEPS` | `[0, 1]` | Remaining episode horizon |
| 11 | `los_rate` | `clip((dx*dvy_est - dy*dvx_est)/(dx^2 + dy^2 + 1e-6), -0.2, 0.2)` | `[-0.2, 0.2]` rad/s | LOS angular rate, collision-course indicator |

When `OBS_INCLUDE_LOS_RATE=False`, observation is 11D (LOS-rate dimension omitted).

## 5. Reward design

Current active reward structure is 3-component plus PN option:

- `r_progress`: proportional-navigation closing-rate term when `REWARD_USE_PN=True`, else delta-distance progress.
- `R_INTERCEPT`: sparse terminal intercept bonus.
- `r_time`: per-step episode-length pressure.
- `r_boundary_soft`: soft boundary constraint (penalty), treated as constraint term not pursuit shaping.

Current equations:

```text
if REWARD_USE_PN:
    r_progress = R_PN_SCALE * closing_rate_los
else:
    r_progress = R_PROGRESS_SCALE * (prev_dist - dist)

r_time = -R_TIME_PENALTY
r_boundary_soft = -min(BOUNDARY_SOFT_SCALE * penetration_sum, R_BOUNDARY_SOFT_MAX)
r_total = r_progress + r_time + r_boundary_soft

if dist < INTERCEPT_RADIUS:
    r_total += R_INTERCEPT
```

Theoretical justification:

- PN progress term follows proportional-navigation interception principles (Chen et al., 2024).
- Delta-distance shaping is potential-based shaping in the Ng et al. (1999) sense.
- Minimal-component reward design follows standard RL guidance to avoid contradictory incentives (Sutton and Barto, 2018).

## 6. Intruder policies

| Mode | Behavior | Threat archetype | Notes |
|------|----------|------------------|-------|
| `constant` | Fixed preferred heading with arena-aware center/wall blending | Straight ingress scout | Inward-biased heading at reset, constant-speed flow otherwise |
| `random_turn` | Random heading updates every 20 steps, wall-biased near boundaries | Jinking evasive quadcopter | +/-30 deg random turns, then arena-aware blending |
| `sinusoidal` | Sinusoidal weave around escape bearing | Weaving evader | 30 deg weave amplitude, period 40 steps, close-range heading freeze at 40 m |
| `goal_directed` | Drives toward target (arena center by default) with stochastic jinks | Mission-seeking attacker | Jink every 15 steps with up to 25 deg perturbation |

## 7. Project structure

```text
swarmBrain/
  app.py
  main.py
  config.py
  VARIABLES.md
  MEMORY.md
  SESSION_LOG.md
  models/
    registry.json
  env/
    intercept_env.py
    intruder.py
  training/
    sweep_lr.py
    train_dubins_v5_lstm.py
    train_dubins_v5.py
    train_omni_paper.py
  evaluation/
    evaluate.py
    multiseed_eval.py
    sinusoidal_period_sweep.py
    generate_paper_table.py
    plot_training_comparison.py
  diagnostics/
    episode_breakdown.py
    trajectory_gifs.py
    full_eval_report.py
    reward_surface.py
    evolutionary_viz.py
  results/
    training/
    evaluation/
    diagnostics/
    paper_figures/
    trajectory_gifs/
  tests/
    test_env.py
    test_intruder.py
```

## 8. Running training

Primary ablation entrypoint is `training/sweep_lr.py`.

```bash
# Baseline: 11D obs, delta-distance reward
python training/sweep_lr.py --run-index 1 --execute

# Combined: 12D obs + LOS rate, PN reward (current best)
python training/sweep_lr.py --run-index 4 --execute
```

Resume support is currently implemented in the dedicated recurrent entrypoint:

```bash
python training/train_dubins_v5_lstm.py --resume models/ppo_interceptor_2600000.zip
```

Training policy:

- Training must be started manually.
- Never run training autonomously.
- Monitor with TensorBoard.

```bash
tensorboard --logdir logs
```

Performance-gated curriculum rule:

- Advance to the next stage only when intercept rate is at least 70% for 3 consecutive evaluations.

## 9. Running evaluation

```bash
# Primary evaluation (50 episodes per stage)
python evaluation/evaluate.py \
    --model models/ppo_interceptor_2600000.zip \
    --episodes 50 --stage 3

# Generate trajectory GIFs (36 total: 3 stages x 4 modes x 3 eps)
python diagnostics/trajectory_gifs.py \
    --model models/ppo_interceptor_2600000.zip

# Stage 3 only, sinusoidal mode
python diagnostics/trajectory_gifs.py \
    --model models/ppo_interceptor_2600000.zip \
    --stage 3 --mode sinusoidal

# Episode reward component breakdown
python diagnostics/episode_breakdown.py \
    --random --episodes 3 --stage 1
```

## 10. Key findings and limitations

Key findings:

1. Performance-gated curriculum prevents premature stage transitions that previously cut off convergence.
2. Combined LOS-rate + PN reward improved stage 2 from 42% to 80% versus the LSTM baseline.
3. Stage 3 converges near 56%, consistent with the 1.5x speed-ratio constraint and Dubins turn limits.
4. LSTM outperforms MLP on velocity-estimate observations where temporal integration of `dx_prev/dy_prev` is required.
5. Misses are mostly close-miss arc-timing failures, not loss-of-target failures; pursuit remains active.

Known limitations:

1. 2D planar abstraction only, no altitude dynamics.
2. No wind or turbulence model.
3. Intruders are scripted, not adversarial RL agents.
4. Stage 3 ceiling around 56% is constrained by speed ratio and close-range Dubins turn geometry.
5. Sinusoidal close-range behavior can create training-distribution mismatch.

## 11. Running tests

```bash
python -m pytest tests/ -v
```

Expected status: 19 tests pass before training/evaluation runs are promoted.

## References used in design rationale

- Chen et al. (2024), proportional-navigation-guided RL interception.
- Ng, Harada, and Russell (1999), policy invariance under reward shaping.
- Sutton and Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.).
- Anderson (8th ed.), *Introduction to Flight*.
