# VARIABLES.md — Hyperparameter and Constant Registry
# Update this file BEFORE changing any value in config.py.
# Format: | Name | Value | Rationale | Last changed |

## Environment Parameters
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| DT | 0.1 s | 10 Hz control loop, standard for drone sim | init |
| MAX_STEPS | 500 | ~50s episode, enough for intercept or timeout | init |
| INTERCEPTOR_MAX_SPEED | 30.0 m/s | Confirmed unchanged for net-capture interceptor class. DroneHunter-class systems are ~25 m/s; 30 m/s remains a realistic enhanced upper bound. | canonical_params |
| INTRUDER_MAX_SPEED | 20.0 m/s | was: 14.0 m/s — no product justification. DJI Mavic 3 Pro: 21 m/s, Autel EVO II: 20 m/s, Skydio X10: 20 m/s (verified official specs). Speed ratio now 1.5x (was 2.14x) — more realistic, harder. Source: DJI official spec, Autel official spec | canonical_params |
| MAX_THRUST | 15 m/s² | ~1.5g, realistic for agile small drone | init |
| INTERCEPT_RADIUS | 15.0 m | Confirmed unchanged for net-capture system class. Midpoint of verified 10–20 m capture envelopes (DroneHunter/DroneCatcher/SkyWall class). | canonical_params |
| ARENA_BOUND | 500 m | Half-width of 2D arena | init |
| SPAWN_DISTANCE_MIN | 100 m | Minimum intruder spawn distance from arena center at reset | init |
| SPAWN_DISTANCE_MAX | 400 m | Maximum intruder spawn distance from arena center at reset | init |
| SPAWN_INTERCEPTOR_MIN_DIST_FROM_INTRUDER | 50.0 m | Minimum interceptor spawn distance from intruder. Replaces arena-center-based spawn. Guarantees feasible engagement geometry. | spawn_fix |
| SPAWN_INTERCEPTOR_MAX_DIST_FROM_INTRUDER | 250.0 m | Maximum interceptor spawn distance from intruder. At 30 m/s, interceptor reaches intruder in <8.3s. | spawn_fix |

## Observation Parameters
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| OBSERVATION_MODE | absolute -> relative | Phase 2 sensor-centric model: use relative states derived from noisy absolute measurements | phase2_relative |
| OBS_INCLUDE_WALL_DISTANCE | False -> True | Adds interceptor absolute position (ix_norm, iy_norm) to relative observation so boundary penalties have an observable cause. GPS provides this in real deployment. | wall_awareness_fix |
| OBS_USE_VELOCITY_ESTIMATE | False -> True | Replace directly observed relative velocity with previous relative position (dx_prev, dy_prev). Matches radar-tracking reality and sharpens LSTM vs MLP comparison. | second_pass_fix |
| DUBINS_OBS_USE_SCALAR_SPEED | False -> True | In Dubins-relative mode, replace redundant (ivx, ivy) heading channels with scalar speed plus reserved pad. Heading remains in sin/cos channels. | second_pass_fix |
| OBS_INCLUDE_LOS_RATE | True (default, Combined run) | LOS angular rate as 12th obs dim. Zero = collision course. Estimated from position deltas. Clips [-0.2, 0.2] rad/s. Source: Zarchan (2012) | ablation_combined |
| REL_POS_NORM | 2 * ARENA_BOUND | Relative position spans [-2A, 2A]; normalize to keep [-1, 1] | phase2_relative |
| REL_VEL_NORM | INTERCEPTOR_MAX_SPEED + INTRUDER_MAX_SPEED | Relative velocity spans sum of max speeds | phase2_relative |

## Boundary Behaviour
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| INTRUDER_BOUNDARY_BEHAVIOR | reflect + arena-aware steering | was: unclamped (bug), then elastic reflect. Now: intruder blends desired heading, center attraction, and wall repulsion via _arena_aware_vel(); elastic reflect remains an env-level safety net. | boundary_fix |
| INTRUDER_WALL_MARGIN | 80.0 m | Intruder steers away from boundary when closer than this. Prevents degenerate wall-exit behaviour — at 20 m/s the intruder crosses a 500 m arena in 250 steps without steering. | policy_session |
| BOUNDARY_SOFT_MARGIN | 40.0 m | was: 80m — too large, interceptor frequently spawned inside penalty zone. 40m only triggers for genuine wall proximity | v6_fix |
| BOUNDARY_SOFT_SCALE | 0.025 | was: 0.5 — dominated reward by 45:1 over intercept bonus. Reduced 20x so boundary is hint not primary signal | v6_fix |
| BOUNDARY_HARD_MULT | n/a -> 1.5 | Hard termination moved from 1.0× to 1.5× ARENA_BOUND (750 m) so overshoot pursuit is survivable. | boundary_fix |
| R_BOUNDARY_SOFT_MAX | 2.0 | was: 50.0 — recalibrated for new SCALE and MARGIN values | v6_fix |
| RESULTS_DIR structure | hierarchical by type+run | was: flat. All outputs now go into typed subdirectories (training/ evaluation/ intercepts/ diagnostics/) with timestamp run IDs. | policy_session |
| models/registry.json | JSON array | Append-only model registry. Never delete entries. Add notes field manually to flag deprecated runs. | policy_session |

## Intruder Arena Awareness
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| INTRUDER_CENTER_ATTRACTION | 0.3 -> 2.0 | Tuned after 2000-step stress test to satisfy mean_dist/ARENA_BOUND < 0.70 for constant/random/sinusoidal policies. | boundary_fix |
| INTRUDER_WALL_REPULSION | n/a -> 0.8 | Wall repulsion weight kept stronger than center attraction because boundaries are hard constraints. | boundary_fix |
| INTRUDER_FREEZE_HEADING_RADIUS | DEPRECATED | Was used for SinusoidalWeave close-range heading freeze. Removed when intruder interceptor-awareness was eliminated. | deprecated |

## Reward Parameters
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| R_DENSE_SCALE | ~~0.01~~ → DEPRECATED | Replaced by R_PROGRESS_SCALE (delta-distance). Old value caused -1000 accumulated penalty vs +100 intercept — agent learned boundary escape. | diagnostics_session |
| R_FUEL_SCALE | 0.0001 | was 0.001 — suppressing all thrust; agent learned to hover to minimize fuel cost | diagnostics_session |
| R_INTERCEPT | 200.0 | was 100.0 — must dominate worst-case accumulated R_PROGRESS penalty | diagnostics_session |
| R_BOUNDARY | 0.0 | was: 20.0 — removed terminal hard-boundary penalty. Soft ramp (scale=0.025, margin=40m) provides avoidance gradient. Hard termination alone is sufficient punishment. Double-penalising adds noise to value function. | v5_fix |
| R_PROGRESS_SCALE | 1.0 | NEW: +1 per metre of gap closed per step (delta-distance shaping). Replaces absolute distance penalty. prev_dist was already computed in intercept_env.py:189 but never wired in — fixing dead code. | diagnostics_session |
| REWARD_USE_PN | True (default, Combined run) | Replace r_progress with PN closing rate reward. Fixes zero-gradient during pursuit arcs. Positive on collision course regardless of distance. Source: Chen et al. 2024 | ablation_combined |
| R_PN_SCALE | 1.0 | Scale for PN reward. Closing rate ~20 m/s at full closure. | ablation |
| R_PROXIMITY_RADIUS | 30.0 m | Nonlinear reward boost begins here — agent gets more reward per metre closed at short range | phase1_session |
| R_PROXIMITY_SCALE | 2.0 | Multiplier on progress reward inside proximity zone | phase1_session |
| R_CLOSING_BONUS | 5.0 | Flat reward per step within 15m — pushes agent through the 5m intercept threshold | phase1_session |
| R_LOITER_PENALTY_RADIUS | 25.0 m | Loitering penalty zone — inside this radius, agent is penalised per step proportional to closeness | loiter_session |
| R_LOITER_PENALTY_SCALE | 0.08 | Per-step penalty scaling factor inside zone. Creates urgency: closer + longer = worse | loiter_session |
| R_INTERCEPT_QUALITY_SCALE | n/a -> 2.0 | Terminal quality bonus proportional to closing velocity at intercept. Rewards decisive head-on captures over low-energy touches. | second_pass_fix |
| PROGRESS_REWARD_ASYMMETRIC | True | Reward only for closing gap. max(0, delta) prevents orbit attractor state where agent circles at constant distance earning zero reward instead of pursuing. Symmetric mode retained as ablation flag. | v5_fix |
| PROGRESS_ASYMMETRIC_CLOSE_RANGE_SYMMETRIC | True | Hybrid reward: asymmetric far from target (no penalty for moving away), symmetric within R_PROXIMITY_RADIUS so agent can recover from overshoots. Fixes close-miss behavior observed in Streamlit. | v5_lstm_fix |

## Reward Simplification — canonical 3-component baseline
Rationale: Ng et al. (1999) and Sutton & Barto (2018) recommend minimum
reward components. 5 components removed after self-audit:
	r_heading: pointing attractor observed in training
	r_closing: 45m loitering attractor
	r_loiter: contradicts r_closing, repulsive at close range
	r_quality: redundant with r_progress
	heading_gate: redundant with asymmetric progress
Active: r_progress (potential-based), R_INTERCEPT (objective), r_time (length)
				+ r_boundary_soft (constraint, not shaping)

## Closing Velocity Reward (Phase 2)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| REWARD_MODE | progress -> closing_velocity | Phase 2 uses pure closing-velocity shaping and step penalty for loiter control | phase2_relative |
| R_CLOSING_SCALE | 1.0 | Reward per metre closed per step (closing velocity proxy) | phase2_relative |
| R_STEP_PENALTY | 0.01 | Small per-step penalty to prevent loitering | phase2_relative |
| R_INTERCEPT_CLOSING | 100.0 | Terminal bonus for closing-velocity reward mode | phase2_relative |

## Training Parameters
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| TOTAL_TIMESTEPS | 500_000 -> 2_000_000 | Standardized paper baseline budget for omni MLP/LSTM comparison fairness | paper_baseline_session |
| DUBINS_TOTAL_TIMESTEPS | 2_000_000 | Dubins dynamics are harder; needs longer training | dubins_session |
| N_ENVS | 4 | Parallel envs for SB3 SubprocVecEnv | init |
| LEARNING_RATE | 1e-4 | was 3e-4 — reduce to stabilize value_loss which oscillated in v1 | diagnostics_session |
| N_STEPS | 1024 | was 2048 — shorter rollouts give faster reward signal feedback for dense task | diagnostics_session |
| BATCH_SIZE | 256 | was 64 — larger batches stabilize gradient estimates | diagnostics_session |
| N_EPOCHS | 5 | was 10 — fewer epochs reduces overfitting to stale rollouts | diagnostics_session |
| GAMMA | 0.995 | NEW — high discount for long-horizon pursuit task | diagnostics_session |
| GAE_LAMBDA | 0.95 | NEW — SB3 default, kept for stability | diagnostics_session |
| ENT_COEF | 0.01 | NEW — entropy bonus to maintain exploration (critical: v1 collapsed to boundary-escape) | diagnostics_session |
| CHECKPOINT_FREQ | 100_000 | Steps between model saves | init |
| EVAL_EPISODES | 100 | Episodes for evaluation report | init |
| POLICY_TYPE | mlp -> recurrent | Phase 2 uses RecurrentPPO with LSTM policy | phase2_relative |
| NET_ARCH | [256, 256, 256] | Deep feature extractor per Phase 2 requirements | phase2_relative |
| USE_VEC_NORMALIZE | False -> True | Stabilize training under compounded sensor noise | phase2_relative |
| VEC_NORM_CLIP | 10.0 | Clip normalized obs and returns for stability | phase2_relative |
| USE_FRAME_STACK | False | Frame stacking used only for MLP baseline, not for LSTM | phase2_relative |
| FRAME_STACK_N | 4 | Stack count for MLP baseline comparison | phase2_relative |

## Architecture Parameters
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| NET_ARCH | [256,256,256] | MLP layers around LSTM. Overparameterised for 10D obs — kept for cross-run consistency. Ablation planned. | init |
| LSTM_HIDDEN_SIZE | 256 | SB3 RecurrentPPO default. Controls memory capacity. Ablation: 128 planned. | init |
| N_STEPS | 1024 | 25 sinusoidal cycles per rollout — memory horizon is NOT the sinusoidal bottleneck | audit_session |

## Noise Stress Test Parameters (legacy)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| NOISE_SIGMAS | [0, 2, 5, 10, 20] m | GPS degradation sweep range | init |

## Asymmetric Sensor Noise (Phase 2)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| NOISE_ENABLED | False -> True | Enable asymmetric sensor noise to verify plots and KS tests | dubins_session |
| NOISE_INTERCEPTOR_POS_SIGMA | 2.0 m | RTK-class GPS position noise | phase2_session |
| NOISE_INTERCEPTOR_VEL_SIGMA | 0.15 m/s | IMU integration velocity noise, well-calibrated | phase2_session |
| NOISE_INTRUDER_POS_SIGMA | 8.0 m | Radar position estimate at ~300m range, 10Hz update | phase2_session |
| NOISE_INTRUDER_CLOSE_POS_SIGMA | 1.5 m | Close-range vision tracking position noise (active inside 30 m). | sensor_model_fix |
| NOISE_INTRUDER_CLOSE_RANGE | 30.0 m | Distance threshold for radar-to-vision position-noise handover. | sensor_model_fix |
| NOISE_INTRUDER_VEL_SIGMA | 1.5 m/s | Doppler radar velocity, tangential component worse | phase2_session |
| NOISE_INTRUDER_DROPOUT_PROB | 0.05 | Probability of track loss per step (occlusion, signal loss) | phase2_session |

## Dubins Interceptor Parameters (Phase 3)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| DUBINS_ENABLED | False -> True | Dubins workflow is active by default; train_omni_paper.py explicitly asserts False when used | paper_baseline_session |
| INTERCEPTOR_MIN_SPEED | 12.0 m/s | was: 8.0 m/s — too low for fixed-wing interceptor class. Stall speed for 5-15 kg class is 10-18 m/s. Source: MDPI Drones 8(6)/217 (2024), JAFM Vol.17 No.11 (2024) | canonical_params |
| INTERCEPTOR_MAX_TURN_RATE | 75.0 deg/s | was: 60.0 deg/s. Recalculated from ω = g√(n²-1)/V at 30 m/s, 3g = 92 deg/s. 75 deg/s is conservative (~2.6g), accounting for actuator lag. Previous value of 60 deg/s was derived for 40 m/s — wrong speed. Source: Anderson, Introduction to Flight 8th ed. | canonical_params |
| INTERCEPTOR_MAX_THRUST | 8.0 m/s² | was: 12.0 m/s² — too high for fixed-wing. Forward acceleration for small electric fixed-wing is 5-10 m/s². 8.0 m/s² is the midpoint. Source: Literature review Section 1.4 | canonical_params |
| R_HEADING_SCALE | 0.5 -> 0.2 | Reduce heading-loiter exploit; with MAX_STEPS=500, max heading-only return is capped and remains below intercept bonus | paper_session_v2 |
| R_HEADING_ENABLED | True | Toggle for heading alignment reward ablation | paper_session |
| HEADING_GATE_ANGLE | 60.0 deg | D2 progress reward only active when facing target within this cone | paper_session |
| R_TIME_PENALTY | 0.0 -> 0.1 | Per-step existence penalty in Dubins mode. Full-length episode costs -50, discouraging MAX_STEPS loitering | paper_session_v2 |
| DUBINS_CURRICULUM_STAGE_1_STEPS | 300_000 | was: 400_000+. LSTM v5 reached 94% at 300k — diminishing returns beyond this. Config bug previously kept stage 1 running to 1M+ steps. | canonical_params + bug_fix |
| DUBINS_CURRICULUM_STAGE_2_STEPS | 700_000 | was: 600_000. Increased to give slow-intruder transfer stage more budget. | canonical_params |
| DUBINS_CURRICULUM_STAGE_3_STEPS | 3_000_000 | was: 1_000_000. Full-speed intruder is the hard problem and receives the majority of budget. | canonical_params |
| DUBINS_STAGE_1_SPAWN_MIN_DIST | 50.0 m | Stage 1 easier geometry for heading+closure bootstrapping | paper_session_v3 |
| DUBINS_STAGE_1_SPAWN_MAX_DIST | 150.0 m | Stage 1 upper spawn range to keep stationary-target task tractable | paper_session_v3 |
| DUBINS_STAGE_2_INTRUDER_MAX_SPEED | 5.0 m/s | Stage 2 slow intruder speed to bridge heading skill to moving-target pursuit | paper_session_v3 |
| DUBINS_CURRICULUM_HEADING | True | D3 heading curriculum enabled at reset for easier early training | paper_session |
| DUBINS_HEADING_NOISE_INITIAL | 15.0 deg | Initial reset heading noise — near aligned at start of training | paper_session |
| DUBINS_HEADING_NOISE_FINAL | 180.0 deg | Final reset heading noise — fully random after curriculum phase | paper_session |
| DUBINS_HEADING_NOISE_STEPS | 600000 | Curriculum duration in global env steps for heading noise schedule | paper_session |
| INTRUDER_MAX_ACCEL | 14.0 m/s² | was: 18.0 m/s² — no justification. DJI FPV: 13.9 m/s² verified (0-100 km/h in 2.0s, official spec). 14.0 m/s² represents FPV-class COTS intruder — the primary C-UAS threat. Source: DJI FPV official spec sheet | canonical_params |

## Curriculum Parameters (v2 — active by default)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| CURRICULUM_ENABLED | True | NEW — curriculum active in train_v2.py from start | diagnostics_session |
| CURRICULUM_INITIAL_DIST | 110.0 m | was 60.0 — must exceed SPAWN_DISTANCE_MIN=100m; rng.uniform(100, 60) raises ValueError. Start just above min to keep early task easy. | diagnostics_session |
| CURRICULUM_MAX_DIST | 400.0 m | NEW — ceiling = original SPAWN_DISTANCE_MAX | diagnostics_session |
| CURRICULUM_STEP_SIZE | 30.0 m | NEW — advance 30m per stage (was INCREMENT=25m) | diagnostics_session |
| CURRICULUM_THRESHOLD | 0.65 | was 0.70 — slightly relaxed to advance more readily during early training | diagnostics_session |
| CURRICULUM_EVAL_WINDOW | 20 | Episodes to average over for stage advancement | init |
| STAGE_ADVANCE_THRESHOLD | 0.70 | Performance-gated stage advancement requires rolling intercept rate above this threshold. | ablation_combined |
| STAGE_ADVANCE_MIN_EVALS | 3 | Number of consecutive evaluation windows above threshold required before stage advance. | ablation_combined |

## Dubins Root Cause Fix Session (2026-04-07)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| _total_steps sync | global via set_global_step() | was: per-env instance counter. With N_ENVS=4, each env saw 1/4 of global steps, delaying curriculum transitions by 4x | bug_fix_session |
| CurriculumCallback._current_max_dist | CURRICULUM_INITIAL_DIST (110.0 m) | was: hardcoded 50.0, below SPAWN_DISTANCE_MIN, causing invalid spawn-distance sampling bounds | bug_fix_session |
| VecNormalize (Dubins v3) | enabled | was: absent in train_dubins_v2; now enabled for train and eval obs normalization with shared stats | bug_fix_session |
| DUBINS_HEADING_NOISE_STEPS | DUBINS_CURRICULUM_STAGE_1_STEPS (300_000) | Keep heading-noise annealing aligned with the full stage-1 duration after canonical curriculum reallocation. | canonical_params |
| Stage 1 intruder | StationaryTarget + non-origin random spawn | was: ConstantVelocity at origin with _vel override hack and arctan2(0,0) ambiguity | bug_fix_session |
| SinusoidalWeave heading update | every 5 steps | was: every step, causing heading precession and non-stationary weave geometry | bug_fix_session |

## Eval Fix Session (VecNormalize + Stage Transfer)
| Name | Value | Rationale | Last changed |
|------|-------|-----------|--------------|
| DUBINS_EARLY_STOP_THRESHOLD | 0.95 | Raise early-stop criterion above stage-1-only performance to avoid terminating before moving-target stages. | eval_fix_session |
| DUBINS_EARLY_STOP_WINDOWS | 5 | Require sustained high performance across more windows before stopping. Reduces variance-triggered premature stop. | eval_fix_session |
| DUBINS_V4_TIMESTEPS | 4_000_000 | Extend training budget so stage 3 (full-speed intruder) receives enough optimisation steps. | eval_fix_session |