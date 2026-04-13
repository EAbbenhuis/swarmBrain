"""SwarmBrain Streamlit dashboard.

Tabs:
  1. Live Demo
  2. Training Metrics
  3. Noise Stress Test
  4. Swarm Mode

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

st.set_page_config(page_title="SwarmBrain", page_icon="🛸", layout="wide")

try:
    import pandas as pd

    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False

try:
    import plotly.graph_objects as go

    _PLOTLY_OK = True
except ImportError:
    _PLOTLY_OK = False

sys.path.insert(0, str(Path(__file__).parent))

try:
    from config import (
        ARENA_BOUND,
        DUBINS_CURRICULUM_STAGE_1_STEPS,
        DUBINS_CURRICULUM_STAGE_2_STEPS,
        LOGS_DIR,
        MODELS_DIR,
        REL_POS_NORM,
        RESULTS_DIR,
        RESULTS_TRAINING_DIR,
        ROOT_DIR,
    )
    from env.intercept_env import InterceptEnv
    from env.intruder import get_intruder
    from evaluation.evaluate import load_model_with_vecnorm, noise_sweep

    _ENV_OK = True
except Exception as exc:
    _ENV_OK = False
    _ENV_ERR = str(exc)


def _unwrap_env(vec_env: Any) -> InterceptEnv:
    """Return the raw InterceptEnv from nested VecEnv wrappers."""
    base = vec_env
    while hasattr(base, "venv"):
        base = base.venv
    return base.envs[0]


def _apply_obs_noise(obs: np.ndarray, sigma_m: float) -> np.ndarray:
    """Apply additional relative-position noise in normalized space."""
    if sigma_m <= 0.0:
        return obs
    noisy = obs.copy()
    noisy[:, 0:2] += np.random.normal(0.0, sigma_m / REL_POS_NORM, size=(obs.shape[0], 2)).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0)


def _resolve_vecnorm_path(entry: dict[str, Any], model_path: Path) -> Path | None:
    """Resolve vecnormalize path from registry entry or sibling file."""
    vp = entry.get("vecnormalize_path")
    if vp:
        candidate = Path(vp)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        if candidate.exists():
            return candidate

    sibling = model_path.with_name(f"{model_path.stem}_vecnormalize.pkl")
    if sibling.exists():
        return sibling

    return None


def _registry_models() -> list[dict[str, Any]]:
    """Load registry models with existing model file and valid vecnormalize file."""
    out: list[dict[str, Any]] = []
    registry_path = MODELS_DIR / "registry.json"
    if not registry_path.exists():
        return out

    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out

    for entry in registry:
        filename = entry.get("filename")
        if not filename:
            continue

        model_path = MODELS_DIR / filename
        if not model_path.exists():
            continue

        vecnorm_path = _resolve_vecnorm_path(entry, model_path)
        if vecnorm_path is None:
            # Selector is restricted to valid VecNormalize pairings.
            continue

        rate = float(entry.get("final_intercept_rate", 0.0))
        policy_raw = str(entry.get("policy_type", "mlp")).lower()
        policy_label = "LSTM" if policy_raw == "recurrent" else "MLP"
        dynamics = "Dubins" if bool(entry.get("dubins", False)) else "Omni"
        run_id = str(entry.get("run_id", model_path.stem))

        label = f"{run_id} | {policy_label} | {dynamics} | {rate:.0%} | [VecNorm ✓]"

        merged = dict(entry)
        merged.update(
            {
                "model_path": model_path,
                "vecnorm_path": vecnorm_path,
                "rate": rate,
                "policy_label": policy_label,
                "policy_raw": policy_raw,
                "dynamics": dynamics,
                "label": label,
            }
        )
        out.append(merged)

    out.sort(key=lambda x: x.get("rate", 0.0), reverse=True)
    return out


def _latest_eval_report_path() -> Path | None:
    """Return latest run-based evaluation report path."""
    eval_root = RESULTS_DIR / "evaluation"
    if not eval_root.exists():
        return None
    run_dirs = [p for p in eval_root.iterdir() if p.is_dir()]
    run_dirs.sort(key=lambda p: p.name, reverse=True)
    for run_dir in run_dirs:
        candidate = run_dir / "eval_report.json"
        if candidate.exists():
            return candidate
    return None


def _latest_noise_sweep_path() -> Path | None:
    """Return latest run-based noise_sweep.png path."""
    eval_root = RESULTS_DIR / "evaluation"
    if not eval_root.exists():
        return None
    run_dirs = [p for p in eval_root.iterdir() if p.is_dir()]
    run_dirs.sort(key=lambda p: p.name, reverse=True)
    for run_dir in run_dirs:
        candidate = run_dir / "noise_sweep.png"
        if candidate.exists():
            return candidate
    return None


def _latest_training_plot_path() -> Path | None:
    """Return latest training_curves.png path from run folders."""
    if not RESULTS_TRAINING_DIR.exists():
        return None
    run_dirs = [p for p in RESULTS_TRAINING_DIR.iterdir() if p.is_dir()]
    run_dirs.sort(key=lambda p: p.name, reverse=True)
    for run_dir in run_dirs:
        candidate = run_dir / "training_curves.png"
        if candidate.exists():
            return candidate
    return None


def _stage_steps(stage: int) -> int:
    """Map user stage selection to global-step offset."""
    return {
        1: 0,
        2: DUBINS_CURRICULUM_STAGE_1_STEPS + 1,
        3: DUBINS_CURRICULUM_STAGE_1_STEPS + DUBINS_CURRICULUM_STAGE_2_STEPS + 1,
    }[stage]


st.sidebar.title("SwarmBrain")
st.sidebar.markdown("RL drone intercept dashboard")

selected_entry: dict[str, Any] | None = None
selected_model_path: Path | None = None
selected_stage: int | None = None

if not _ENV_OK:
    st.sidebar.error(f"Environment unavailable: {_ENV_ERR}")
else:
    entries = _registry_models()
    if not entries:
        st.sidebar.error("No valid model+VecNormalize pairs found in models/registry.json")
    else:
        labels = [e["label"] for e in entries]
        selected_label = st.sidebar.selectbox("Model", labels)
        selected_entry = next(e for e in entries if e["label"] == selected_label)
        selected_model_path = Path(selected_entry["model_path"])

        if bool(selected_entry.get("dubins", False)):
            selected_stage = st.sidebar.selectbox(
                "Intruder difficulty",
                options=[1, 2, 3],
                index=2,
                format_func={
                    1: "Stage 1 - Stationary",
                    2: "Stage 2 - Slow (5 m/s)",
                    3: "Stage 3 - Full speed (14 m/s)",
                }.get,
            )

intruder_mode = st.sidebar.selectbox(
    "Intruder mode override",
    ["random", "constant", "random_turn", "sinusoidal"],
)

noise_sigma = st.sidebar.slider(
    "Additional observation noise (m)",
    min_value=0.0,
    max_value=20.0,
    value=0.0,
    step=0.5,
)

episode_seed = st.sidebar.number_input("Episode seed", min_value=0, value=42, step=1)


tab1, tab2, tab3, tab4 = st.tabs(["Live Demo", "Training Metrics", "Noise Stress Test", "Swarm Mode"])

with tab1:
    st.header("Live Demo")

    if not _ENV_OK:
        st.error(f"Environment unavailable: {_ENV_ERR}")
    elif selected_model_path is None or selected_entry is None:
        st.info("Select a valid model from the sidebar.")
    else:
        if st.button("Run Episode"):
            try:
                env = InterceptEnv(render_mode="rgb_array")
                if selected_stage is not None:
                    env._total_steps = _stage_steps(selected_stage)

                model, vec_env, policy_type, _used_vecnorm, _vecnorm_path = load_model_with_vecnorm(
                    str(selected_model_path),
                    env,
                    MODELS_DIR / "registry.json",
                )

                raw_env = _unwrap_env(vec_env)
                if selected_stage is not None:
                    raw_env._total_steps = _stage_steps(selected_stage)

                obs = vec_env.reset()

                if intruder_mode != "random" and raw_env._intruder is not None:
                    raw_env._intruder = get_intruder(
                        intruder_mode,
                        seed=int(episode_seed),
                        pos=raw_env.intruder_pos,
                    )
                    raw_env._last_mode = intruder_mode

                frame_slot = st.empty()
                result_slot = st.empty()

                done = False
                infos = [{}]

                if policy_type == "recurrent":
                    lstm_states = None
                    episode_starts = np.ones((1,), dtype=bool)
                    while not done:
                        obs_in = _apply_obs_noise(obs, noise_sigma)
                        action, lstm_states = model.predict(
                            obs_in,
                            state=lstm_states,
                            episode_start=episode_starts,
                            deterministic=True,
                        )
                        obs, _reward, dones, infos = vec_env.step(action)
                        done = bool(dones[0])
                        episode_starts = np.array([done], dtype=bool)
                        frame_slot.image(raw_env.render(), use_container_width=True)
                        time.sleep(0.05)
                else:
                    while not done:
                        obs_in = _apply_obs_noise(obs, noise_sigma)
                        action, _ = model.predict(obs_in, deterministic=True)
                        obs, _reward, dones, infos = vec_env.step(action)
                        done = bool(dones[0])
                        frame_slot.image(raw_env.render(), use_container_width=True)
                        time.sleep(0.05)

                info = infos[0] if infos else {}
                if info.get("intercept", False):
                    result_slot.success(
                        f"INTERCEPT in {info.get('steps', 0)} steps | final distance {info.get('distance', 0.0):.2f} m"
                    )
                elif info.get("out_of_bounds", False):
                    result_slot.error(
                        f"OUT OF BOUNDS | final distance {info.get('distance', 0.0):.2f} m"
                    )
                else:
                    result_slot.warning(
                        f"TIMEOUT at {info.get('steps', 0)} steps | final distance {info.get('distance', 0.0):.2f} m"
                    )

                vec_env.close()
            except Exception as exc:
                st.error(f"Episode replay failed: {exc}")

with tab2:
    st.header("Training Metrics")

    if not _PANDAS_OK:
        st.error("pandas is required for metrics plots")
    elif not _PLOTLY_OK:
        st.error("plotly is required for metrics plots")
    else:
        metric_candidates = sorted(LOGS_DIR.glob("metrics*.csv"))
        if metric_candidates:
            metric_name = st.selectbox("Metrics CSV", [p.name for p in metric_candidates])
            metric_path = next(p for p in metric_candidates if p.name == metric_name)
            try:
                df = pd.read_csv(metric_path)
                if {"timestep", "mean_reward", "ep_len_mean"}.issubset(df.columns) and not df.empty:
                    fig_reward = go.Figure()
                    fig_reward.add_trace(
                        go.Scatter(x=df["timestep"], y=df["mean_reward"], mode="lines", name="mean_reward")
                    )
                    fig_reward.update_layout(title="Mean Reward", xaxis_title="Timesteps", yaxis_title="Reward")
                    st.plotly_chart(fig_reward, use_container_width=True)

                    fig_len = go.Figure()
                    fig_len.add_trace(
                        go.Scatter(x=df["timestep"], y=df["ep_len_mean"], mode="lines", name="ep_len_mean")
                    )
                    fig_len.update_layout(title="Episode Length", xaxis_title="Timesteps", yaxis_title="Steps")
                    st.plotly_chart(fig_len, use_container_width=True)
                else:
                    st.info("Selected metrics file is empty or missing required columns")
            except Exception as exc:
                st.error(f"Failed to read metrics file: {exc}")
        else:
            st.info("No metrics CSV files found in logs/")

        training_plot = _latest_training_plot_path()
        if training_plot is not None:
            st.image(str(training_plot), caption=f"Latest training plot: {training_plot.parent.name}", use_container_width=True)

        eval_report_path = _latest_eval_report_path()
        if eval_report_path is not None:
            try:
                report = json.loads(eval_report_path.read_text(encoding="utf-8"))
                st.subheader("Latest Evaluation Report")
                c1, c2, c3 = st.columns(3)
                c1.metric("Intercept rate", f"{100.0 * float(report.get('intercept_rate', 0.0)):.1f}%")
                c2.metric("Mean reward", f"{float(report.get('mean_reward', 0.0)):.2f}")
                c3.metric("Mean steps to intercept", f"{float(report.get('mean_steps_to_intercept', 0.0)):.1f}")
                st.caption(f"Source: {eval_report_path}")
            except Exception as exc:
                st.error(f"Failed to load latest eval report: {exc}")

with tab3:
    st.header("Noise Stress Test")

    latest_noise = _latest_noise_sweep_path() if _ENV_OK else None
    if latest_noise is not None:
        st.image(str(latest_noise), caption=f"Latest noise sweep: {latest_noise.parent.name}", use_container_width=True)

    if not _ENV_OK or selected_model_path is None:
        st.info("Select a valid model to run a noise sweep")
    else:
        if st.button("Run Noise Sweep (30 episodes/sigma)"):
            try:
                with st.spinner("Running noise sweep..."):
                    noise_sweep(
                        model_path=str(selected_model_path),
                        n_episodes=30,
                        stage=selected_stage,
                    )
                st.success("Noise sweep finished")
                latest_noise = _latest_noise_sweep_path()
                if latest_noise is not None:
                    st.image(str(latest_noise), use_container_width=True)
            except Exception as exc:
                st.error(f"Noise sweep failed: {exc}")

with tab4:
    st.header("Swarm Mode")
    st.info("Swarm mode is currently disabled for VecNormalize-based paper models.")
