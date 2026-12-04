"""
EHS Predictive Safety Platform (Streamlit App)
Palette: Deep Sea Blue (#0A2540 / #133B5C), Foam White (#F4F8FB / #FFFFFF), Sunset Orange (#EA580C)
UX Principles Applied:
  Aesthetic-Usability, Proximity, Common Region, Uniform Connectedness, Similarity,
  Von Restorff, Zeigarnik, Goal-Gradient, Progressive Disclosure, Tesler's Law,
  Prägnanz, Occam's Razor, Serial Position, Recognition over Recall, Pareto (80/20),
  Default Effect, Paradox of the Active User, Cognitive Load, Parkinson's Law, Peak-End Rule.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_generator import (
    DEPARTMENTS,
    HAZARD_TEMPLATES,
    INCIDENTS_CSV,
    OBSERVATIONS_CSV,
    SEVERITY_LEVELS,
    SHIFTS,
    TRAININGS_CSV,
    WORKER_TYPES,
    append_live_batch,
    generate_initial_datasets,
)
from external_datasets import load_ehs_custom_samples, load_plant1_observations, load_stefanini_dataset
from train_models import (
    CAPA_RECOMMENDER_PATH,
    DELAY_MODEL_PATH,
    METRICS_PATH,
    NLP_MODEL_PATH,
    SEVERITY_MODEL_PATH,
    train_all_models,
)

# Color tokens
DEEP_SEA = "#0A2540"
OCEAN_MID = "#133B5C"
OCEAN_SOFT = "#2B6CB0"
SEA_MIST = "#94B8D0"
FOAM_WHITE = "#F4F8FB"
PURE_WHITE = "#FFFFFF"
DIVIDER = "#D6E3EE"
SUNSET = "#EA580C"
SUNSET_LIGHT = "#FB923C"
TEXT_MUTED = "#47627D"

st.set_page_config(
    page_title="EHS Predictive Safety Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, disciplined CSS: Deep Sea Blue, Foam White, Sunset Orange
# Strictly adheres to clean flat design (no glows, no pills, no colored left borders, no dots).
st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {FOAM_WHITE};
        color: {DEEP_SEA};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {DEEP_SEA};
        color: {FOAM_WHITE};
    }}
    section[data-testid="stSidebar"] * {{
        color: {FOAM_WHITE};
    }}
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stNumberInput label {{
        color: #CBDCEB !important;
    }}
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
        background-color: {OCEAN_MID} !important;
        border-color: #265175 !important;
        color: {PURE_WHITE} !important;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        background-color: {OCEAN_MID};
        color: {PURE_WHITE};
        border: 1px solid #2A5B84;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: {SUNSET};
        border-color: {SUNSET};
        color: {PURE_WHITE};
    }}
    .hero-band {{
        background-color: {DEEP_SEA};
        color: {PURE_WHITE};
        padding: 22px 26px;
        border-radius: 8px;
        margin-bottom: 18px;
    }}
    .hero-band h1 {{
        color: {PURE_WHITE};
        font-size: 1.75rem;
        margin: 0 0 6px 0;
        font-weight: 700;
        letter-spacing: -0.02em;
    }}
    .hero-band p {{
        color: #CBDCEB;
        margin: 0;
        font-size: 0.95rem;
    }}
    .goal-strip {{
        background-color: {PURE_WHITE};
        border-top: 1px solid {DIVIDER};
        border-bottom: 1px solid {DIVIDER};
        padding: 14px 18px;
        margin-bottom: 18px;
    }}
    .goal-header {{
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
        font-weight: 600;
        color: {DEEP_SEA};
        margin-bottom: 8px;
    }}
    .goal-track {{
        width: 100%;
        height: 10px;
        background-color: #DCE7F0;
        border-radius: 5px;
        overflow: hidden;
    }}
    .goal-fill {{
        height: 100%;
        background-color: {SUNSET};
        border-radius: 5px;
    }}
    .region-label {{
        font-size: 0.8rem;
        font-weight: 700;
        color: {TEXT_MUTED};
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }}
    .takeaway-bar {{
        background-color: {DEEP_SEA};
        color: {PURE_WHITE};
        padding: 16px 20px;
        border-radius: 6px;
        margin-top: 16px;
        font-size: 0.95rem;
    }}
    .takeaway-bar strong {{
        color: {SUNSET_LIGHT};
    }}
    div[data-testid="stMetricValue"] {{
        color: {DEEP_SEA};
        font-weight: 700;
    }}
    button[data-baseweb="tab"] {{
        color: {TEXT_MUTED};
        font-weight: 600;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {DEEP_SEA} !important;
        border-bottom-color: {SUNSET} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plotly(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=FOAM_WHITE,
        plot_bgcolor=PURE_WHITE,
        font=dict(color=DEEP_SEA, family="sans-serif", size=12),
        title_font=dict(size=15, color=DEEP_SEA),
        margin=dict(t=48, b=36, l=42, r=24),
        xaxis=dict(gridcolor="#E8F0F6", linecolor=DIVIDER),
        yaxis=dict(gridcolor="#E8F0F6", linecolor=DIVIDER),
    )
    return fig


def ensure_artifacts():
    if not (INCIDENTS_CSV.exists() and TRAININGS_CSV.exists() and OBSERVATIONS_CSV.exists()):
        generate_initial_datasets()
    if not (SEVERITY_MODEL_PATH.exists() and DELAY_MODEL_PATH.exists() and NLP_MODEL_PATH.exists()):
        train_all_models()


def load_data():
    inc = pd.read_csv(INCIDENTS_CSV)
    trn = pd.read_csv(TRAININGS_CSV)
    obs = pd.read_csv(OBSERVATIONS_CSV)
    inc["Date_dt"] = pd.to_datetime(inc["Date"], errors="coerce")
    trn["Date_dt"] = pd.to_datetime(trn["Training_Date"], errors="coerce")
    obs["Date_dt"] = pd.to_datetime(obs["Date"], errors="coerce")
    return inc, trn, obs


@st.cache_resource
def load_models(cache_buster: str):
    try:
        sev_model = joblib.load(SEVERITY_MODEL_PATH)
        del_model = joblib.load(DELAY_MODEL_PATH)
        nlp_model = joblib.load(NLP_MODEL_PATH)
        capa_rec = joblib.load(CAPA_RECOMMENDER_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return sev_model, del_model, nlp_model, capa_rec, metrics
    except Exception:
        # Cross-version Python/NumPy/scikit-learn unpickle fallback: retrain cleanly in current runtime
        train_all_models()
        sev_model = joblib.load(SEVERITY_MODEL_PATH)
        del_model = joblib.load(DELAY_MODEL_PATH)
        nlp_model = joblib.load(NLP_MODEL_PATH)
        capa_rec = joblib.load(CAPA_RECOMMENDER_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return sev_model, del_model, nlp_model, capa_rec, metrics


ensure_artifacts()
if "model_version" not in st.session_state:
    st.session_state.model_version = str(METRICS_PATH.stat().st_mtime)
if "stream_batches" not in st.session_state:
    st.session_state.stream_batches = 0

# =============================================================================
# SIDEBAR: LAW OF COMMON REGION + DEFAULT EFFECT + PROGRESSIVE DISCLOSURE
# =============================================================================
with st.sidebar:
    st.markdown("### EHS Control Panel")
    st.caption("Continuous synthetic data stream and model controls.")

    live_mode = st.toggle(
        "Auto-Stream Synthetic Data",
        value=False,
        help="Appends new synthetic incidents, observations, and training sessions automatically.",
    )

    with st.expander("Stream Settings", expanded=False):
        stream_interval = st.slider("Interval (seconds)", min_value=3, max_value=15, value=5)
        batch_inc = st.number_input("Incidents per batch", min_value=1, max_value=20, value=3)
        batch_obs = st.number_input("Observations per batch", min_value=1, max_value=30, value=6)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Add Batch", use_container_width=True):
            res = append_live_batch(n_incidents=int(batch_inc), n_observations=int(batch_obs), n_trainings=1)
            st.session_state.stream_batches += 1
            st.toast(f"Added {res['added_incidents']} incidents and {res['added_observations']} observations.")
            st.rerun()
    with c2:
        if st.button("Retrain ML", use_container_width=True):
            with st.spinner("Retraining models on updated data..."):
                train_all_models()
                st.session_state.model_version = str(time.time())
            st.toast("Models retrained on latest dataset.")
            st.rerun()

    st.divider()
    all_depts = sorted(DEPARTMENTS.keys())
    selected_dept = st.selectbox("Department Filter", ["All Departments"] + all_depts, index=0)
    selected_depts = all_depts if selected_dept == "All Departments" else [selected_dept]

    inc_tmp_dates = pd.to_datetime(pd.read_csv(INCIDENTS_CSV, usecols=["Date"])["Date"], errors="coerce")
    avail_years = sorted(inc_tmp_dates.dt.year.dropna().astype(int).unique().tolist(), reverse=True)
    year_options = ["All Years"] + [str(y) for y in avail_years]
    default_yr_idx = 1 if len(year_options) > 1 else 0
    selected_year = st.selectbox("Year Filter", year_options, index=default_yr_idx)

    month_names = [
        "All Months", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    selected_month = st.selectbox("Month Filter", month_names, index=0)

    with st.expander("Dataset Maintenance", expanded=False):
        if st.button("Reset to 2,200 Initial Rows", use_container_width=True):
            with st.spinner("Resetting synthetic data and retraining..."):
                generate_initial_datasets()
                train_all_models()
                st.session_state.model_version = str(time.time())
                st.session_state.stream_batches = 0
            st.rerun()

if live_mode:
    append_live_batch(n_incidents=int(batch_inc), n_observations=int(batch_obs), n_trainings=1)
    st.session_state.stream_batches += 1

inc_df, trn_df, obs_df = load_data()
sev_model, del_model, nlp_model, capa_rec, metrics = load_models(st.session_state.model_version)

inc_f = inc_df[inc_df["Dept"].isin(selected_depts)].copy()
trn_f = trn_df[trn_df["Dept"].isin(selected_depts)].copy()
obs_f = obs_df[obs_df["Dept"].isin(selected_depts)].copy()

if selected_year != "All Years":
    yr_int = int(selected_year)
    inc_f = inc_f[inc_f["Date_dt"].dt.year == yr_int]
    trn_f = trn_f[trn_f["Date_dt"].dt.year == yr_int]
    obs_f = obs_f[obs_f["Date_dt"].dt.year == yr_int]

if selected_month != "All Months":
    mo_int = month_names.index(selected_month)
    inc_f = inc_f[inc_f["Date_dt"].dt.month == mo_int]
    trn_f = trn_f[trn_f["Date_dt"].dt.month == mo_int]
    obs_f = obs_f[obs_f["Date_dt"].dt.month == mo_int]

# Hero Band (Deep Sea Blue + Foam White)
status_line = (
    f"Streaming active, batch {st.session_state.stream_batches} ({len(inc_df):,} incidents, {len(obs_df):,} observations)"
    if live_mode
    else f"Dataset loaded: {len(inc_df):,} incidents, {len(obs_df):,} observations, {len(trn_df):,} training sessions"
)
st.markdown(
    f"""
    <div class="hero-band">
        <h1>EHS Predictive Safety Platform</h1>
        <p>{status_line}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Goal-Gradient + Zeigarnik Effect Strip (CAPA Closure Progress toward 100% Goal)
total_inc = len(inc_f)
closed_inc = int((inc_f["Status"] == "Closed").sum())
open_inc = total_inc - closed_inc
closure_pct = (100.0 * closed_inc / total_inc) if total_inc else 0.0

st.markdown(
    f"""
    <div class="goal-strip">
        <div class="goal-header">
            <span>CAPA Closure Progress Toward 100% Plant Target</span>
            <span>{closure_pct:.1f}% closed ({open_inc:,} open actions remaining)</span>
        </div>
        <div class="goal-track">
            <div class="goal-fill" style="width: {min(100.0, closure_pct):.1f}%;"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Safety Overview",
    "Pareto and Pyramid EDA",
    "ML Risk Predictor",
    "NLP Hazard and CAPA",
    "Multi-Plant and Multimodal",
    "Model Evaluation",
])

# =============================================================================
# TAB 1: SAFETY OVERVIEW (PROXIMITY, SERIAL POSITION, PARETO, PROGRESSIVE DISCLOSURE)
# =============================================================================
with tab1:
    near_miss = int((inc_f["Category"] == "Near Miss").sum())
    high_med = int(inc_f["Category"].isin(["Medium Severity", "High Severity"]).sum())
    delay_rate = 100.0 * inc_f["Closure_Delayed"].mean() if total_inc else 0.0
    total_man_hrs = float(trn_f["Training_Man_Hours"].sum())

    # Law of Proximity + Common Region: Two clearly separated metric groups
    grp_left, grp_right = st.columns(2, gap="large")
    with grp_left:
        st.markdown('<div class="region-label">Incident Exposure</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        a1.metric("Total Incidents", f"{total_inc:,}")
        a2.metric("Near Misses", f"{near_miss:,}")
        a3.metric("Med / High Severity", f"{high_med:,}")
    with grp_right:
        st.markdown('<div class="region-label">Closure Discipline and Training</div>', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        b1.metric("Open CAPAs", f"{open_inc:,}")
        b2.metric("Overdue CAPA Rate", f"{delay_rate:.1f}%")
        b3.metric("Training Man-Hours", f"{total_man_hrs:,.0f}")

    st.divider()

    if selected_month == "All Months":
        inc_f["Period"] = inc_f["Date_dt"].dt.to_period("M").astype(str)
        trn_f["Period"] = trn_f["Date_dt"].dt.to_period("M").astype(str)
        x_label = "Month"
        inc_chart_title = f"Monthly Incidents by Severity ({selected_year})"
        trn_chart_title = f"Monthly Training Man-Hours and Participants ({selected_year})"
    else:
        inc_f["Period"] = inc_f["Date_dt"].dt.strftime("%Y-%m-%d")
        trn_f["Period"] = trn_f["Date_dt"].dt.strftime("%Y-%m-%d")
        x_label = "Date"
        inc_chart_title = f"Daily Incidents by Severity ({selected_month} {selected_year})"
        trn_chart_title = f"Daily Training Man-Hours and Participants ({selected_month} {selected_year})"

    m_inc = inc_f.groupby(["Period", "Category"]).size().reset_index(name="Count")
    m_trn = trn_f.groupby("Period").agg(
        Participants=("Participants_Attended", "sum"),
        Man_Hours=("Training_Man_Hours", "sum"),
    ).reset_index()

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_inc = px.bar(
            m_inc, x="Period", y="Count", color="Category",
            category_orders={"Category": SEVERITY_LEVELS},
            color_discrete_map={
                "Near Miss": "#BFD7EA",
                "No Severity": "#7FA9C9",
                "Low Severity": "#2B6CB0",
                "Medium Severity": SUNSET_LIGHT,
                "High Severity": SUNSET,
            },
            title=inc_chart_title,
        )
        style_plotly(fig_inc, height=360)
        fig_inc.update_layout(xaxis_title=x_label, yaxis_title="Incidents", legend_title="")
        st.plotly_chart(fig_inc, use_container_width=True)

    with ch2:
        fig_trn = go.Figure()
        fig_trn.add_trace(go.Bar(x=m_trn["Period"], y=m_trn["Man_Hours"], name="Training Man-Hours", marker_color=OCEAN_MID))
        fig_trn.add_trace(go.Scatter(
            x=m_trn["Period"], y=m_trn["Participants"], name="Participants",
            mode="lines+markers", yaxis="y2", line=dict(color=SUNSET, width=2.5),
        ))
        style_plotly(fig_trn, height=360)
        fig_trn.update_layout(
            title=trn_chart_title,
            xaxis_title=x_label,
            yaxis=dict(title="Man-Hours"),
            yaxis2=dict(title="Participants", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_trn, use_container_width=True)

    # Progressive Disclosure: Raw incident feed tucked in expander to lower cognitive load
    with st.expander("View Latest 15 Incident Records", expanded=False):
        recent_cols = ["Sr_No", "Date", "Dept", "Location", "Category", "Hazard_Type", "Shift", "Status", "Closure_Delayed", "Description"]
        st.dataframe(
            inc_f.sort_values("Sr_No", ascending=False)[recent_cols].head(15),
            use_container_width=True,
            hide_index=True,
        )

    # Peak-End Rule + Pareto Callout
    top_hazards = inc_f["Hazard_Type"].value_counts()
    if len(top_hazards) >= 2:
        top2_share = 100.0 * top_hazards.iloc[:2].sum() / max(1, total_inc)
        top_dept = inc_f["Dept"].value_counts().index[0]
        st.markdown(
            f"""
            <div class="takeaway-bar">
                <strong>Priority Focus (Pareto 80/20):</strong> {top_hazards.index[0]} and {top_hazards.index[1]} account for
                <strong>{top2_share:.1f}%</strong> of filtered incidents, with highest concentration in <strong>{top_dept}</strong>.
                Target refresher training and open CAPA closure in {top_dept} first.
            </div>
            """,
            unsafe_allow_html=True,
        )

# =============================================================================
# TAB 2: PARETO & HEINRICH SAFETY PYRAMID EDA
# =============================================================================
with tab2:
    e1, e2 = st.columns(2)
    with e1:
        pyramid_df = pd.DataFrame({
            "Stage": [
                "High / Medium Severity",
                "Low Severity",
                "No Severity (First Aid)",
                "Near Miss",
                "Safety Observations",
            ],
            "Count": [
                int(inc_f["Category"].isin(["High Severity", "Medium Severity"]).sum()),
                int((inc_f["Category"] == "Low Severity").sum()),
                int((inc_f["Category"] == "No Severity").sum()),
                int((inc_f["Category"] == "Near Miss").sum()),
                len(obs_f),
            ],
        })
        fig_pyr = px.funnel(
            pyramid_df, x="Count", y="Stage",
            title="Heinrich Safety Pyramid (Leading vs Lagging)",
            color="Stage",
            color_discrete_sequence=[SUNSET, SUNSET_LIGHT, OCEAN_SOFT, OCEAN_MID, DEEP_SEA],
        )
        style_plotly(fig_pyr, height=380)
        fig_pyr.update_layout(showlegend=False)
        st.plotly_chart(fig_pyr, use_container_width=True)

    with e2:
        haz_counts = inc_f["Hazard_Type"].value_counts().reset_index()
        haz_counts.columns = ["Hazard_Type", "Count"]
        haz_counts["Cum_Pct"] = 100.0 * haz_counts["Count"].cumsum() / max(1, haz_counts["Count"].sum())

        fig_par = go.Figure()
        fig_par.add_trace(go.Bar(x=haz_counts["Hazard_Type"], y=haz_counts["Count"], name="Incidents", marker_color=OCEAN_MID))
        fig_par.add_trace(go.Scatter(
            x=haz_counts["Hazard_Type"], y=haz_counts["Cum_Pct"], name="Cumulative %",
            yaxis="y2", mode="lines+markers", line=dict(color=SUNSET, width=2.5),
        ))
        style_plotly(fig_par, height=380)
        fig_par.update_layout(
            title="Hazard Pareto Analysis",
            yaxis=dict(title="Incident Count"),
            yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 105], showgrid=False),
            legend=dict(orientation="h", y=-0.3),
        )
        st.plotly_chart(fig_par, use_container_width=True)

    e3, e4 = st.columns(2)
    with e3:
        inc_f["Elevated_Risk"] = inc_f["Category"].isin(["Low Severity", "Medium Severity", "High Severity"]).astype(int)
        hm = inc_f.pivot_table(index="Dept", columns="Shift", values="Elevated_Risk", aggfunc="mean").fillna(0) * 100
        fig_hm = px.imshow(
            hm.round(1), text_auto=True,
            color_continuous_scale=[[0.0, FOAM_WHITE], [0.5, SEA_MIST], [0.78, SUNSET_LIGHT], [1.0, SUNSET]],
            title="Elevated Severity Rate (%) by Department and Shift",
            labels=dict(color="Elevated Risk %"),
        )
        style_plotly(fig_hm, height=360)
        st.plotly_chart(fig_hm, use_container_width=True)

    with e4:
        inc_f["Training_Bucket"] = pd.cut(
            inc_f["Recent_Dept_Training_Hrs"],
            bins=[-1, 20, 50, 90, 500],
            labels=["0-20h", "20-50h", "50-90h", "90h+"],
        )
        trn_imp = inc_f.groupby("Training_Bucket", observed=False).agg(
            Elevated_Severity_Pct=("Elevated_Risk", lambda s: 100.0 * s.mean()),
            Overdue_CAPA_Pct=("Closure_Delayed", lambda s: 100.0 * s.mean()),
        ).reset_index()
        fig_ti = px.bar(
            trn_imp.melt(id_vars="Training_Bucket", var_name="Metric", value_name="Percentage"),
            x="Training_Bucket", y="Percentage", color="Metric", barmode="group",
            title="Recent 45-Day Training Hours vs Severity and Overdue CAPAs",
            color_discrete_map={"Elevated_Severity_Pct": SUNSET, "Overdue_CAPA_Pct": DEEP_SEA},
        )
        style_plotly(fig_ti, height=360)
        fig_ti.update_layout(xaxis_title="Recent Dept Training Man-Hours", yaxis_title="Rate (%)", legend_title="")
        st.plotly_chart(fig_ti, use_container_width=True)

# =============================================================================
# TAB 3: ML RISK PREDICTOR (VON RESTORFF CTA + RECOGNITION OVER RECALL + PEAK-END)
# =============================================================================
with tab3:
    st.subheader("Predict Incident Severity and CAPA Closure Delay Risk")
    p_left, p_right = st.columns([1, 1.35], gap="large")

    with p_left:
        with st.form("risk_predictor_form"):
            st.markdown('<div class="region-label">Operational Context</div>', unsafe_allow_html=True)
            dept_in = st.selectbox("Department", sorted(DEPARTMENTS.keys()))
            hazard_in = st.selectbox("Hazard Type", sorted(HAZARD_TEMPLATES.keys()))
            shift_in = st.selectbox("Shift", SHIFTS, index=2)
            worker_in = st.selectbox("Worker Type", WORKER_TYPES)

            st.markdown('<div class="region-label" style="margin-top:12px;">Exposure and Controls</div>', unsafe_allow_html=True)
            exp_in = st.slider("Worker Experience (Months)", 1, 120, 6)
            ot_in = st.slider("Overtime Hours Today", 0.0, 4.0, 2.0, step=0.5)
            ppe_in = st.radio("PPE Compliance", [1, 0], format_func=lambda x: "Compliant" if x == 1 else "Non-Compliant", horizontal=True)
            trn_hrs_in = st.slider("Recent Dept Training Man-Hours (45 Days)", 0.0, 150.0, 25.0, step=5.0)

            with st.expander("CAPA Tracking Parameters", expanded=False):
                rep_in = st.selectbox("Investigation Report Status", ["Not Submitted", "Submitted"])
                target_days_in = st.selectbox("CAPA Target Window (Days)", [14, 21, 30, 45], index=1)

            # Von Restorff Effect: Sunset Orange primary button
            st.form_submit_button("Run Risk Prediction", type="primary", use_container_width=True)

    with p_right:
        sev_input = pd.DataFrame([{
            "Dept": dept_in,
            "Hazard_Type": hazard_in,
            "Shift": shift_in,
            "Worker_Type": worker_in,
            "Experience_Months": exp_in,
            "Overtime_Hrs": ot_in,
            "PPE_Compliance": ppe_in,
            "Recent_Dept_Training_Hrs": trn_hrs_in,
        }])
        sev_probs = sev_model.predict_proba(sev_input)[0]
        sev_classes = list(sev_model.classes_)
        pred_sev = sev_classes[int(np.argmax(sev_probs))]

        sev_weights = {"Near Miss": 15, "No Severity": 35, "Low Severity": 60, "Medium Severity": 82, "High Severity": 100}
        risk_index = sum(prob * sev_weights.get(cls, 50) for cls, prob in zip(sev_classes, sev_probs))

        del_input = pd.DataFrame([{
            "Dept": dept_in,
            "Hazard_Type": hazard_in,
            "Category": pred_sev,
            "Report_Status": rep_in,
            "Shift": shift_in,
            "Target_Days": target_days_in,
            "Recent_Dept_Training_Hrs": trn_hrs_in,
            "Overtime_Hrs": ot_in,
        }])
        delay_prob = float(del_model.predict_proba(del_input)[0][1]) * 100.0

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Severity", pred_sev)
        r2.metric("Composite Risk Index", f"{risk_index:.0f} / 100")
        r3.metric("CAPA Delay Risk", f"{delay_prob:.1f}%")

        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_index,
            title={"text": "Composite Safety Risk Index", "font": {"color": DEEP_SEA, "size": 15}},
            number={"font": {"color": DEEP_SEA}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": DEEP_SEA},
                "bar": {"color": DEEP_SEA},
                "steps": [
                    {"range": [0, 35], "color": "#DCE7F0"},
                    {"range": [35, 65], "color": SEA_MIST},
                    {"range": [65, 100], "color": SUNSET_LIGHT},
                ],
                "threshold": {"line": {"color": SUNSET, "width": 4}, "thickness": 0.75, "value": 65},
            },
        ))
        fig_g.update_layout(height=230, paper_bgcolor=FOAM_WHITE, margin=dict(t=42, b=8, l=24, r=24))
        st.plotly_chart(fig_g, use_container_width=True)

        prob_df = pd.DataFrame({"Severity": sev_classes, "Probability (%)": sev_probs * 100})
        prob_df["Order"] = prob_df["Severity"].map({s: i for i, s in enumerate(SEVERITY_LEVELS)})
        prob_df = prob_df.sort_values("Order")
        bar_colors = [SUNSET if s == pred_sev else OCEAN_MID for s in prob_df["Severity"]]
        fig_p = go.Figure(go.Bar(
            x=prob_df["Severity"], y=prob_df["Probability (%)"],
            marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in prob_df["Probability (%)"]],
            textposition="outside",
        ))
        style_plotly(fig_p, height=250)
        fig_p.update_layout(title="Severity Class Probabilities", yaxis_range=[0, 108], yaxis_title="Probability (%)")
        st.plotly_chart(fig_p, use_container_width=True)

        # Peak-End Rule: Decisive closing action
        if delay_prob >= 60 or risk_index >= 65:
            action_msg = (
                f"High intervention priority in {dept_in}. Verify PPE compliance before shift handover, "
                f"require investigation submission within 48 hours, and assign a backup CAPA owner."
            )
        elif delay_prob >= 35 or risk_index >= 40:
            action_msg = (
                f"Moderate risk profile in {dept_in}. Schedule a 7-day midpoint CAPA verification and "
                f"conduct a targeted toolbox talk on {hazard_in}."
            )
        else:
            action_msg = (
                f"Controlled risk profile in {dept_in}. Maintain standard target closure tracking "
                f"within the {target_days_in}-day window."
            )
        st.markdown(f'<div class="takeaway-bar"><strong>Recommended Next Action:</strong> {action_msg}</div>', unsafe_allow_html=True)

# =============================================================================
# TAB 4: NLP HAZARD CLASSIFIER & CAPA RECOMMENDER (PARADOX OF ACTIVE USER)
# =============================================================================
with tab4:
    st.subheader("Classify an Incident Description and Retrieve Matching CAPAs")

    samples = {
        "Sharp-Edge Cut": "Contract operator was trimming stamper pad with cutter blade on Sticky Line 2 and sustained a cut on the left index finger.",
        "Electrical Sparking": "Smoke and sparking noticed in cable tray near oven control panel due to overheated sensing cable and short circuit.",
        "Machine Guarding": "Operator bypassed safety cover on 250 kg mixer while discharge screw was rotating, risking fingertip entanglement.",
    }
    if "nlp_text" not in st.session_state:
        st.session_state.nlp_text = samples["Sharp-Edge Cut"]

    selected_sample = st.radio(
        "Quick Sample Scenario (or type your own below)",
        list(samples.keys()),
        horizontal=True,
    )
    if st.button("Load Selected Sample"):
        st.session_state.nlp_text = samples[selected_sample]

    user_text = st.text_area("Incident Description", value=st.session_state.nlp_text, height=105)

    if user_text.strip():
        probs = nlp_model.predict_proba([user_text])[0]
        classes = list(nlp_model.classes_)
        top_idx = int(np.argmax(probs))
        pred_haz = classes[top_idx]
        conf = float(probs[top_idx]) * 100.0

        nc1, nc2 = st.columns([1, 1.4], gap="large")
        with nc1:
            st.metric("Predicted Hazard Category", pred_haz, delta=f"{conf:.1f}% confidence")
            top5 = sorted(zip(classes, probs * 100), key=lambda x: x[1], reverse=True)[:5]
            df_top = pd.DataFrame(top5, columns=["Hazard", "Confidence (%)"])
            fig_nlp = go.Figure(go.Bar(
                x=df_top["Confidence (%)"], y=df_top["Hazard"], orientation="h",
                marker_color=[SUNSET if i == 0 else OCEAN_MID for i in range(len(df_top))],
                text=[f"{v:.1f}%" for v in df_top["Confidence (%)"]],
                textposition="outside",
            ))
            style_plotly(fig_nlp, height=280)
            fig_nlp.update_layout(title="Top Hazard Predictions", yaxis=dict(autorange="reversed"), xaxis_range=[0, 112])
            st.plotly_chart(fig_nlp, use_container_width=True)

        with nc2:
            st.markdown("#### Matching Historical Corrective Actions")
            vec = capa_rec["vectorizer"].transform([user_text])
            dists, indices = capa_rec["nn"].kneighbors(vec, n_neighbors=3)
            kb = capa_rec["kb"]
            top_capa = ""
            for rank, (dist, idx) in enumerate(zip(dists[0], indices[0])):
                row = kb.iloc[int(idx)]
                sim = max(0.0, (1.0 - float(dist)) * 100.0)
                if rank == 0:
                    top_capa = str(row["Corrective_Action"])
                with st.expander(f"Similar Case ({sim:.0f}% match) — {row['Dept']} / {row['Hazard_Type']} ({row['Category']})", expanded=(rank == 0)):
                    st.markdown(f"**Incident:** {row['Description']}")
                    st.markdown(f"**Root Cause:** {row['Cause']}")
                    st.markdown(f"**Corrective Action:** {row['Corrective_Action']}")

            if top_capa:
                st.markdown(
                    f'<div class="takeaway-bar"><strong>Primary CAPA Recommendation:</strong> {top_capa}</div>',
                    unsafe_allow_html=True,
                )

# =============================================================================
# TAB 5: MULTI-PLANT BENCHMARK (KAGGLE STEFANINI) & MULTIMODAL (HF EHS_CUSTOM)
# =============================================================================
with tab5:
    st.subheader("Plant 1 Visual Audit, Multi-Plant Benchmark, and Multimodal Samples")
    p1_obs = load_plant1_observations()
    stef_df = load_stefanini_dataset()
    ehs_samples = load_ehs_custom_samples()

    if not p1_obs.empty:
        st.markdown('<div class="region-label">Plant 1 Observation Master Photos (Compressed from 876 MB to 18 MB)</div>', unsafe_allow_html=True)
        pk1, pk2, pk3, pk4 = st.columns(4)
        paired_cnt = int(((p1_obs["Before_Path"] != "") & (p1_obs["After_Path"] != "")).sum())
        p1_closed_pct = 100.0 * (p1_obs["Status"] == "Closed").mean()
        pk1.metric("Plant 1 Observations", f"{len(p1_obs):,}")
        pk2.metric("Before / After Pairs", f"{paired_cnt:,}")
        pk3.metric("High Priority", f"{int((p1_obs['Priority_Level'] == 'High').sum()):,}")
        pk4.metric("Closure Rate", f"{p1_closed_pct:.1f}%")

        pf1, pf2, pf3 = st.columns([1, 1, 1])
        prio_choice = pf1.selectbox("Priority Level", ["All Priorities", "High", "Medium", "Low"], index=0)
        stat_choice = pf2.selectbox("Status", ["All Statuses", "Closed", "Open"], index=0)
        photo_choice = pf3.selectbox("Photo Filter", ["Paired Before and After Only", "All Observations"], index=0)

        p1_f = p1_obs.copy()
        if prio_choice != "All Priorities":
            p1_f = p1_f[p1_f["Priority_Level"] == prio_choice]
        if stat_choice != "All Statuses":
            p1_f = p1_f[p1_f["Status"] == stat_choice]
        if photo_choice == "Paired Before and After Only":
            p1_f = p1_f[(p1_f["Before_Path"] != "") & (p1_f["After_Path"] != "")]

        if not p1_f.empty:
            p1_f = p1_f.reset_index(drop=True)
            obs_choices = [
                f"Obs {r['Obs_No']} [{r['Priority_Level']} | {r['Status']}] - {str(r['Observation'])[:60]}"
                for _, r in p1_f.iterrows()
            ]
            chosen_obs_lbl = st.selectbox("Inspect Plant 1 Observation", obs_choices)
            obs_row = p1_f.iloc[obs_choices.index(chosen_obs_lbl)]

            def _show_sharp_photo(photo_path: str, empty_msg: str):
                if photo_path and Path(photo_path).exists():
                    with Image.open(photo_path) as im:
                        w, h = im.size
                    if w < 300:
                        st.image(photo_path, width=min(max(w * 2, 180), 260))
                        st.caption(f"Source Excel thumbnail resolution: {w} x {h} px (shown compact to prevent upscaling blur)")
                    else:
                        st.image(photo_path, width=440)
                        st.caption(f"Resolution: {w} x {h} px")
                else:
                    st.caption(empty_msg)

            img_col1, img_col2 = st.columns(2, gap="large")
            with img_col1:
                st.markdown("**Before: Unsafe Condition / Observation Photo**")
                _show_sharp_photo(obs_row["Before_Path"], "No before photo attached for this record.")
            with img_col2:
                st.markdown("**After: Corrective Action / Closing Photo**")
                _show_sharp_photo(obs_row["After_Path"], "No closing photo yet (action still open).")

            obs_pred = nlp_model.predict([str(obs_row["Observation"])])[0]
            obs_conf = float(np.max(nlp_model.predict_proba([str(obs_row["Observation"])])[0])) * 100.0
            st.markdown(
                f"**Area:** {obs_row['Area']} ({obs_row['Dept']}) | **Date:** {obs_row['Date']} | "
                f"**NLP Hazard Classification:** {obs_pred} ({obs_conf:.1f}% confidence)"
            )
            st.markdown(f"**Observation:** {obs_row['Observation']}")
            if obs_row["Action_Recommendation"]:
                st.markdown(
                    f'<div class="takeaway-bar"><strong>Action / Recommendation:</strong> {obs_row["Action_Recommendation"]}</div>',
                    unsafe_allow_html=True,
                )

            with st.expander("Plant 1 Observation Hazard Distribution", expanded=False):
                p1_hz = p1_obs.groupby(["Hazard_Type", "Priority_Level"]).size().reset_index(name="Count")
                fig_p1 = px.bar(
                    p1_hz, x="Hazard_Type", y="Count", color="Priority_Level",
                    color_discrete_map={"High": SUNSET, "Medium": OCEAN_SOFT, "Low": SEA_MIST},
                    title="Plant 1 Observations by Hazard Type and Priority",
                )
                style_plotly(fig_p1, height=330)
                st.plotly_chart(fig_p1, use_container_width=True)

        st.divider()

    if not stef_df.empty:
        st.markdown('<div class="region-label">Kaggle IHM Stefanini Industrial Safety Database (12 Plants, 3 Countries)</div>', unsafe_allow_html=True)
        sk1, sk2, sk3, sk4 = st.columns(4)
        high_pot = int(stef_df["Potential Accident Level"].isin(["IV", "V", "VI"]).sum())
        sk1.metric("Benchmark Accidents", f"{len(stef_df):,}")
        sk2.metric("Industrial Plants", f"{stef_df['Local'].nunique()}")
        sk3.metric("Industry Sectors", f"{stef_df['Industry Sector'].nunique()}")
        sk4.metric("High-Potential (IV-VI)", f"{100.0 * high_pot / len(stef_df):.1f}%")

        sc_l, sc_r = st.columns(2)
        with sc_l:
            lvl_order = ["I", "II", "III", "IV", "V", "VI"]
            gap_tbl = pd.crosstab(stef_df["Accident Level"], stef_df["Potential Accident Level"])
            gap_tbl = gap_tbl.reindex(index=[x for x in lvl_order if x in gap_tbl.index],
                                      columns=[x for x in lvl_order if x in gap_tbl.columns], fill_value=0)
            fig_gap = px.imshow(
                gap_tbl, text_auto=True,
                color_continuous_scale=[[0.0, FOAM_WHITE], [0.5, SEA_MIST], [0.85, SUNSET_LIGHT], [1.0, SUNSET]],
                title="Actual vs Potential Accident Level (Severity Escalation Gap)",
                labels=dict(x="Potential Level", y="Actual Level", color="Accidents"),
            )
            style_plotly(fig_gap, height=350)
            st.plotly_chart(fig_gap, use_container_width=True)

        with sc_r:
            sec_cnt = stef_df.groupby(["Countries", "Industry Sector"]).size().reset_index(name="Accidents")
            fig_sec = px.bar(
                sec_cnt, x="Countries", y="Accidents", color="Industry Sector", barmode="group",
                color_discrete_sequence=[DEEP_SEA, OCEAN_SOFT, SUNSET],
                title="Benchmark Accidents by Country and Industry Sector",
            )
            style_plotly(fig_sec, height=350)
            fig_sec.update_layout(legend_title="")
            st.plotly_chart(fig_sec, use_container_width=True)

        with st.expander("Test NLP Hazard Classifier on a Multi-Plant Benchmark Accident", expanded=False):
            rec_idx = st.slider("Select Benchmark Record Index", 0, len(stef_df) - 1, 0)
            rec_row = stef_df.iloc[rec_idx]
            st.markdown(f"**Plant:** {rec_row['Local']} ({rec_row['Countries']}, {rec_row['Industry Sector']}) | **Actual Level:** {rec_row['Accident Level']} | **Potential Level:** {rec_row['Potential Accident Level']} | **Critical Risk:** {rec_row['Critical Risk']}")
            st.write(rec_row["Description"])
            pred_h = nlp_model.predict([str(rec_row["Description"])])[0]
            pred_p = float(np.max(nlp_model.predict_proba([str(rec_row["Description"])])[0])) * 100.0
            st.markdown(f"**NLP Predicted Hazard:** {pred_h} ({pred_p:.1f}% confidence)")

    st.divider()

    if ehs_samples:
        st.markdown('<div class="region-label">Hugging Face Multimodal Workplace Samples (itssid/EHS_CUSTOM)</div>', unsafe_allow_html=True)
        sample_labels = [f"Sample {s['id']:02d}: {s['text'][:65]}" for s in ehs_samples]
        chosen_lbl = st.selectbox("Select Multimodal Site Photo", sample_labels)
        chosen = ehs_samples[sample_labels.index(chosen_lbl)]

        mm1, mm2 = st.columns([1.2, 1], gap="large")
        with mm1:
            st.image(chosen["image_path"], use_container_width=True)
        with mm2:
            st.markdown("**Site Caption**")
            st.write(chosen["text"])
            mm_pred = nlp_model.predict([chosen["text"]])[0]
            mm_conf = float(np.max(nlp_model.predict_proba([chosen["text"]])[0])) * 100.0
            st.metric("Inferred Hazard Domain", mm_pred, delta=f"{mm_conf:.1f}% confidence")
            vec_mm = capa_rec["vectorizer"].transform([chosen["text"]])
            _, idx_mm = capa_rec["nn"].kneighbors(vec_mm, n_neighbors=1)
            matched_capa = str(capa_rec["kb"].iloc[int(idx_mm[0][0])]["Corrective_Action"])
            st.markdown(
                f'<div class="takeaway-bar"><strong>Suggested Site Control:</strong> {matched_capa}</div>',
                unsafe_allow_html=True,
            )

    with st.expander("Connect Roboflow PPE Object Detection Dataset (wrk/ehs)", expanded=False):
        st.markdown(
            "Roboflow Universe hosts labeled PPE bounding-box samples (helmets, vests, workers, safety shoes). "
            "To enable live YOLO PPE detection, install `roboflow` and `ultralytics` and download with your free Roboflow API key:"
        )
        st.code(
            'pip install roboflow ultralytics\n'
            'python -c "from roboflow import Roboflow; rf = Roboflow(api_key=\'YOUR_KEY\'); '
            'rf.workspace(\'wrk\').project(\'ehs\').version(1).download(\'yolov8\')"',
            language="bash",
        )

# =============================================================================
# TAB 6: MODEL EVALUATION (OCCAM'S RAZOR + PROGRESSIVE DISCLOSURE)
# =============================================================================
with tab6:
    st.subheader("Holdout Model Evaluation and Feature Drivers")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hybrid NLP Corpus", f"{metrics.get('nlp_total_rows', metrics['training_rows']):,}")
    m2.metric("Severity Weighted F1", f"{metrics['severity_model']['weighted_f1']*100:.1f}%")
    m3.metric("CAPA Delay ROC-AUC", f"{metrics['closure_delay_model']['roc_auc']:.3f}")
    m4.metric("NLP Hazard Accuracy", f"{metrics['nlp_hazard_model']['accuracy']*100:.1f}%")
    st.caption(
        f"Last trained: {metrics['trained_at']} | Plant 1 rows: {len(inc_df):,} | "
        f"Kaggle Stefanini benchmark rows: {metrics.get('external_benchmark_rows', 0):,}"
    )

    mc1, mc2 = st.columns(2)
    with mc1:
        fi_sev = pd.DataFrame(metrics["severity_model"]["top_features"])
        fig_fi1 = go.Figure(go.Bar(
            x=fi_sev["importance"], y=fi_sev["feature"], orientation="h",
            marker_color=[SUNSET if i < 2 else OCEAN_MID for i in range(len(fi_sev))],
        ))
        style_plotly(fig_fi1, height=360)
        fig_fi1.update_layout(title="Top Severity Drivers", yaxis=dict(autorange="reversed"), xaxis_title="Importance")
        st.plotly_chart(fig_fi1, use_container_width=True)

    with mc2:
        fi_del = pd.DataFrame(metrics["closure_delay_model"]["top_features"])
        fig_fi2 = go.Figure(go.Bar(
            x=fi_del["importance"], y=fi_del["feature"], orientation="h",
            marker_color=[SUNSET if i < 2 else OCEAN_MID for i in range(len(fi_del))],
        ))
        style_plotly(fig_fi2, height=360)
        fig_fi2.update_layout(title="Top CAPA Delay Drivers", yaxis=dict(autorange="reversed"), xaxis_title="Importance")
        st.plotly_chart(fig_fi2, use_container_width=True)

    with st.expander("Inspect Severity Confusion Matrix (20% Holdout Test Set)", expanded=False):
        cm = np.array(metrics["severity_model"]["confusion_matrix"])
        labels = metrics["severity_model"]["labels"]
        fig_cm = px.imshow(
            cm, x=labels, y=labels, text_auto=True,
            color_continuous_scale=[[0.0, FOAM_WHITE], [0.5, SEA_MIST], [1.0, DEEP_SEA]],
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        style_plotly(fig_cm, height=360)
        st.plotly_chart(fig_cm, use_container_width=True)

if live_mode:
    time.sleep(stream_interval)
    st.rerun()
