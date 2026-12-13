"""DepositPulse AI — Trendy Streamlit UI for Bank Term Deposit Prediction."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model_utility as mu

# -----------------------------------------------------------------------------
# Page Config & Cached Data / Artifacts
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DepositPulse AI · Term Deposit Predictor",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

JOB_OPTIONS = [
    "management",
    "technician",
    "blue-collar",
    "admin.",
    "services",
    "retired",
    "self-employed",
    "entrepreneur",
    "unemployed",
    "housemaid",
    "student",
    "unknown",
]
MARITAL_OPTIONS = ["single", "married", "divorced"]
EDUCATION_OPTIONS = ["tertiary", "secondary", "primary", "unknown"]
BINARY_OPTIONS = ["no", "yes"]
CONTACT_OPTIONS = ["cellular", "telephone", "unknown"]
MONTH_OPTIONS = [
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
]
MONTH_LABELS = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "may": "May", "jun": "June", "jul": "July", "aug": "August",
    "sep": "September", "oct": "October", "nov": "November", "dec": "December",
}
POUTCOME_OPTIONS = ["unknown", "failure", "other", "success"]

PRESETS = {
    "✨ Likely Subscriber": {
        "job": "management",
        "marital": "single",
        "education": "tertiary",
        "balance": 2500,
        "default": "no",
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "month": "oct",
        "day": 15,
        "duration": 600,
        "campaign": 1,
        "poutcome": "unknown",
        "pdays": -1,
        "previous": 0,
    },
    "🎯 Repeat Champion": {
        "job": "retired",
        "marital": "married",
        "education": "secondary",
        "balance": 4800,
        "default": "no",
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "month": "mar",
        "day": 12,
        "duration": 420,
        "campaign": 1,
        "poutcome": "success",
        "pdays": 92,
        "previous": 2,
    },
    "⚖️ Borderline Call": {
        "job": "technician",
        "marital": "married",
        "education": "secondary",
        "balance": 1400,
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "apr",
        "day": 18,
        "duration": 480,
        "campaign": 1,
        "poutcome": "unknown",
        "pdays": -1,
        "previous": 0,
    },
    "❄️ Cold Lead": {
        "job": "blue-collar",
        "marital": "married",
        "education": "primary",
        "balance": 120,
        "default": "no",
        "housing": "yes",
        "loan": "yes",
        "contact": "unknown",
        "month": "may",
        "day": 28,
        "duration": 95,
        "campaign": 6,
        "poutcome": "unknown",
        "pdays": -1,
        "previous": 0,
    },
}


@st.cache_resource
def get_model_bundle():
    return mu.load_artifacts(BASE_DIR)


@st.cache_data
def get_dataset_summary():
    csv_path = BASE_DIR / "Bank Marketing Dataset.csv"
    df = pd.read_csv(csv_path)
    total_rows = len(df)
    yes_rate = float((df["y"] == "yes").mean())
    sample_df = df.sample(n=min(250, total_rows), random_state=42).reset_index(drop=True)
    return {
        "total_rows": total_rows,
        "yes_rate": yes_rate,
        "sample_df": sample_df,
    }


def init_client_state():
    defaults = PRESETS["✨ Likely Subscriber"]
    for key, val in defaults.items():
        if f"inp_{key}" not in st.session_state:
            st.session_state[f"inp_{key}"] = val
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None


def apply_preset(preset_name):
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["last_prediction"] = None


# -----------------------------------------------------------------------------
# Custom Trendy Glassmorphic Dark UI Styles
# -----------------------------------------------------------------------------
def inject_styles():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --bg-card: rgba(15, 23, 42, 0.72);
    --border-soft: rgba(148, 163, 184, 0.14);
    --text-muted: #94A3B8;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(80% 45% at 15% -5%, rgba(34, 211, 238, 0.11) 0%, rgba(34, 211, 238, 0) 65%),
        radial-gradient(65% 40% at 88% 0%, rgba(99, 102, 241, 0.12) 0%, rgba(99, 102, 241, 0) 60%),
        linear-gradient(180deg, #070B14 0%, #090F1E 100%);
}

[data-testid="stHeader"] {
    background: rgba(7, 11, 20, 0.55);
    backdrop-filter: blur(12px);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 15, 28, 0.96) 0%, rgba(13, 20, 38, 0.98) 100%);
    border-right: 1px solid var(--border-soft);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Bento Container Styling */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card);
    border: 1px solid var(--border-soft) !important;
    border-radius: 18px !important;
    padding: 0.4rem 0.65rem 0.7rem 0.65rem !important;
    box-shadow: 0 12px 32px -12px rgba(2, 6, 23, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(14px);
    transition: border-color 0.2s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(148, 163, 184, 0.26) !important;
}

/* Top Hero Banner */
.dp-hero {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(17, 24, 39, 0.72) 100%);
    border: 1px solid rgba(34, 211, 238, 0.2);
    box-shadow: 0 16px 40px -18px rgba(34, 211, 238, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

.dp-brand {
    display: flex;
    align-items: center;
    gap: 0.95rem;
}

.dp-logo {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.35rem;
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.22), rgba(99, 102, 241, 0.28));
    border: 1px solid rgba(34, 211, 238, 0.45);
    box-shadow: 0 0 24px rgba(34, 211, 238, 0.18);
}

.dp-title {
    margin: 0;
    font-size: 1.48rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(90deg, #F8FAFC 0%, #BAE6FD 55%, #A5B4FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.dp-subtitle {
    margin: 0.12rem 0 0 0;
    font-size: 0.86rem;
    color: var(--text-muted);
    font-weight: 500;
}

.dp-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.dp-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.38rem 0.72rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.2);
    color: #E2E8F0;
}

.dp-pill-cyan {
    border-color: rgba(34, 211, 238, 0.4);
    color: #67E8F9;
    background: rgba(34, 211, 238, 0.1);
}

/* Section Headers inside cards */
.dp-sec-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.dp-sec-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: -0.01em;
}

.dp-sec-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #67E8F9;
    background: rgba(34, 211, 238, 0.1);
    border: 1px solid rgba(34, 211, 238, 0.24);
    padding: 0.15rem 0.52rem;
    border-radius: 999px;
}

/* Prediction Gauge Card */
.dp-verdict-box {
    border-radius: 18px;
    padding: 1.25rem 1.2rem;
    border: 1px solid var(--border-soft);
    background: radial-gradient(circle at 50% 0%, rgba(34, 211, 238, 0.08), rgba(15, 23, 42, 0.85));
    text-align: center;
}

.dp-verdict-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.38rem 0.9rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}

.dp-badge-yes {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
}

.dp-badge-no {
    color: #FB7185;
    background: rgba(244, 63, 94, 0.13);
    border: 1px solid rgba(244, 63, 94, 0.42);
}

.dp-action-copy {
    margin: 0.75rem auto 0.2rem auto;
    font-size: 0.86rem;
    line-height: 1.45;
    color: #CBD5E1;
    max-width: 34ch;
}

/* KPI Mini Cards */
.dp-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1rem;
}

@media (max-width: 900px) {
    .dp-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.dp-kpi {
    padding: 0.95rem 1.05rem;
    border-radius: 16px;
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

.dp-kpi-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.dp-kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.28rem;
}

.dp-kpi-sub {
    font-size: 0.75rem;
    color: #67E8F9;
    margin-top: 0.18rem;
}

/* Ready Placeholder Card */
.dp-ready-box {
    border-radius: 18px;
    padding: 2.3rem 1.5rem;
    border: 1px dashed rgba(34, 211, 238, 0.32);
    background: radial-gradient(circle at 50% 0%, rgba(34, 211, 238, 0.08), rgba(15, 23, 42, 0.65));
    text-align: center;
}

.dp-ready-icon {
    width: 54px;
    height: 54px;
    margin: 0 auto 0.85rem auto;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.18), rgba(99, 102, 241, 0.22));
    border: 1px solid rgba(34, 211, 238, 0.35);
}

.dp-stale-pill {
    font-size: 0.78rem;
    color: #FBBF24;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.32);
    border-radius: 10px;
    padding: 0.45rem 0.75rem;
    margin-bottom: 0.65rem;
    text-align: center;
    font-weight: 600;
}

.dp-hint {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: -0.55rem;
    margin-bottom: 0.45rem;
    line-height: 1.3;
}

/* Polish Segmented Control & Buttons */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 11px !important;
    border-color: rgba(148, 163, 184, 0.2) !important;
}

.stButton > button {
    border-radius: 11px !important;
    font-weight: 600 !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    transition: all 0.18s ease !important;
}

.stButton > button:hover {
    border-color: rgba(34, 211, 238, 0.55) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #06B6D4 0%, #6366F1 100%) !important;
    border: 1px solid rgba(103, 232, 249, 0.45) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    padding: 0.65rem 1.2rem !important;
    box-shadow: 0 10px 26px -10px rgba(34, 211, 238, 0.55) !important;
}

.stButton > button[kind="primary"]:hover {
    box-shadow: 0 14px 30px -8px rgba(34, 211, 238, 0.75) !important;
    filter: brightness(1.06);
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_gauge_svg(prediction, prob):
    pct = max(0.0, min(100.0, prob * 100.0))
    radius = 64
    circumference = 2 * np.pi * radius
    offset = circumference * (1 - prob)

    if prediction == 1:
        stroke = "#10B981"
        glow = "rgba(16, 185, 129, 0.35)"
        badge_cls = "dp-badge-yes"
        badge_txt = "● Contact Client · Likely to Subscribe"
        tier_txt = "Model predicts the client is likely to subscribe to a term deposit."
        verdict_sub = "LIKELY YES"
    else:
        stroke = "#F43F5E"
        glow = "rgba(244, 63, 94, 0.3)"
        badge_cls = "dp-badge-no"
        badge_txt = "○ Do Not Focus · Unlikely to Subscribe"
        tier_txt = "Model predicts the client is unlikely to subscribe right now."
        verdict_sub = "LIKELY NO"

    return f"""
<div class="dp-verdict-box">
  <div style="font-size:0.74rem;letter-spacing:0.08em;text-transform:uppercase;color:#94A3B8;font-weight:700;">
    Subscription Propensity
  </div>
  <div style="margin:0.65rem auto 0.2rem auto;width:164px;height:164px;position:relative;">
    <svg width="164" height="164" viewBox="0 0 164 164">
      <circle cx="82" cy="82" r="{radius}" fill="none" stroke="rgba(148,163,184,0.14)" stroke-width="12" />
      <circle cx="82" cy="82" r="{radius}" fill="none" stroke="{stroke}" stroke-width="12"
              stroke-linecap="round"
              stroke-dasharray="{circumference:.2f}"
              stroke-dashoffset="{offset:.2f}"
              transform="rotate(-90 82 82)"
              style="filter: drop-shadow(0 0 8px {glow});" />
    </svg>
    <div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:1.95rem;font-weight:800;color:#F8FAFC;line-height:1;">
        {pct:.1f}%
      </div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#94A3B8;margin-top:0.25rem;">
        {verdict_sub}
      </div>
    </div>
  </div>
  <div class="dp-verdict-badge {badge_cls}">{badge_txt}</div>
  <p class="dp-action-copy">{tier_txt}</p>
</div>
"""


def input_hint(text):
    st.markdown(f'<div class="dp-hint">{text}</div>', unsafe_allow_html=True)


def render_ready_box():
    return """
<div class="dp-ready-box">
  <div class="dp-ready-icon">🔮</div>
  <div style="font-size:1.02rem;font-weight:700;color:#F8FAFC;letter-spacing:-0.01em;">
    Ready for Prediction
  </div>
  <p style="margin:0.45rem auto 0 auto;font-size:0.85rem;color:#94A3B8;line-height:1.5;max-width:34ch;">
    Configure the client details on the left (or pick a sidebar preset) and click
    <strong style="color:#67E8F9;">Predict Subscription</strong> to view the propensity score.
  </p>
</div>
"""


def sanitize_csv_for_export(df):
    """Neutralize spreadsheet formula prefixes in text columns before CSV download."""
    safe_df = df.copy()
    danger_prefixes = ("=", "+", "-", "@", "\t", "\r")
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].map(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(danger_prefixes) else v
        )
    return safe_df


def style_altair(chart):
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(148,163,184,0.10)",
            domainColor="rgba(148,163,184,0.22)",
            labelColor="#94A3B8",
            titleColor="#CBD5E1",
            labelFont="Plus Jakarta Sans",
            titleFont="Plus Jakarta Sans",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(labelColor="#CBD5E1", titleColor="#F1F5F9")
    )


# -----------------------------------------------------------------------------
# Main App
# -----------------------------------------------------------------------------
def main():
    inject_styles()
    init_client_state()

    model, encoder, scaler = get_model_bundle()
    ds_summary = get_dataset_summary()

    # Sidebar Controls
    with st.sidebar:
        st.markdown(
            """
<div style="padding:0.4rem 0 0.8rem 0;">
  <div style="font-size:1.05rem;font-weight:800;color:#F8FAFC;letter-spacing:-0.02em;">
    ⚡ Quick Controls
  </div>
  <div style="font-size:0.78rem;color:#94A3B8;margin-top:0.15rem;">
    Load sample client profiles
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.caption("LOAD SAMPLE CLIENT PROFILE")
        for preset_label in PRESETS:
            if st.button(preset_label, width="stretch", key=f"btn_{preset_label}"):
                apply_preset(preset_label)
                st.rerun()

        st.markdown("---")
        st.caption("Note: `age` was excluded during feature selection (p = 0.952).")

    # Top Hero Header
    st.markdown(
        f"""
<div class="dp-hero">
  <div class="dp-brand">
    <div class="dp-logo">💎</div>
    <div>
      <h1 class="dp-title">DepositPulse AI</h1>
      <p class="dp-subtitle">Bank Term Deposit Propensity Intelligence · XGBoost Classifier</p>
    </div>
  </div>
  <div class="dp-badges">
    <span class="dp-pill dp-pill-cyan">ROC-AUC 0.845</span>
    <span class="dp-pill">Recall 75%</span>
    <span class="dp-pill">{ds_summary['total_rows']:,} Training Records</span>
    <span class="dp-pill">{len(encoder['training_columns'])} Features</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Top Segmented Navigation
    active_view = st.segmented_control(
        "Workspace View",
        options=["🎯 Live Predictor", "📂 Batch Scoring"],
        default="🎯 Live Predictor",
        label_visibility="collapsed",
        width="stretch",
    )
    if active_view is None:
        active_view = "🎯 Live Predictor"

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # VIEW 1: LIVE PREDICTOR
    # =========================================================================
    if active_view == "🎯 Live Predictor":
        col_form, col_result = st.columns([1.32, 1.0], gap="large")

        with col_form:
            # Card 1: Client Demographics & Financials
            with st.container(border=True):
                st.markdown(
                    '<div class="dp-sec-head"><span class="dp-sec-title">👤 Client Profile & Banking</span>'
                    '<span class="dp-sec-tag">Demographics · Credit</span></div>',
                    unsafe_allow_html=True,
                )
                r1c1, r1c2, r1c3 = st.columns(3)
                with r1c1:
                    job = st.selectbox(
                        "Occupation",
                        options=JOB_OPTIONS,
                        format_func=lambda x: x.replace(".", "").title(),
                        key="inp_job",
                    )
                    input_hint("Client's current job or profession")
                with r1c2:
                    marital = st.selectbox(
                        "Marital Status",
                        options=MARITAL_OPTIONS,
                        format_func=str.title,
                        key="inp_marital",
                    )
                    input_hint("Single, married, or divorced")
                with r1c3:
                    education = st.selectbox(
                        "Education Level",
                        options=EDUCATION_OPTIONS,
                        format_func=str.title,
                        key="inp_education",
                    )
                    input_hint("Highest education completed")

                r2c1, r2c2, r2c3, r2c4 = st.columns([1.3, 1.0, 1.0, 1.0])
                with r2c1:
                    balance = st.number_input(
                        "Avg. Yearly Balance (€)",
                        min_value=-10000,
                        max_value=150000,
                        step=100,
                        key="inp_balance",
                    )
                    input_hint("Average yearly bank balance")
                with r2c2:
                    housing = st.segmented_control(
                        "Housing Loan",
                        options=BINARY_OPTIONS,
                        format_func=str.title,
                        key="inp_housing",
                        width="stretch",
                    ) or "no"
                    input_hint("Has a home mortgage?")
                with r2c3:
                    loan = st.segmented_control(
                        "Personal Loan",
                        options=BINARY_OPTIONS,
                        format_func=str.title,
                        key="inp_loan",
                        width="stretch",
                    ) or "no"
                    input_hint("Has a personal loan?")
                with r2c4:
                    default = st.segmented_control(
                        "Credit Default",
                        options=BINARY_OPTIONS,
                        format_func=str.title,
                        key="inp_default",
                        width="stretch",
                    ) or "no"
                    input_hint("Has unpaid overdue credit?")

            # Card 2: Current Campaign Touchpoint
            with st.container(border=True):
                st.markdown(
                    '<div class="dp-sec-head"><span class="dp-sec-title">📞 Current Campaign Call</span>'
                    '<span class="dp-sec-tag">Channel · Timing · Duration</span></div>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
                with c1:
                    contact = st.segmented_control(
                        "Contact Channel",
                        options=CONTACT_OPTIONS,
                        format_func=str.title,
                        key="inp_contact",
                        width="stretch",
                    ) or "cellular"
                    input_hint("Phone type used to call")
                with c2:
                    month = st.selectbox(
                        "Contact Month",
                        options=MONTH_OPTIONS,
                        format_func=lambda m: MONTH_LABELS.get(m, m.title()),
                        key="inp_month",
                    )
                    input_hint("Month of the last call")
                with c3:
                    day = st.slider("Day of Month", min_value=1, max_value=31, key="inp_day")
                    input_hint("Day of month contacted")

                c4, c5 = st.columns([1.6, 1.0])
                with c4:
                    duration = st.slider(
                        "Call Duration (seconds)",
                        min_value=0,
                        max_value=2600,
                        step=5,
                        key="inp_duration",
                    )
                    mins, secs = divmod(int(duration), 60)
                    input_hint(f"Length of last phone call ({mins}m {secs:02d}s)")
                with c5:
                    campaign = st.number_input(
                        "Campaign Contacts",
                        min_value=1,
                        max_value=50,
                        step=1,
                        key="inp_campaign",
                    )
                    input_hint("Calls made in this campaign")

            # Card 3: Previous Campaign History
            with st.container(border=True):
                st.markdown(
                    '<div class="dp-sec-head"><span class="dp-sec-title">🕰️ Previous Campaign History</span>'
                    '<span class="dp-sec-tag">Historical Response</span></div>',
                    unsafe_allow_html=True,
                )
                h1, h2, h3 = st.columns([1.5, 1.0, 1.0])
                with h1:
                    poutcome = st.segmented_control(
                        "Previous Outcome",
                        options=POUTCOME_OPTIONS,
                        format_func=str.title,
                        key="inp_poutcome",
                        width="stretch",
                    ) or "unknown"
                    input_hint("Result from earlier campaign")
                with h2:
                    pdays = st.number_input(
                        "Days Since Prior Contact",
                        min_value=-1,
                        max_value=999,
                        step=1,
                        key="inp_pdays",
                    )
                    input_hint("Days since last contact (-1 = never)")
                with h3:
                    previous = st.number_input(
                        "Prior Contacts Count",
                        min_value=0,
                        max_value=50,
                        step=1,
                        key="inp_previous",
                    )
                    input_hint("Calls before this campaign")

            predict_clicked = st.button(
                "🔮 Predict Subscription",
                type="primary",
                width="stretch",
            )

        client_payload = {
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": int(balance),
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": int(day),
            "month": month,
            "duration": int(duration),
            "campaign": int(campaign),
            "pdays": int(pdays),
            "previous": int(previous),
            "poutcome": poutcome,
        }

        if predict_clicked:
            prediction, probability = mu.predict_client(
                client_payload, model, encoder, scaler
            )
            st.session_state["last_prediction"] = {
                "inputs": client_payload,
                "prediction": prediction,
                "probability": probability,
            }

        with col_result:
            saved = st.session_state.get("last_prediction")
            if saved is None:
                st.markdown(render_ready_box(), unsafe_allow_html=True)
            else:
                if saved["inputs"] != client_payload:
                    st.markdown(
                        '<div class="dp-stale-pill">Inputs changed — click Predict Subscription to refresh</div>',
                        unsafe_allow_html=True,
                    )

                scored_inputs = saved["inputs"]
                prediction = saved["prediction"]
                probability = saved["probability"]
                scored_duration = scored_inputs["duration"]

                # Radial SVG Gauge & Verdict
                st.markdown(render_gauge_svg(prediction, probability), unsafe_allow_html=True)

                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

                # What-If Call Duration Curve
                with st.container(border=True):
                    st.markdown(
                        '<div class="dp-sec-head"><span class="dp-sec-title">📈 Call Duration What-If Curve</span>'
                        '<span class="dp-sec-tag">Sensitivity</span></div>',
                        unsafe_allow_html=True,
                    )
                    dur_grid = np.linspace(0, 1200, 25, dtype=int)
                    if scored_duration not in dur_grid and scored_duration <= 1200:
                        dur_grid = np.sort(np.append(dur_grid, scored_duration))
                    sim_rows = [{**scored_inputs, "duration": int(d)} for d in dur_grid]
                    sim_df = pd.DataFrame(sim_rows)
                    sim_scored = mu.predict_batch(sim_df, model, encoder, scaler)
                    curve_df = pd.DataFrame(
                        {
                            "Duration (s)": sim_scored["duration"],
                            "Probability": sim_scored["subscription_probability"],
                        }
                    )

                    area = (
                        alt.Chart(curve_df)
                        .mark_area(
                            line={"color": "#22D3EE", "width": 2.5},
                            color=alt.Gradient(
                                gradient="linear",
                                stops=[
                                    alt.GradientStop(color="rgba(34,211,238,0.35)", offset=1),
                                    alt.GradientStop(color="rgba(34,211,238,0.02)", offset=0),
                                ],
                                x1=1, x2=1, y1=1, y2=0,
                            ),
                        )
                        .encode(
                            x=alt.X("Duration (s):Q", title="Call Duration (sec)"),
                            y=alt.Y(
                                "Probability:Q",
                                scale=alt.Scale(domain=[0, 1]),
                                axis=alt.Axis(format="%", title="Subscription Prob."),
                            ),
                            tooltip=[
                                alt.Tooltip("Duration (s):Q"),
                                alt.Tooltip("Probability:Q", format=".1%"),
                            ],
                        )
                    )
                    current_pt = (
                        alt.Chart(
                            pd.DataFrame(
                                {"Duration (s)": [min(int(scored_duration), 1200)], "Probability": [probability]}
                            )
                        )
                        .mark_point(size=110, filled=True, color="#F8FAFC", stroke="#22D3EE", strokeWidth=2.5)
                        .encode(x="Duration (s):Q", y="Probability:Q")
                    )
                    st.altair_chart(
                        style_altair((area + current_pt).properties(height=210)),
                        width="stretch",
                    )

    # =========================================================================
    # VIEW 2: BATCH SCORING
    # =========================================================================
    else:
        with st.container(border=True):
            st.markdown(
                '<div class="dp-sec-head"><span class="dp-sec-title">📂 Bulk Lead Scoring Engine</span>'
                '<span class="dp-sec-tag">CSV Pipeline</span></div>',
                unsafe_allow_html=True,
            )
            up_col1, up_col2 = st.columns([2.2, 1.0], vertical_alignment="center")
            with up_col1:
                uploaded = st.file_uploader(
                    "Upload a client CSV matching Bank Marketing columns",
                    type=["csv"],
                    help="Required features: job, marital, education, default, balance, housing, loan, contact, day, month, duration, campaign, pdays, previous, poutcome.",
                )
            with up_col2:
                use_sample = st.toggle(
                    "Use 250 Sample Dataset Rows",
                    value=uploaded is None,
                    help="Score a 250-row sample from Bank Marketing Dataset.csv right away.",
                )

        batch_df = None
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                st.error(f"Could not read CSV file: {exc}")
                batch_df = None
            else:
                expected_raw = set(
                    encoder["binary_cols"]
                    + encoder["multi_class_cols"]
                    + ["balance", "day", "duration", "campaign", "pdays", "previous"]
                )
                if not expected_raw.intersection(batch_df.columns):
                    st.error("Uploaded CSV does not match the Bank Marketing input columns.")
                    batch_df = None
        elif use_sample:
            batch_df = ds_summary["sample_df"].copy()

        if batch_df is not None and not batch_df.empty:
            scored_df = mu.predict_batch(batch_df, model, encoder, scaler)
            scored_df = scored_df.sort_values("subscription_probability", ascending=False).reset_index(drop=True)

            total_leads = len(scored_df)
            rec_count = int((scored_df["predicted_subscription"] == "yes").sum())
            no_count = total_leads - rec_count
            avg_prob = float(scored_df["subscription_probability"].mean())

            st.markdown(
                f"""
<div class="dp-kpi-grid">
  <div class="dp-kpi">
    <div class="dp-kpi-label">Leads Scored</div>
    <div class="dp-kpi-val">{total_leads:,}</div>
    <div class="dp-kpi-sub">Processed via XGBoost</div>
  </div>
  <div class="dp-kpi">
    <div class="dp-kpi-label">Likely to Subscribe</div>
    <div class="dp-kpi-val" style="color:#34D399;">{rec_count:,}</div>
    <div class="dp-kpi-sub">{rec_count / total_leads * 100:.1f}% predicted yes</div>
  </div>
  <div class="dp-kpi">
    <div class="dp-kpi-label">Not Likely</div>
    <div class="dp-kpi-val" style="color:#94A3B8;">{no_count:,}</div>
    <div class="dp-kpi-sub">{no_count / total_leads * 100:.1f}% predicted no</div>
  </div>
  <div class="dp-kpi">
    <div class="dp-kpi-label">Mean Propensity</div>
    <div class="dp-kpi-val" style="color:#22D3EE;">{avg_prob * 100:.1f}%</div>
    <div class="dp-kpi-sub">Dataset baseline: {ds_summary['yes_rate']*100:.1f}%</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            ch1, ch2 = st.columns(2, gap="medium")
            with ch1:
                with st.container(border=True):
                    st.markdown(
                        '<div class="dp-sec-head"><span class="dp-sec-title">Probability Distribution</span>'
                        '<span class="dp-sec-tag">Batch Histogram</span></div>',
                        unsafe_allow_html=True,
                    )
                    hist_df = scored_df[["subscription_probability", "predicted_subscription"]].copy()
                    hist = (
                        alt.Chart(hist_df)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X(
                                "subscription_probability:Q",
                                bin=alt.Bin(maxbins=20, extent=[0, 1]),
                                axis=alt.Axis(format="%", title="Predicted Probability"),
                            ),
                            y=alt.Y("count()", title="Clients"),
                            color=alt.Color(
                                "predicted_subscription:N",
                                scale=alt.Scale(domain=["yes", "no"], range=["#10B981", "#475569"]),
                                legend=alt.Legend(title="Decision", orient="top"),
                            ),
                            tooltip=["count()", alt.Tooltip("predicted_subscription:N", title="Predicted")],
                        )
                        .properties(height=230)
                    )
                    st.altair_chart(style_altair(hist), width="stretch")

            with ch2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="dp-sec-head"><span class="dp-sec-title">Top Predicted Segments by Job</span>'
                        '<span class="dp-sec-tag">Batch Mix</span></div>',
                        unsafe_allow_html=True,
                    )
                    if "job" in scored_df.columns:
                        seg = (
                            scored_df.groupby("job", as_index=False)
                            .agg(mean_prob=("subscription_probability", "mean"), leads=("job", "count"))
                            .sort_values("mean_prob", ascending=False)
                            .head(8)
                        )
                        bar = (
                            alt.Chart(seg)
                            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#22D3EE")
                            .encode(
                                x=alt.X("mean_prob:Q", axis=alt.Axis(format="%", title="Mean Probability")),
                                y=alt.Y("job:N", sort="-x", title=None),
                                tooltip=["job:N", "leads:Q", alt.Tooltip("mean_prob:Q", format=".1%")],
                            )
                            .properties(height=230)
                        )
                        st.altair_chart(style_altair(bar), width="stretch")

            with st.container(border=True):
                st.markdown(
                    '<div class="dp-sec-head"><span class="dp-sec-title">🎯 Prioritized Outreach Queue</span>'
                    '<span class="dp-sec-tag">Sorted Highest First</span></div>',
                    unsafe_allow_html=True,
                )
                f1, f2 = st.columns([2.0, 1.0], vertical_alignment="center")
                with f1:
                    tier_filter = st.segmented_control(
                        "Filter Leads",
                        options=["All Leads", "Likely Yes", "Likely No"],
                        default="All Leads",
                        label_visibility="collapsed",
                    ) or "All Leads"
                with f2:
                    st.download_button(
                        "⬇️ Download Scored CSV",
                        data=sanitize_csv_for_export(scored_df).to_csv(index=False).encode("utf-8"),
                        file_name="scored_bank_leads.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                view_df = scored_df.copy()
                if tier_filter == "Likely Yes":
                    view_df = view_df[view_df["predicted_subscription"] == "yes"]
                elif tier_filter == "Likely No":
                    view_df = view_df[view_df["predicted_subscription"] == "no"]

                preferred_cols = [
                    "predicted_subscription",
                    "subscription_probability",
                    "job",
                    "balance",
                    "housing",
                    "contact",
                    "month",
                    "duration",
                    "poutcome",
                ]
                if "y" in view_df.columns:
                    preferred_cols.append("y")
                display_cols = [c for c in preferred_cols if c in view_df.columns]

                st.dataframe(
                    view_df[display_cols],
                    width="stretch",
                    hide_index=True,
                    height=340,
                    column_config={
                        "predicted_subscription": st.column_config.TextColumn("Call Decision"),
                        "subscription_probability": st.column_config.ProgressColumn(
                            "Propensity",
                            min_value=0.0,
                            max_value=1.0,
                            format="percent",
                        ),
                        "balance": st.column_config.NumberColumn("Balance (€)", format="€%d"),
                        "duration": st.column_config.NumberColumn("Duration (s)", format="%d s"),
                        "y": st.column_config.TextColumn("Actual y"),
                    },
                )
        else:
            st.info("Upload a CSV file or enable the 250-row sample toggle above to generate batch predictions.")


if __name__ == "__main__":
    main()
