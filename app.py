"""Streamlit web application for Student Marks Prediction.

Loads the pre-trained Linear Regression model from
models/linear_regression_model.joblib and evaluation outputs from
results/predictions.csv without retraining or modifying source artifacts.
"""

import base64
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"
MODEL_PATH = PROJECT_ROOT / "models" / "linear_regression_model.joblib"
PREDICTIONS_PATH = PROJECT_ROOT / "results" / "predictions.csv"
EVAL_CHART_PATH = PROJECT_ROOT / "results" / "charts" / "actual_vs_predicted.png"

FEATURE_ORDER = [
    "study_hours",
    "attendance",
    "previous_marks",
    "sleep_hours",
    "assignments_completed",
]

FEATURE_LABELS = {
    "study_hours": "Study Hours per Day",
    "attendance": "Attendance Percentage",
    "previous_marks": "Previous Marks",
    "sleep_hours": "Sleep Hours per Day",
    "assignments_completed": "Assignments Completed",
}

PROJECT_METADATA = {
    "Algorithm": "Linear Regression",
    "Training samples": "240",
    "Testing samples": "60",
    "Test R² Score": "0.8341",
    "Test MAE": "3.1511",
}


def inject_botanical_styles() -> None:
    """Apply the Botanical Academic - Warm Parchment & Forest Green theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Inter:wght@400;500;600&display=swap');

        :root {
            color-scheme: light;
            --bg-primary: #F5F4EF;
            --bg-card: #FAF9F5;
            --border-card: #DCDAD0;
            --border-subtle: #E6E4DC;
            --text-primary: #1E2621;
            --text-secondary: #5C6860;
            --text-muted: #8A948D;
            --accent-primary: #2D6A4F;
            --accent-hover: #24553F;
            --chart-fill: #3A6B54;
            --chart-band: #D8E8DF;
            --benchmark: #C86D51;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background-color: var(--bg-primary) !important;
            color: var(--text-primary) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }

        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stHeader"] {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }

        [data-testid="stHeaderActionElements"],
        a[aria-label="Link to heading"],
        h1 a,
        h2 a,
        h3 a,
        .page-title a {
            display: none !important;
            visibility: hidden !important;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.25rem !important;
            padding-bottom: 3rem;
        }

        /* Ensure default markdown text never inherits dark-mode pale colors */
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: var(--text-primary);
            opacity: 1;
        }

        .eyebrow {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #4A554D !important;
            opacity: 1 !important;
            margin-bottom: 0.35rem;
        }

        .page-title {
            font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
            font-size: 2.4rem;
            font-weight: 600;
            line-height: 1.15;
            color: #1E2621 !important;
            opacity: 1 !important;
            margin: 0 0 0.5rem 0;
        }

        .banner-frame {
            width: 100%;
            margin: 0 0 0.65rem 0;
            overflow: hidden;
            border-radius: 10px;
        }

        .banner-logo {
            width: 100%;
            height: auto;
            display: block;
            margin-top: -17%;
            margin-bottom: -20%;
        }

        .page-subtitle {
            font-size: 0.98rem;
            line-height: 1.6;
            color: var(--text-secondary) !important;
            max-width: 820px;
            margin-bottom: 1.25rem;
        }

        .header-rule {
            border: 0;
            border-top: 1px solid var(--border-card);
            margin: 0 0 1.6rem 0;
        }

        .academic-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: 10px;
            padding: 1.45rem 1.55rem;
            margin-bottom: 1.15rem;
        }

        .prediction-card {
            border-top: 3px solid var(--accent-primary);
            padding: 1.55rem 1.6rem;
        }

        .card-title {
            font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
            font-size: 1.32rem;
            font-weight: 600;
            color: var(--text-primary) !important;
            margin: 0 0 0.3rem 0;
            line-height: 1.25;
        }

        .card-caption {
            font-size: 0.86rem;
            line-height: 1.5;
            color: var(--text-secondary) !important;
            margin-bottom: 1.1rem;
        }

        .score-panel {
            background-color: var(--bg-primary);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.4rem 0 0.85rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }

        .score-display {
            font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
            font-size: 3.25rem;
            font-weight: 600;
            line-height: 1;
            color: var(--text-primary) !important;
            margin: 0;
        }

        .score-unit {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            font-size: 1rem;
            font-weight: 500;
            color: var(--text-secondary);
            margin-left: 0.3rem;
        }

        .status-badge {
            display: inline-block;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        .badge-ontrack {
            background-color: #E2ECE6;
            color: #2D6A4F;
            border: 1px solid #C8DDD1;
        }

        .badge-moderate {
            background-color: #F5EEDB;
            color: #9C6B21;
            border: 1px solid #E8D9B5;
        }

        .badge-attention {
            background-color: #F6E4DF;
            color: #A84A32;
            border: 1px solid #E9C7BE;
        }

        .bounds-notice {
            background-color: #F5EEDB;
            border: 1px solid var(--border-card);
            border-left: 3px solid #9C6B21;
            border-radius: 6px;
            padding: 0.7rem 0.9rem;
            font-size: 0.86rem;
            line-height: 1.5;
            color: var(--text-primary);
            margin: 0.65rem 0 0.85rem 0;
        }

        .explanation-box {
            background-color: #FAF9F5;
            color: #1E2621;
            border: 1px solid #DCDAD0;
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            margin-top: 0.75rem;
            font-size: 0.92rem;
            line-height: 1.62;
        }

        .explanation-box strong {
            color: var(--text-primary);
        }

        .meta-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.58rem 0;
            border-bottom: 1px solid var(--border-subtle);
            font-size: 0.9rem;
        }

        .meta-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        .meta-label {
            color: var(--text-secondary);
            font-weight: 500;
        }

        .meta-value {
            color: var(--text-primary);
            font-weight: 600;
        }

        .notes-list {
            margin: 0.35rem 0 0 0;
            padding-left: 1.2rem;
            color: var(--text-secondary) !important;
            font-size: 0.9rem;
            line-height: 1.7;
        }

        .notes-list li {
            margin-bottom: 0.75rem;
            color: var(--text-secondary) !important;
        }

        .notes-list li:last-child {
            margin-bottom: 0;
        }

        .notes-list strong {
            color: var(--text-primary) !important;
            font-weight: 600;
        }

        /* Slider & widget labels: target <label data-testid="stWidgetLabel"> directly */
        label[data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] span,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"] [data-testid="stMarkdownContainer"] p {
            color: #1E2621 !important;
            opacity: 1 !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            line-height: 1.4 !important;
        }

        [data-testid="stWidgetLabel"] {
            margin-bottom: 0.75rem !important;
        }

        /* Slider layout spacing */
        [data-testid="stSlider"] {
            padding-bottom: 0.55rem !important;
            margin-bottom: 0.45rem !important;
            border-bottom: 1px solid var(--border-subtle);
        }

        /* Active & inactive slider track: shift Streamlit primary red to #2D6A4F while preserving neutral gray */
        [data-testid="stSlider"] > div > div > div:first-child:not(:has([role="slider"])):not([data-testid="stSliderTickBar"]) {
            filter: hue-rotate(150deg) saturate(0.4) brightness(0.8);
            height: 5px !important;
            border-radius: 999px !important;
        }

        /* Slider thumb (outer wrapper div around input[type="range"] holds Streamlit's primary red fill) */
        [data-testid="stSlider"] div:has(> input[type="range"]),
        [data-testid="stSlider"] [role="slider"] {
            background-color: #2D6A4F !important;
            border: 2px solid #FAF9F5 !important;
            box-shadow: 0 0 0 1.5px #2D6A4F !important;
            width: 16px !important;
            height: 16px !important;
        }

        [data-testid="stSlider"] div:has(> input[type="range"]):focus-within,
        [data-testid="stSlider"] [role="slider"]:focus-visible {
            box-shadow: 0 0 0 4px #D8E8DF !important;
        }

        /* Slider current value indicator */
        [data-testid="stSliderThumbValue"],
        [data-testid="stSliderThumbValue"] * {
            color: #2D6A4F !important;
            opacity: 1 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }

        /* Slider min/max tick bar labels */
        [data-testid="stSliderTickBar"],
        [data-testid="stSliderTickBar"] * {
            color: #5C6860 !important;
            opacity: 1 !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }

        /* Primary Predict button */
        div.stButton {
            margin-top: 0.75rem !important;
        }

        div.stButton > button[kind="primary"],
        div.stButton > button,
        div.stButton > button p,
        div.stButton > button span,
        div.stButton > button [data-testid="stMarkdownContainer"],
        div.stButton > button [data-testid="stMarkdownContainer"] p {
            background-color: #2D6A4F !important;
            color: #FAF9F5 !important;
        }

        div.stButton > button[kind="primary"],
        div.stButton > button {
            border: 1px solid #2D6A4F !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            padding: 0.68rem 1.2rem !important;
            box-shadow: none !important;
        }

        div.stButton > button:hover,
        div.stButton > button:hover p,
        div.stButton > button:hover span,
        div.stButton > button:hover [data-testid="stMarkdownContainer"] p {
            background-color: #24553F !important;
            border-color: #24553F !important;
            color: #FAF9F5 !important;
        }

        div.stButton > button:focus {
            outline: 2px solid #D8E8DF !important;
        }

        /* Align bordered Streamlit containers cleanly with .academic-card */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-card) !important;
            border-radius: 10px !important;
            padding: 1.45rem 1.55rem !important;
            margin-bottom: 1.15rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_trained_model(model_path: Path):
    """Load the pre-trained joblib model once and cache it."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}")
    return joblib.load(model_path)


@st.cache_data
def load_evaluation_predictions(predictions_path: Path) -> pd.DataFrame | None:
    """Load existing held-out test predictions from Phase 5 if available."""
    if not predictions_path.exists():
        return None
    df = pd.read_csv(predictions_path)
    required = {"actual_final_marks", "predicted_final_marks"}
    if not required.issubset(df.columns):
        return None
    return df


def classify_status(score: float) -> tuple[str, str]:
    """Map a bounded 0-100 mark prediction to an academic status badge."""
    if score >= 75.0:
        return "On Track", "badge-ontrack"
    if score >= 50.0:
        return "Moderate", "badge-moderate"
    return "Attention Needed", "badge-attention"


def build_prediction_explanation(
    model,
    inputs: dict[str, float],
    bounded_score: float,
) -> str:
    """Create a plain-language explanation using the model's actual coefficients."""
    baseline_means = {
        "study_hours": 4.91,
        "attendance": 72.10,
        "previous_marks": 65.83,
        "sleep_hours": 6.91,
        "assignments_completed": 74.53,
    }
    deltas = {}
    for idx, feat in enumerate(FEATURE_ORDER):
        coef = float(model.coef_[idx])
        deltas[feat] = coef * (inputs[feat] - baseline_means[feat])

    sorted_drivers = sorted(deltas.items(), key=lambda item: abs(item[1]), reverse=True)
    top_feat, top_delta = sorted_drivers[0]
    second_feat, second_delta = sorted_drivers[1]

    def describe_effect(feat_name: str, delta: float) -> str:
        direction = "above" if delta >= 0 else "below"
        sign = "+" if delta >= 0 else ""
        return f"{FEATURE_LABELS[feat_name]} ({sign}{delta:.2f} marks {direction} dataset average)"

    status_label, _ = classify_status(bounded_score)
    return (
        f"This forecast places the student in the <strong>{status_label}</strong> band. "
        f"Relative to the cohort average, the strongest drivers for this prediction are "
        f"{describe_effect(top_feat, top_delta)} and {describe_effect(second_feat, second_delta)}."
    )


def render_evaluation_chart(predictions_df: pd.DataFrame) -> plt.Figure:
    """Render actual vs. predicted marks using the Botanical Academic palette."""
    actual = predictions_df["actual_final_marks"]
    predicted = predictions_df["predicted_final_marks"]

    min_val = min(float(actual.min()), float(predicted.min()))
    max_val = max(float(actual.max()), float(predicted.max()))
    pad = (max_val - min_val) * 0.06
    bounds = np.array([min_val - pad, max_val + pad])
    mae_band = float(PROJECT_METADATA["Test MAE"])

    fig, ax = plt.subplots(figsize=(6.6, 4.4), facecolor="#FAF9F5")
    ax.set_facecolor("#FAF9F5")

    ax.fill_between(
        bounds,
        bounds - mae_band,
        bounds + mae_band,
        color="#D8E8DF",
        alpha=0.8,
        label=f"± Test MAE Band (±{mae_band:.2f})",
    )
    ax.plot(
        bounds,
        bounds,
        color="#C86D51",
        linestyle="--",
        linewidth=1.9,
        label="Perfect Prediction (y = x)",
    )
    ax.scatter(
        actual,
        predicted,
        color="#3A6B54",
        edgecolors="#2D6A4F",
        linewidth=0.75,
        alpha=0.9,
        s=46,
        label="Held-Out Test Samples (n = 60)",
        zorder=3,
    )

    ax.set_xlim(bounds)
    ax.set_ylim(bounds)
    ax.set_xlabel("Actual Final Marks", fontsize=10, color="#1E2621", labelpad=8)
    ax.set_ylabel("Predicted Final Marks", fontsize=10, color="#1E2621", labelpad=8)
    ax.tick_params(colors="#5C6860", labelsize=9)
    ax.grid(True, color="#E6E4DC", linestyle="-", linewidth=0.85)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#DCDAD0")

    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FAF9F5",
        edgecolor="#DCDAD0",
        fontsize=8.5,
        labelcolor="#1E2621",
    )
    fig.tight_layout()
    return fig


@st.cache_data
def load_logo_base64(logo_path: Path) -> str | None:
    """Load the project logo image as base64 for responsive banner rendering."""
    if not logo_path.exists():
        return None
    return base64.b64encode(logo_path.read_bytes()).decode("ascii")


def render_html(markup: str) -> None:
    """Render HTML cleanly without leading indentation that Markdown treats as code."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Student Marks Prediction",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_botanical_styles()

    logo_b64 = load_logo_base64(LOGO_PATH)
    if logo_b64:
        banner_html = (
            f'<div class="banner-frame">'
            f'<img src="data:image/png;base64,{logo_b64}" '
            f'alt="Student Marks Prediction" class="banner-logo" />'
            f"</div>"
        )
    else:
        banner_html = (
            '<div class="eyebrow">Academic Performance Forecasting · Linear Regression</div>'
            '<h1 class="page-title">Student Marks Prediction</h1>'
        )

    render_html(
        f"""
        {banner_html}
        <p class="page-subtitle">
            Estimate a student's expected final examination score from daily study habits,
            attendance, prior academic performance, sleep duration, and assignment completion
            using a pre-trained Scikit-learn Linear Regression model.
        </p>
        <hr class="header-rule" />
        """
    )

    model = None
    model_load_error = None
    try:
        model = load_trained_model(MODEL_PATH)
    except Exception as exc:
        model_load_error = str(exc)

    if model_load_error:
        st.error(
            f"Unable to load the trained model from `{MODEL_PATH}`: {model_load_error}. "
            "Please run `src/train_model.py` first before generating predictions."
        )

    left_col, right_col = st.columns([1.05, 1.25], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Student Habit &amp; Academic Inputs</div>
                <div class="card-caption">
                    Adjust the five indicators below and click <strong>Predict Final Marks</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )

            study_hours = st.slider(
                "Study Hours per Day (0–10)",
                min_value=0.0,
                max_value=10.0,
                value=5.0,
                step=0.1,
            )
            attendance = st.slider(
                "Attendance Percentage (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=0.5,
            )
            previous_marks = st.slider(
                "Previous Marks (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=68.0,
                step=0.5,
            )
            sleep_hours = st.slider(
                "Sleep Hours per Day (0–12)",
                min_value=0.0,
                max_value=12.0,
                value=7.0,
                step=0.1,
            )
            assignments_completed = st.slider(
                "Assignments Completed Percentage (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=0.5,
            )

            predict_clicked = st.button(
                "Predict Final Marks",
                type="primary",
                width="stretch",
                disabled=model is None,
            )

    if predict_clicked and model is not None:
        input_values = {
            "study_hours": float(study_hours),
            "attendance": float(attendance),
            "previous_marks": float(previous_marks),
            "sleep_hours": float(sleep_hours),
            "assignments_completed": float(assignments_completed),
        }
        try:
            input_df = pd.DataFrame(
                [[input_values[col] for col in FEATURE_ORDER]],
                columns=FEATURE_ORDER,
            )
            raw_prediction = float(model.predict(input_df)[0])
            bounded_prediction = float(np.clip(raw_prediction, 0.0, 100.0))
            st.session_state["prediction_result"] = {
                "inputs": input_values,
                "raw": raw_prediction,
                "bounded": bounded_prediction,
                "out_of_bounds": raw_prediction < 0.0 or raw_prediction > 100.0,
                "error": None,
            }
        except Exception as exc:
            st.session_state["prediction_result"] = {
                "error": f"Prediction failed: {exc}",
            }

    with right_col:
        result = st.session_state.get("prediction_result")

        if result and result.get("error"):
            st.markdown(
                f"""
                <div class="academic-card prediction-card">
                    <div class="card-title">Prediction Error</div>
                    <div class="bounds-notice">{result['error']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif result and "bounded" in result and model is not None:
            raw_val = result["raw"]
            bounded_val = result["bounded"]
            status_label, badge_class = classify_status(bounded_val)
            explanation_html = build_prediction_explanation(
                model,
                result["inputs"],
                bounded_val,
            )

            bounds_html = ""
            if result["out_of_bounds"]:
                bounds_html = (
                    f'<div class="bounds-notice">'
                    f"<strong>Bounds Applied:</strong> Raw linear regression output was "
                    f"<strong>{raw_val:.2f}</strong>, which falls outside the valid 0–100 marks scale. "
                    f"The displayed score has been bounded to <strong>{bounded_val:.2f}</strong>."
                    f"</div>"
                )

            render_html(
                f"""
                <div class="academic-card prediction-card">
                    <div class="card-title">Predicted Final Marks</div>
                    <div class="card-caption">Estimated outcome computed from the saved Linear Regression model</div>
                    <div class="score-panel">
                        <div class="score-display">{bounded_val:.2f}<span class="score-unit">/ 100</span></div>
                        <div class="status-badge {badge_class}">{status_label}</div>
                    </div>
                    {bounds_html}
                    <div class="explanation-box">{explanation_html}</div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div class="academic-card prediction-card">
                    <div class="card-title">Predicted Final Marks</div>
                    <div class="card-caption">Awaiting input submission</div>
                    <div class="score-panel">
                        <div class="score-display">--<span class="score-unit">/ 100</span></div>
                        <div class="status-badge badge-ontrack">Ready</div>
                    </div>
                    <div class="explanation-box">
                        Configure the five student indicators on the left and click
                        <strong>Predict Final Marks</strong> to generate an estimate from the trained model.
                    </div>
                </div>
                """
            )

        meta_rows_html = "".join(
            f'<div class="meta-row"><span class="meta-label">{label}</span>'
            f'<span class="meta-value">{value}</span></div>'
            for label, value in PROJECT_METADATA.items()
        )
        st.markdown(
            f"""
            <div class="academic-card">
                <div class="card-title">Project Information</div>
                <div class="card-caption">Verified training and Phase 5 test evaluation summary</div>
                {meta_rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    bottom_left, bottom_right = st.columns([1.25, 1.0], gap="large")

    with bottom_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-title">Actual vs. Predicted Evaluation</div>
                <div class="card-caption">
                    Held-out test set performance (n = 60) loaded from results/predictions.csv
                </div>
                """,
                unsafe_allow_html=True,
            )
            predictions_df = load_evaluation_predictions(PREDICTIONS_PATH)
            if predictions_df is not None:
                fig = render_evaluation_chart(predictions_df)
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            elif EVAL_CHART_PATH.exists():
                st.image(str(EVAL_CHART_PATH), width="stretch")
            else:
                st.info("Evaluation results file (results/predictions.csv) was not found.")

    with bottom_right:
        coef_summary = ""
        if model is not None:
            coef_items = ", ".join(
                f"{FEATURE_LABELS[col]} (+{float(coef):.2f})"
                if float(coef) >= 0
                else f"{FEATURE_LABELS[col]} ({float(coef):.2f})"
                for col, coef in zip(FEATURE_ORDER, model.coef_)
            )
            coef_summary = f"<li><strong>Learned Feature Weights:</strong> {coef_items} with intercept {float(model.intercept_):.2f}.</li>"

        render_html(
            f"""
            <div class="academic-card">
                <div class="card-title">Model Insights &amp; Field Notes</div>
                <div class="card-caption">Scope, assumptions, and interpretation boundaries</div>
                <ul class="notes-list">
                    {coef_summary}
                    <li><strong>Synthetic Cohort Scope:</strong> Trained on 240 synthetic student records and evaluated on 60 held-out records (R² = 0.8341, MAE = 3.1511).</li>
                    <li><strong>Linearity Assumption:</strong> Linear Regression models additive effects and does not capture diminishing returns or non-linear fatigue (for example, extreme oversleeping).</li>
                    <li><strong>Unobserved Factors:</strong> Exam difficulty, subject background, and personal circumstances outside the five tracked features are not represented.</li>
                    <li><strong>Output Bounds:</strong> Because an unconstrained linear plane can exceed [0, 100] at extreme combinations, predictions outside this range are explicitly flagged and bounded.</li>
                </ul>
            </div>
            """
        )


if __name__ == "__main__":
    main()
