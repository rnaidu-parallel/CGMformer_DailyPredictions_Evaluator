import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from google.cloud import storage
from google.oauth2 import service_account
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="Glucose Prediction Evaluator", layout="wide")

# --- GCP setup ---
GCP_BUCKET = os.getenv("GCP_BUCKET", "gl-predictor-data")


@st.cache_resource
def get_storage_client():
    private_key = os.getenv("GOOGLE_PREDICTOR_PROJECT_PRIVATE_KEY", "")
    if private_key:
        info = {
            "type": "service_account",
            "project_id": os.getenv("GOOGLE_PREDICTOR_PROJECT_ID"),
            "private_key_id": os.getenv("GOOGLE_PREDICTOR_PROJECT_PRIVATE_KEY_ID"),
            "private_key": private_key.replace("\\n", "\n"),
            "client_email": "sugarfit-gl-predictor@gl-predictor.iam.gserviceaccount.com",
            "client_id": "117681144420868741331",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/sugarfit-gl-predictor%40gl-predictor.iam.gserviceaccount.com",
            "universe_domain": "googleapis.com",
        }
        credentials = service_account.Credentials.from_service_account_info(info)
        return storage.Client(credentials=credentials, project=info["project_id"])
    return storage.Client()


# --- Sidebar controls ---
st.sidebar.header("Controls")

eval_date = st.sidebar.date_input(
    "Evaluation Date",
    value=pd.Timestamp.today(),
    max_value=pd.Timestamp.today(),
)

model_type = st.sidebar.radio("Model", ["Post CGM", "During CGM"])

# --- Load data ---
BLOB_NAMES = {
    "Post CGM": "post_cgm_evals.csv",
    "During CGM": "during_cgm_evals.csv",
}


@st.cache_data(ttl=600)
def load_data(date_str: str, model: str) -> pd.DataFrame:
    """Fetch prediction CSV from GCP bucket."""
    blob_path = f"lstm_predictions/{date_str}/{BLOB_NAMES[model]}"
    try:
        client = get_storage_client()
        bucket = client.bucket(GCP_BUCKET)
        blob = bucket.blob(blob_path)
        csv_data = blob.download_as_bytes()
        return pd.read_csv(io.BytesIO(csv_data))
    except Exception as e:
        if "404" in str(e) or "No such object" in str(e):
            st.warning(
                f"No data available for **{date_str}** ({model}). Try selecting a different date."
            )
        else:
            st.error(f"Error loading data: {e}")
        st.stop()


df = load_data(eval_date.strftime("%Y-%m-%d"), model_type)

# Column references
PRED_COLS = [f"pred_t{i}" for i in range(8)]
TRUE_BEFORE = [f"before_meal_{i}" for i in range(4)]
TRUE_POST = [f"post_meal_{i}" for i in range(8)]
TRUE_COLS = TRUE_POST  # predictions correspond to post-meal values


# ============================================================
# Evaluation metrics (computed on the full dataset)
# ============================================================
def compute_stats(df: pd.DataFrame) -> dict:
    pred = df[PRED_COLS].values
    true = df[TRUE_COLS].values
    n = len(df)

    # --- Peak value error ---
    pred_peak_vals = pred.max(axis=1)
    true_peak_vals = true.max(axis=1)
    peak_val_err = pred_peak_vals - true_peak_vals
    abs_peak_val_err = np.abs(peak_val_err)

    peak_abs_thresholds = [10, 20, 30]
    peak_abs_pcts = {}
    for t in peak_abs_thresholds:
        count = int((abs_peak_val_err <= t).sum())
        peak_abs_pcts[t] = (count, n)

    # percentage error
    peak_pct_err = (
        np.abs(peak_val_err / np.where(true_peak_vals == 0, 1, true_peak_vals)) * 100
    )
    peak_pct_thresholds = [10, 20, 30]
    peak_pct_pcts = {}
    for t in peak_pct_thresholds:
        count = int((peak_pct_err <= t).sum())
        peak_pct_pcts[t] = (count, n)

    # --- Peak index error ---
    pred_peak_idx = pred.argmax(axis=1)
    true_peak_idx = true.argmax(axis=1)
    peak_idx_diff = np.abs(pred_peak_idx - true_peak_idx)
    max_diff = int(peak_idx_diff.max())
    peak_idx_cum = {}
    for d in range(max_diff + 1):
        count = int((peak_idx_diff <= d).sum())
        peak_idx_cum[d] = (count, n)

    # --- Recovery logic accuracy ---
    # Recovery = value after peak drops below (peak + baseline) / 2
    recovery_correct = 0
    for i in range(n):
        true_baseline = true[i, 0]
        true_peak_val = true_peak_vals[i]
        true_peak_i = true_peak_idx[i]
        true_thresh = (true_peak_val + true_baseline) / 2
        if true_peak_i < 7:
            true_recovered = np.any(true[i, true_peak_i + 1 :] < true_thresh)
        else:
            true_recovered = False

        pred_baseline = pred[i, 0]
        pred_peak_val = pred_peak_vals[i]
        pred_peak_i = pred_peak_idx[i]
        pred_thresh = (pred_peak_val + pred_baseline) / 2
        if pred_peak_i < 7:
            pred_recovered = np.any(pred[i, pred_peak_i + 1 :] < pred_thresh)
        else:
            pred_recovered = False

        if true_recovered == pred_recovered:
            recovery_correct += 1

    # --- AUC error (shoelace formula with actual time offsets) ---
    # Shoelace for trapezoid (x1,0),(x2,0),(x2,y2),(x1,y1) simplifies to:
    # 0.5 * |x2*(y1+y2) - x1*(y1+y2)| = 0.5 * (x2-x1) * |y1+y2|
    times = np.array([15, 30, 45, 60, 75, 90, 105, 120], dtype=float)
    true_auc = np.zeros(n)
    pred_auc = np.zeros(n)
    for seg in range(7):
        dx = times[seg + 1] - times[seg]
        true_auc += 0.5 * dx * np.abs(true[:, seg] + true[:, seg + 1])
        pred_auc += 0.5 * dx * np.abs(pred[:, seg] + pred[:, seg + 1])

    auc_abs_err = np.abs(pred_auc - true_auc)
    auc_mae = float(auc_abs_err.mean())

    auc_pct_err = np.where(true_auc != 0, (auc_abs_err / true_auc) * 100, 0)
    auc_pct_thresholds = [5, 10, 15, 20, 30]
    auc_pct_pcts = {}
    for t in auc_pct_thresholds:
        count = int((auc_pct_err <= t).sum())
        auc_pct_pcts[t] = (count, n)

    return {
        "n": n,
        "peak_abs": peak_abs_pcts,
        "peak_pct": peak_pct_pcts,
        "peak_idx": peak_idx_cum,
        "recovery": (recovery_correct, n),
        "auc_mae": auc_mae,
        "auc_pct": auc_pct_pcts,
    }


stats = compute_stats(df)

# ============================================================
# Display summary
# ============================================================
st.header(f"Evaluation Summary — {model_type} | {eval_date.strftime('%Y-%m-%d')}")

total = stats["n"]
rc, rc_n = stats["recovery"]

# --- Top-level metric cards ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Samples", f"{total}")
m2.metric("Peak ±20%", f"{stats['peak_pct'][20][0]/total*100:.1f}%")
m3.metric("Recovery Accuracy", f"{rc/rc_n*100:.1f}%")
m4.metric("AUC MAE", f"{stats['auc_mae']:.0f} mg/dL·min")

st.markdown("")


def make_horizontal_bar_chart(labels, values, title, color="#636EFA"):
    """Create a compact horizontal bar chart with percentages."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=color,
            marker_cornerradius=4,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(size=13),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(range=[0, 105], showgrid=False, showticklabels=False),
        yaxis=dict(autorange="reversed", tickfont=dict(size=13)),
        height=40 + 36 * len(labels),
        margin=dict(l=0, r=40, t=36, b=0),
        bargap=0.35,
    )
    return fig


col1, col2 = st.columns(2)

with col1:
    labels = [f"±{t} mg/dL" for t in stats["peak_abs"]]
    vals = [c / n * 100 for c, n in stats["peak_abs"].values()]
    st.plotly_chart(
        make_horizontal_bar_chart(
            labels, vals, "Peak Value Error (Absolute)", "#4C9BE8"
        ),
        width="stretch",
    )

    labels = [f"±{t}%" for t in stats["peak_pct"]]
    vals = [c / n * 100 for c, n in stats["peak_pct"].values()]
    st.plotly_chart(
        make_horizontal_bar_chart(
            labels, vals, "Peak Value Error (Percentage)", "#4C9BE8"
        ),
        width="stretch",
    )

with col2:
    labels = [
        f"Exact" if d == 0 else f"≤ {d} step{'s' if d > 1 else ''}"
        for d in stats["peak_idx"]
    ]
    vals = [c / n * 100 for c, n in stats["peak_idx"].values()]
    st.plotly_chart(
        make_horizontal_bar_chart(
            labels, vals, "Peak Index Error (Cumulative)", "#7C6FD4"
        ),
        width="stretch",
    )

    labels = [f"±{t}%" for t in stats["auc_pct"]]
    vals = [c / n * 100 for c, n in stats["auc_pct"].values()]
    st.plotly_chart(
        make_horizontal_bar_chart(labels, vals, "AUC Error Thresholds", "#E8834C"),
        width="stretch",
    )


# ============================================================
# Per-user / per-meal exploration
# ============================================================
st.markdown("---")
st.header("Individual Meal Analysis")

users = sorted(df["user_id"].unique())
selected_user = st.selectbox("Select User", users, format_func=lambda x: str(x))

user_df = df[df["user_id"] == selected_user]

# Build meal options: meal_slot + meal_name + sample_index for uniqueness
meal_options = user_df.apply(
    lambda r: f"{r['meal_slot']} — {r['meal_name']}", axis=1
).tolist()
selected_meal_label = st.selectbox("Select Meal", meal_options)

if selected_meal_label:
    meal_idx = meal_options.index(selected_meal_label)
    row = user_df.iloc[meal_idx]

    # Build time-series
    before_vals = row[TRUE_BEFORE].values.astype(float)
    true_post_vals = row[TRUE_COLS].values.astype(float)
    pred_vals = row[PRED_COLS].values.astype(float)

    true_full = np.concatenate([before_vals, true_post_vals])
    # For predicted, we only have post-meal predictions; pad before-meal with NaN
    pred_full = np.concatenate([np.full(len(before_vals), np.nan), pred_vals])

    n_before = len(before_vals)
    n_total = len(true_full)
    labels = [f"t-{n_before - i}" for i in range(n_before)] + [
        f"t{i}" for i in range(len(true_post_vals))
    ]

    # --- Plot ---
    fig = go.Figure()

    # Before-meal shading (up to and including the meal point t-1)
    fig.add_vrect(
        x0=-0.5, x1=n_before - 1, fillcolor="rgba(200,200,200,0.2)", line_width=0
    )

    # Meal line at t-1 (the last before-meal point = meal time)
    fig.add_vline(
        x=n_before - 1, line_dash="dot", line_color="purple", annotation_text="Meal"
    )

    # True line
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=true_full,
            mode="lines+markers",
            name="True",
            line=dict(color="#2ecc71", width=2),
            marker=dict(size=8, symbol="circle"),
        )
    )

    # Predicted line
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=pred_full,
            mode="lines+markers",
            name="Predicted",
            line=dict(color="#e74c3c", width=2, dash="dash"),
            marker=dict(size=8, symbol="square"),
        )
    )

    # Error shading between true and predicted (post-meal region only)
    post_labels = labels[n_before:]
    fig.add_trace(
        go.Scatter(
            x=post_labels + post_labels[::-1],
            y=list(true_post_vals) + list(pred_vals[::-1]),
            fill="toself",
            fillcolor="rgba(173,216,230,0.3)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Per-sample metrics
    errors = pred_vals - true_post_vals
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    me = float(np.mean(errors))

    fig.update_layout(
        title=dict(
            text=(
                f"Glucose Response: Before & After Meal<br>"
                f"<sup>Fold: {int(row['fold'])} | Split: {row['split']} | Sample Index: {int(row['sample_index'])}</sup>"
            )
        ),
        xaxis_title="Time Point (relative to meal)",
        yaxis_title="Glucose Value (mg/dL)",
        legend=dict(x=0.01, y=0.99),
        height=500,
        annotations=[
            dict(
                xref="paper",
                yref="paper",
                x=0.98,
                y=0.02,
                xanchor="right",
                yanchor="bottom",
                text=f"MAE: {mae:.2f}<br>RMSE: {rmse:.2f}<br>Mean Error: {me:.2f}",
                showarrow=False,
                bordercolor="#555",
                borderwidth=1,
                borderpad=6,
                bgcolor="rgba(255,255,255,0.95)",
                font=dict(family="monospace", size=13, color="#222"),
            )
        ],
    )

    st.plotly_chart(fig, width="stretch")

    # Meal metadata
    with st.expander("Meal Details"):
        st.write(f"**Meal:** {row['meal_name']}")
        st.write(f"**Slot:** {row['meal_slot']}")
        st.write(f"**Timestamp:** {row['meal_timestamp']}")
        st.write(f"**Calories:** {row['calories']:.1f}")
        st.write(
            f"**Carbs:** {row['carbohydrates']:.1f}g | Fat: {row['fat']:.1f}g | Protein: {row['protein']:.1f}g | Fibre: {row['fibre']:.1f}g"
        )
