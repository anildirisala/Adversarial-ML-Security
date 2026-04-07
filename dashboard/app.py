from __future__ import annotations

import glob
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Adversarial ML Security Dashboard", page_icon="🛡", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --bg-top: #1a2436;
        --bg-mid: #111a2a;
        --bg-bottom: #0c111a;
        --text-main: #e8edf7;
        --text-soft: #b7c3d9;
        --accent: #7dd3fc;
        --card-bg: rgba(25, 35, 52, 0.72);
        --card-border: rgba(160, 185, 220, 0.25);
    }
    .stApp {
        background: radial-gradient(circle at 14% 12%, var(--bg-top), var(--bg-mid) 48%, var(--bg-bottom) 100%);
        color: var(--text-main);
    }
    .block-container {
        padding-top: 1.5rem;
        color: var(--text-main);
    }
    .glass {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1rem;
        color: var(--text-main);
    }
    h1, h2, h3 { color: var(--accent) !important; }
    p, label, span, div, li { color: var(--text-main); }

    [data-testid="stMetricLabel"] * {
        color: var(--text-soft) !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] * {
        color: #f8fbff !important;
    }

    [data-testid="stDataFrame"] {
        background: rgba(15, 22, 34, 0.7);
        border-radius: 12px;
    }

    [data-baseweb="select"] > div {
        background-color: rgba(24, 34, 50, 0.9) !important;
        color: var(--text-main) !important;
        border-color: var(--card-border) !important;
    }

    button[role="tab"] {
        color: var(--text-soft) !important;
    }
    button[role="tab"][aria-selected="true"] {
        color: #f8fbff !important;
        border-bottom-color: var(--accent) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_plot_theme(fig):
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dce6f8"),
        title_font=dict(color="#93c5fd"),
        legend_font=dict(color="#dce6f8"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.18)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.18)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
    )
    return fig

st.title("Adversarial ML Benchmark and Defense Console")
st.caption("L4 analysis: robust attacks, extraction risk, transferability, and uncertainty")

results_dir = "results"
files = sorted(glob.glob(os.path.join(results_dir, "metrics_*.csv")))

if not files:
    st.warning("No results found. Run: python -m scripts.run_experiments")
    st.stop()

selected = st.selectbox("Select result file", options=files, index=len(files) - 1)
df = pd.read_csv(selected)

for col in ["percentage", "value", "std", "ci95", "epsilon"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "run_id" in df.columns:
    df_agg = df[df["run_id"].astype(str) == "aggregate"].copy()
    df_runs = df[df["run_id"].astype(str) != "aggregate"].copy()
else:
    df_agg = df.copy()
    df_runs = pd.DataFrame(columns=df.columns)


def get_metric(metric: str, variant: str = "system"):
    frame = df_agg
    if "variant" in frame.columns:
        frame = frame[(frame["metric"] == metric) & (frame["variant"] == variant)]
    else:
        frame = frame[frame["metric"] == metric]
    if frame.empty:
        return None
    return frame.iloc[0]


k1, k2, k3, k4 = st.columns(4)
with k1:
    sec = get_metric("security_score", "system")
    st.metric("Security Score", f"{sec['value']:.3f}" if sec is not None else "N/A")
with k2:
    cl = get_metric("clean_accuracy", "baseline")
    st.metric("Baseline Clean", f"{cl['percentage']:.2f}%" if cl is not None else "N/A")
with k3:
    fg = get_metric("fgsm_accuracy", "defended")
    st.metric("Defended FGSM", f"{fg['percentage']:.2f}%" if fg is not None else "N/A")
with k4:
    tr = get_metric("transfer_fgsm_accuracy", "transfer")
    st.metric("Transfer FGSM", f"{tr['percentage']:.2f}%" if tr is not None else "N/A")

tab1, tab2, tab3, tab4 = st.tabs(["Core Robustness", "Advanced Attacks", "Extraction & Transfer", "Calibration & Variability"])

with tab1:
    plot_df = df_agg[df_agg["metric"].isin(["clean_accuracy", "fgsm_accuracy", "pgd_accuracy"])].copy()
    plot_df["scenario"] = plot_df["metric"] + "_" + plot_df.get("variant", "baseline").astype(str)
    fig = px.bar(
        plot_df,
        x="scenario",
        y="percentage",
        color="variant" if "variant" in plot_df.columns else "scenario",
        title="Core Accuracy Comparison",
        text="percentage",
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(showlegend=False)
    apply_plot_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    sweep = df_agg[df_agg["metric"] == "fgsm_accuracy_sweep"].copy()
    if not sweep.empty:
        curve = px.line(
            sweep.sort_values("epsilon"),
            x="epsilon",
            y="percentage",
            color="variant",
            markers=True,
            title="FGSM Robust Accuracy vs Epsilon",
        )
        apply_plot_theme(curve)
        st.plotly_chart(curve, use_container_width=True)

    matrix_df = df_agg[df_agg["metric"].isin(["fgsm_accuracy", "pgd_accuracy", "deepfool_accuracy", "cw_accuracy"])].copy()
    if not matrix_df.empty:
        matrix_df["attack"] = matrix_df["metric"].str.replace("_accuracy", "", regex=False)
        pivot = matrix_df.pivot_table(index="attack", columns="variant", values="percentage", aggfunc="mean")
        heat = px.imshow(pivot, text_auto=".2f", aspect="auto", color_continuous_scale="Blues", title="Attack-Defense Matrix")
        apply_plot_theme(heat)
        st.plotly_chart(heat, use_container_width=True)

with tab2:
    adv = df_agg[df_agg["metric"].isin(["fgsm_accuracy", "pgd_accuracy", "deepfool_accuracy", "cw_accuracy", "autoattack_accuracy"])].copy()
    if not adv.empty:
        adv["attack"] = adv["metric"].str.replace("_accuracy", "", regex=False)
        fig_adv = px.bar(
            adv,
            x="attack",
            y="percentage",
            color="variant",
            barmode="group",
            title="Advanced Attack Comparison",
            text="percentage",
        )
        fig_adv.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        apply_plot_theme(fig_adv)
        st.plotly_chart(fig_adv, use_container_width=True)

    auto_available = get_metric("autoattack_available", "baseline")
    if auto_available is not None and auto_available["value"] == 0:
        st.info("AutoAttack is currently disabled/unavailable. Enable attack.enable_autoattack and install autoattack to include it.")

with tab3:
    extract_sweep = df_agg[df_agg["metric"] == "extraction_fidelity_sweep"].copy()
    if not extract_sweep.empty:
        ex_fig = px.line(
            extract_sweep.sort_values("epsilon"),
            x="epsilon",
            y="percentage",
            markers=True,
            color="variant",
            title="Model Extraction Fidelity vs Query Budget",
        )
        ex_fig.update_layout(xaxis_title="Queries", yaxis_title="Fidelity (%)")
        apply_plot_theme(ex_fig)
        st.plotly_chart(ex_fig, use_container_width=True)

    clean = get_metric("clean_accuracy", "defended")
    robust = get_metric("fgsm_accuracy", "defended")
    gap = get_metric("extraction_gap", "system")
    reject = get_metric("reject_rate", "defended")
    if clean is not None and robust is not None and gap is not None and reject is not None:
        radar_labels = ["Clean", "Robust", "ExtractionRes", "Detection"]
        radar_values = [
            float(clean["value"]),
            float(robust["value"]),
            float(max(0.0, 1.0 - gap["value"])),
            float(reject["value"]),
        ]
        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(r=radar_values + [radar_values[0]], theta=radar_labels + [radar_labels[0]], fill="toself", name="Defended"))
        radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(148, 163, 184, 0.2)", tickfont=dict(color="#dce6f8")),
                angularaxis=dict(tickfont=dict(color="#dce6f8")),
                bgcolor="rgba(0,0,0,0)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#dce6f8"),
            showlegend=False,
            title="Security Trade-off Radar",
            title_font=dict(color="#93c5fd"),
        )
        st.plotly_chart(radar, use_container_width=True)

with tab4:
    calib = df_agg[df_agg["metric"].isin(["ece", "nll"])].copy()
    if not calib.empty:
        fig_calib = px.bar(calib, x="metric", y="value", color="variant", title="Calibration Diagnostics")
        apply_plot_theme(fig_calib)
        st.plotly_chart(fig_calib, use_container_width=True)

    if not df_runs.empty:
        variability = df_runs[df_runs["metric"].isin(["clean_accuracy", "fgsm_accuracy", "security_score", "ece"])].copy()
        variability["label"] = variability["metric"] + "_" + variability["variant"].astype(str)
        fig_var = px.box(
            variability,
            x="label",
            y="value",
            color="variant",
            title="Run-to-Run Variability",
        )
        apply_plot_theme(fig_var)
        st.plotly_chart(fig_var, use_container_width=True)

st.subheader("Raw Metrics")
st.dataframe(df, use_container_width=True)

st.markdown(
    """
    <div class='glass'>
    <b>Interpretation:</b> Strong systems preserve clean accuracy, maintain robust accuracy under stronger attacks,
    limit extraction fidelity under increasing queries, and remain calibrated under shift.
    </div>
    """,
    unsafe_allow_html=True,
)
