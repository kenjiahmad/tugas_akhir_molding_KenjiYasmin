import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn.compose._column_transformer as _ct
import streamlit as st
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.features  # Wajib di-import sebelum joblib.load()

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

_orig_xgb_setstate = xgb.Booster.__setstate__


def _safe_xgb_setstate(self, state):
    try:
        _orig_xgb_setstate(self, state)
    except xgb.core.XGBoostError:
        buf = bytes(state["handle"])
        idx = buf.find(b"\x05Model{")
        if idx == -1:
            raise
        tmp = xgb.Booster()
        tmp.load_model(bytearray(buf[idx + 6 : -1]))
        self.handle = tmp.handle
        tmp.handle = None


xgb.Booster.__setstate__ = _safe_xgb_setstate

st.set_page_config(
    page_title="MoldGuard QC · Injection Molding Defect Prediction",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan SaaS Light Dashboard
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
    }

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Card containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    /* Primary button styling */
    .stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
        transition: all 0.15s ease;
    }

    .stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1D4ED8;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22);
    }

    /* KPI Card HTML */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
        margin-bottom: 8px;
    }
    .badge-blue {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }
    .badge-green {
        display: inline-block;
        background: #ECFDF5;
        color: #047857;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }
    .badge-amber {
        display: inline-block;
        background: #FFFBEB;
        color: #B45309;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 999px;
    }

    /* Status Alert Banners */
    .status-pass {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 4px solid #10B981;
        border-radius: 10px;
        padding: 14px 16px;
        color: #065F46;
    }
    .status-risk {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #EF4444;
        border-radius: 10px;
        padding: 14px 16px;
        color: #991B1B;
    }

    /* Mini telemetry boxes */
    .tele-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .tele-title {
        font-size: 0.74rem;
        color: #64748B;
        font-weight: 500;
    }
    .tele-val {
        font-size: 1.05rem;
        color: #0F172A;
        font-weight: 700;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_artefak():
    folder_artefak = ROOT_DIR / "artifacts"
    if not folder_artefak.exists():
        folder_artefak = ROOT_DIR / "models"

    model = joblib.load(folder_artefak / "model.joblib")

    preprocess = model.named_steps.get("preprocess")
    if preprocess is not None and hasattr(preprocess, "transformers_"):
        for _, trans, _ in preprocess.transformers_:
            if hasattr(trans, "named_steps"):
                for step in trans.named_steps.values():
                    if not hasattr(step, "_fill_dtype") and hasattr(step, "_fit_dtype"):
                        step._fill_dtype = step._fit_dtype

    with open(folder_artefak / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def rapikan_input(df: pd.DataFrame, fitur_wajib: list[str]) -> pd.DataFrame:
    df_clean = df[fitur_wajib].copy()
    for col in ["mesin", "shift", "bahan"]:
        df_clean[col] = df_clean[col].astype(str).str.strip()
    df_clean["mesin"] = df_clean["mesin"].str.upper()
    df_clean["shift"] = df_clean["shift"].str.lower()
    df_clean["bahan"] = df_clean["bahan"].str.upper()

    kolom_numerik = [c for c in fitur_wajib if c not in ["mesin", "shift", "bahan"]]
    for col in kolom_numerik:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    return df_clean


def buat_gauge_risiko(prob: float, threshold: float) -> go.Figure:
    bar_color = "#EF4444" if prob >= threshold else "#10B981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 34, "color": "#0F172A", "family": "Inter"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold * 100], "color": "#ECFDF5"},
                    {"range": [threshold * 100, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": "#1E293B", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    return fig


def buat_sample_csv() -> bytes:
    sample_data = pd.DataFrame(
        [
            {"mesin": "IM-01", "shift": "pagi", "bahan": "PP", "suhu_leleh_C": 235.0, "suhu_cetakan_C": 55.0, "tekanan_injeksi_bar": 920.0, "kecepatan_injeksi_mm_s": 82.0, "waktu_pendinginan_s": 19.0, "waktu_siklus_s": 33.0, "kelembaban_bahan_pct": 0.02},
            {"mesin": "IM-02", "shift": "siang", "bahan": "ABS", "suhu_leleh_C": 245.0, "suhu_cetakan_C": 60.0, "tekanan_injeksi_bar": 950.0, "kecepatan_injeksi_mm_s": 85.0, "waktu_pendinginan_s": 18.5, "waktu_siklus_s": 32.5, "kelembaban_bahan_pct": 0.03},
            {"mesin": "IM-03", "shift": "malam", "bahan": "ABS", "suhu_leleh_C": 288.0, "suhu_cetakan_C": 82.0, "tekanan_injeksi_bar": 620.0, "kecepatan_injeksi_mm_s": 42.0, "waktu_pendinginan_s": 10.5, "waktu_siklus_s": 24.0, "kelembaban_bahan_pct": 0.42},
            {"mesin": "IM-04", "shift": "pagi", "bahan": "PP", "suhu_leleh_C": 230.0, "suhu_cetakan_C": 50.0, "tekanan_injeksi_bar": 890.0, "kecepatan_injeksi_mm_s": 78.0, "waktu_pendinginan_s": 20.0, "waktu_siklus_s": 34.0, "kelembaban_bahan_pct": 0.02},
            {"mesin": "IM-01", "shift": "malam", "bahan": "PP", "suhu_leleh_C": 279.0, "suhu_cetakan_C": 78.0, "tekanan_injeksi_bar": 590.0, "kecepatan_injeksi_mm_s": 40.0, "waktu_pendinginan_s": 11.0, "waktu_siklus_s": 23.0, "kelembaban_bahan_pct": 0.38},
            {"mesin": "IM-02", "shift": "pagi", "bahan": "ABS", "suhu_leleh_C": 242.0, "suhu_cetakan_C": 58.0, "tekanan_injeksi_bar": 910.0, "kecepatan_injeksi_mm_s": 80.0, "waktu_pendinginan_s": 18.0, "waktu_siklus_s": 32.0, "kelembaban_bahan_pct": 0.03},
        ]
    )
    return sample_data.to_csv(index=False).encode("utf-8")


model, metadata = muat_artefak()
FITUR_WAJIB = metadata["fitur_input"]
THRESHOLD = float(metadata["threshold"])
VERSI_MODEL = metadata.get("versi_model", "1.0.0")

SHIFT_MAP = {
    "Morning (pagi)": "pagi",
    "Afternoon (siang)": "siang",
    "Night (malam)": "malam",
}

# --- SIDEBAR ---
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">
            <div style="background:#2563EB; color:white; width:34px; height:34px; border-radius:9px;
                        display:flex; align-items:center; justify-content:center; font-weight:700; font-size:16px;">
                MG
            </div>
            <div>
                <div style="font-weight:700; font-size:1.05rem; color:#0F172A; line-height:1.1;">MoldGuard QC</div>
                <div style="font-size:0.75rem; color:#64748B;">Manufacturing Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    menu = st.radio(
        "WORKSPACE",
        ["Single Cycle Inspection", "Batch Production Audit", "Model & Cost Architecture"],
        label_visibility="visible",
    )

    st.divider()

    st.markdown("**Quick Test Presets**")
    st.caption("Load sample machine parameters to test model behavior:")
    preset_choice = st.selectbox(
        "Preset",
        ["Standard Normal Cycle", "High-Risk Anomaly Cycle"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(
        f"""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px; font-size:0.78rem;">
            <div style="display:flex; align-items:center; gap:6px; font-weight:600; color:#0F172A; margin-bottom:4px;">
                <span style="width:8px; height:8px; background:#10B981; border-radius:50%; display:inline-block;"></span>
                Model v{VERSI_MODEL} Active
            </div>
            <div style="color:#64748B; line-height:1.45;">
                Threshold: <b>{THRESHOLD:.2f}</b> (20:1 FN/FP cost)<br>
                Built by <b>Kenji A. Darelly & Yasmin T. Nizarini</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- HEADER & KPI CARDS ---
st.markdown(
    """
    <div style="margin-bottom: 14px;">
        <h2 style="margin:0; font-size:1.65rem; font-weight:700; color:#0F172A;">
            Injection Molding Quality Control
        </h2>
        <p style="margin:4px 0 0 0; font-size:0.92rem; color:#64748B;">
            Real-time defect probability scoring and cost-optimized QC prioritization for molding lines.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Selected Algorithm</div>
            <div class="kpi-value">{metadata['algoritma']}</div>
            <span class="badge-blue">Production Pipeline</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Test PR-AUC</div>
            <div class="kpi-value">{metadata['metrik_test']['pr_auc']:.4f}</div>
            <span class="badge-green">Imbalanced Precision-Recall</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Defect Recall (Test)</div>
            <div class="kpi-value">{metadata['metrik_test']['recall']:.2%}</div>
            <span class="badge-green">High Defect Capture</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Decision Threshold</div>
            <div class="kpi-value">{THRESHOLD:.2f}</div>
            <span class="badge-amber">20:1 FN vs FP Cost Ratio</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# --- VIEW 1: SINGLE CYCLE INSPECTION ---
if menu == "Single Cycle Inspection":
    is_anomaly_preset = preset_choice == "High-Risk Anomaly Cycle"

    defaults = {
        "mesin_idx": 2 if is_anomaly_preset else 0,
        "shift_idx": 2 if is_anomaly_preset else 0,
        "bahan_idx": 0 if is_anomaly_preset else 1,
        "suhu_leleh": 288.0 if is_anomaly_preset else 240.0,
        "suhu_cetakan": 82.0 if is_anomaly_preset else 55.0,
        "tekanan": 610.0 if is_anomaly_preset else 900.0,
        "kecepatan": 42.0 if is_anomaly_preset else 80.0,
        "pendinginan": 10.5 if is_anomaly_preset else 18.0,
        "siklus": 24.0 if is_anomaly_preset else 32.0,
        "kelembaban": 0.42 if is_anomaly_preset else 0.03,
    }

    col_left, col_right = st.columns([1.35, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("#### Machine & Process Parameters")
            st.caption("Configure molding cycle telemetry to evaluate product defect risk.")

            with st.form("form_prediksi"):
                st.markdown("**1. Line & Material Setup**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    mesin = st.selectbox("Machine Unit", ["IM-01", "IM-02", "IM-03", "IM-04"], index=defaults["mesin_idx"])
                with c2:
                    shift_label = st.selectbox("Production Shift", list(SHIFT_MAP.keys()), index=defaults["shift_idx"])
                with c3:
                    bahan = st.selectbox("Polymer Resin", ["ABS", "PP"], index=defaults["bahan_idx"])

                st.markdown("**2. Thermal & Moisture Profile**")
                t1, t2, t3 = st.columns(3)
                with t1:
                    suhu_leleh = st.number_input("Melt Temp (°C)", min_value=100.0, max_value=400.0, value=defaults["suhu_leleh"], step=1.0)
                with t2:
                    suhu_cetakan = st.number_input("Mold Temp (°C)", min_value=10.0, max_value=150.0, value=defaults["suhu_cetakan"], step=1.0)
                with t3:
                    kelembaban_bahan = st.number_input("Resin Moisture (%)", min_value=0.0, max_value=5.0, value=defaults["kelembaban"], step=0.01, format="%.3f")

                st.markdown("**3. Injection Pressure & Cycle Timing**")
                p1, p2 = st.columns(2)
                with p1:
                    tekanan_injeksi = st.number_input("Injection Pressure (bar)", min_value=100.0, max_value=2500.0, value=defaults["tekanan"], step=10.0)
                    waktu_pendinginan = st.number_input("Cooling Time (sec)", min_value=1.0, max_value=120.0, value=defaults["pendinginan"], step=0.5)
                with p2:
                    kecepatan_injeksi = st.number_input("Injection Speed (mm/s)", min_value=5.0, max_value=300.0, value=defaults["kecepatan"], step=1.0)
                    waktu_siklus = st.number_input("Total Cycle Time (sec)", min_value=5.0, max_value=200.0, value=defaults["siklus"], step=0.5)

                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                st.form_submit_button("Run Quality Inspection", use_container_width=True)

    # Hitung prediksi langsung berdasarkan nilai form saat ini
    data_input = pd.DataFrame(
        [
            {
                "mesin": mesin,
                "shift": SHIFT_MAP[shift_label],
                "bahan": bahan,
                "suhu_leleh_C": suhu_leleh,
                "suhu_cetakan_C": suhu_cetakan,
                "tekanan_injeksi_bar": tekanan_injeksi,
                "kecepatan_injeksi_mm_s": kecepatan_injeksi,
                "waktu_pendinginan_s": waktu_pendinginan,
                "waktu_siklus_s": waktu_siklus,
                "kelembaban_bahan_pct": kelembaban_bahan,
            }
        ]
    )

    df_siap = rapikan_input(data_input, FITUR_WAJIB)
    prob = float(model.predict_proba(df_siap)[:, 1][0])
    is_cacat = prob >= THRESHOLD

    with col_right:
        with st.container(border=True):
            st.markdown("#### QC Risk Assessment")
            st.caption(f"Scored against decision threshold **{THRESHOLD:.2f}** ({THRESHOLD:.0%})")

            st.plotly_chart(buat_gauge_risiko(prob, THRESHOLD), use_container_width=True)

            if is_cacat:
                st.markdown(
                    f"""
                    <div class="status-risk">
                        <div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">
                            ⚠️ HIGH DEFECT RISK · MANUAL QC REQUIRED
                        </div>
                        <div style="font-size:0.84rem; line-height:1.45;">
                            Predicted probability (<b>{prob:.2%}</b>) exceeds the <b>{THRESHOLD:.0%}</b> operational threshold.
                            Route part to secondary inspection and verify resin moisture / barrel temperature.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="status-pass">
                        <div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">
                            ✅ PASS · WITHIN NORMAL OPERATING BOUNDS
                        </div>
                        <div style="font-size:0.84rem; line-height:1.45;">
                            Predicted probability (<b>{prob:.2%}</b>) is safely below the <b>{THRESHOLD:.0%}</b> threshold.
                            Part cleared for standard downstream packaging.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
            st.markdown("**Engineered Process Telemetry**")

            delta_suhu = suhu_leleh - suhu_cetakan
            rasio_pendinginan = (waktu_pendinginan / waktu_siklus) if waktu_siklus > 0 else 0.0
            laju_energi = tekanan_injeksi * kecepatan_injeksi
            indeks_uap = kelembaban_bahan * suhu_leleh

            e1, e2 = st.columns(2)
            with e1:
                st.markdown(
                    f'<div class="tele-box"><div class="tele-title">Thermal Delta (ΔT)</div><div class="tele-val">{delta_suhu:.1f} °C</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                st.markdown(
                    f'<div class="tele-box"><div class="tele-title">Injection Energy Index</div><div class="tele-val">{laju_energi:,.0f}</div></div>',
                    unsafe_allow_html=True,
                )
            with e2:
                st.markdown(
                    f'<div class="tele-box"><div class="tele-title">Cooling / Cycle Ratio</div><div class="tele-val">{rasio_pendinginan:.1%}</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                st.markdown(
                    f'<div class="tele-box"><div class="tele-title">Moisture-Thermal Index</div><div class="tele-val">{indeks_uap:.2f}</div></div>',
                    unsafe_allow_html=True,
                )

# --- VIEW 2: BATCH PRODUCTION AUDIT ---
elif menu == "Batch Production Audit":
    with st.container(border=True):
        top_b1, top_b2 = st.columns([2.2, 1])
        with top_b1:
            st.markdown("#### Batch Production CSV Audit")
            st.caption("Upload multi-cycle production logs to flag high-risk parts in bulk.")
        with top_b2:
            st.download_button(
                label="Download Sample CSV",
                data=buat_sample_csv(),
                file_name="sample_injection_molding_batch.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with st.expander("View Required CSV Schema"):
            st.code(", ".join(FITUR_WAJIB), language="text")

        file_csv = st.file_uploader("Upload production CSV file", type=["csv"])

    if file_csv is not None:
        df_upload = pd.read_csv(file_csv)
        kolom_kurang = [c for c in FITUR_WAJIB if c not in df_upload.columns]

        if kolom_kurang:
            st.error(f"Missing required columns in uploaded CSV: {kolom_kurang}")
        else:
            df_siap = rapikan_input(df_upload, FITUR_WAJIB)
            proba_batch = model.predict_proba(df_siap)[:, 1]
            pred_batch = (proba_batch >= THRESHOLD).astype(int)

            df_hasil = df_upload.copy()
            df_hasil["defect_probability"] = np.round(proba_batch, 4)
            df_hasil["predicted_defect"] = pred_batch
            df_hasil["qc_status"] = np.where(pred_batch == 1, "HIGH RISK", "NORMAL")

            total_rows = len(df_hasil)
            jml_cacat = int(pred_batch.sum())
            rate_cacat = jml_cacat / total_rows if total_rows > 0 else 0.0

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            b1.metric("Total Cycles Audited", f"{total_rows:,}")
            b2.metric("Flagged for QC Inspection", f"{jml_cacat:,}")
            b3.metric("Flagged Defect Rate", f"{rate_cacat:.1%}")

            with st.container(border=True):
                filter_opt = st.radio(
                    "Filter Table View",
                    ["All Cycles", "Flagged High Risk Only"],
                    horizontal=True,
                )
                df_view = df_hasil[df_hasil["predicted_defect"] == 1] if filter_opt == "Flagged High Risk Only" else df_hasil
                st.dataframe(df_view.head(100), use_container_width=True)

                csv_out = df_hasil.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Export Scored Audit Report (CSV)",
                    data=csv_out,
                    file_name="hasil_prediksi_molding.csv",
                    mime="text/csv",
                    type="primary",
                )

# --- VIEW 3: MODEL & COST ARCHITECTURE ---
elif menu == "Model & Cost Architecture":
    c_arch1, c_arch2 = st.columns([1.2, 1], gap="large")

    with c_arch1:
        with st.container(border=True):
            st.markdown("#### Model Benchmark Comparison (PR-AUC)")
            st.caption("Evaluated on 25,000 cleaned production records after removing 350 exact duplicates and imputing physically invalid sensor readings.")

            df_bench = pd.DataFrame(
                {
                    "Model": ["Dummy Baseline", "Logistic Regression", "Random Forest", "XGBoost (Val)", "XGBoost (Test)"],
                    "PR-AUC": [0.0748, 0.4989, 0.5913, 0.6194, 0.6504],
                }
            )
            fig_bar = go.Figure(
                go.Bar(
                    x=df_bench["PR-AUC"],
                    y=df_bench["Model"],
                    orientation="h",
                    marker_color=["#CBD5E1", "#93C5FD", "#60A5FA", "#3B82F6", "#1D4ED8"],
                    text=[f"{v:.4f}" for v in df_bench["PR-AUC"]],
                    textposition="outside",
                )
            )
            fig_bar.update_layout(
                height=290,
                margin=dict(l=10, r=45, t=10, b=10),
                xaxis=dict(range=[0, 0.75], gridcolor="#F1F5F9"),
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Inter", "color": "#0F172A"},
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with c_arch2:
        with st.container(border=True):
            st.markdown("#### Cost-Sensitive Threshold Optimization")
            st.markdown(
                """
                Standard `0.50` probability thresholds miss too many defective parts in imbalanced manufacturing datasets.
                By modeling operational inspection economics:
                - **False Negative (Escaped Defect):** Rp 500,000 loss
                - **False Positive (Extra QC Check):** Rp 25,000 cost
                - **Cost Ratio:** **20 : 1**

                Lowering the decision threshold to **`0.23`** minimizes total expected quality loss while capturing **87.92%** of defective cycles on unseen test data.
                """
            )