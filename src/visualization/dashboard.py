"""
src/visualization/dashboard.py
================================
Streamlit dashboard for Urban Traffic Anomaly Detection analytics.

CRITICAL FIX: sys.path is patched at the very top of this file so that
'src' is always importable regardless of how/where Streamlit is launched.

Run from the project root:
    streamlit run src/visualization/dashboard.py
    -- OR --
    python main.py dashboard
"""

from __future__ import annotations

# ═══════════════════════════════════════════════════════════════════════════════
# PATH FIX — Must be FIRST, before any src.* import.
# Streamlit launches scripts in their own process and does NOT inherit
# PYTHONPATH, so we manually insert the project root into sys.path here.
# ═══════════════════════════════════════════════════════════════════════════════
import sys
import os
from pathlib import Path

# Walk up from this file's location to find the project root
# (the directory that contains both 'src/' and 'config/')
_THIS_FILE  = Path(__file__).resolve()
_SEARCH     = _THIS_FILE
for _ in range(6):           # safety: max 6 levels up
    _SEARCH = _SEARCH.parent
    if (_SEARCH / "config" / "config.yaml").exists():
        if str(_SEARCH) not in sys.path:
            sys.path.insert(0, str(_SEARCH))
        break

# ═══════════════════════════════════════════════════════════════════════════════

import os
import tempfile
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Urban Traffic Anomaly Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
section[data-testid="stSidebar"] { background-color: #0f1117; }
div[data-testid="metric-container"] {
    background: linear-gradient(135deg,#1a1d27,#252836);
    border-left: 4px solid #e63946;
    border-radius: 8px; padding: 12px 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
div[data-testid="metric-container"] label { color:#8b8fa8!important; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color:#f1f3f5!important; font-size:2rem!important;
}
.section-header {
    background:linear-gradient(90deg,#e63946,#457b9d);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    font-size:1.3rem;font-weight:700;margin-bottom:8px;
}
.stApp { background-color:#12141c; }
</style>
""", unsafe_allow_html=True)

ANOMALY_COLORS = {
    "wrong_way_driving":   "#e63946",
    "sudden_stopping":     "#f4a261",
    "abnormal_speed":      "#e9c46a",
    "crowd_gathering":     "#7209b7",
    "lane_deviation":      "#457b9d",
    "statistical_anomaly": "#6c757d",
}


# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data
def load_tracks_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Cast numeric columns — CSV may load them as strings
    for col in ["speed_smooth_kmh", "speed_kmh", "cx", "cy",
                "frame_idx", "track_id", "acceleration_kmh_s",
                "lateral_deviation_px", "local_density"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df

@st.cache_data
def load_anomalies_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "anomaly_type" in df.columns:
        df["anomaly_type"] = df["anomaly_type"].fillna("statistical_anomaly")
    # Always cast numeric columns — CSV may load them as strings
    for col in ["severity", "cx", "cy", "frame_idx", "track_id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("## 🚦 Traffic Anomaly\nDetection Dashboard")
        st.divider()

        st.markdown("### 📂 Data Source")
        mode = st.radio(
            "Input mode",
            ["Load Existing Results", "Upload & Process Video"],
            label_visibility="collapsed",
        )

        tracks_path    = None
        anomalies_path = None
        video_path     = None

        if mode == "Load Existing Results":
            tracks_path = st.text_input(
                "Tracks CSV path",
                value="outputs/csv/smoke_test_tracks.csv",
                placeholder="outputs/csv/video_tracks.csv",
            )
            anomalies_path = st.text_input(
                "Anomalies CSV path",
                value="outputs/csv/smoke_test_anomalies.csv",
                placeholder="outputs/csv/video_anomalies.csv",
            )
            if st.button("📂 Load CSV Files", use_container_width=True, type="primary"):
                st.session_state["load_csvs"] = True
        else:
            video_file = st.file_uploader(
                "Upload dashcam video",
                type=["mp4", "avi", "mov", "mkv"],
            )
            if video_file:
                st.success(f"✅ {video_file.name} ({video_file.size // 1024} KB)")
                video_path = video_file

            if st.button("▶ Run Pipeline on Video", use_container_width=True, type="primary"):
                if video_path:
                    st.session_state["run_pipeline"] = True
                else:
                    st.warning("Please upload a video first.")

        st.divider()
        st.markdown("### 🔧 Filters")
        selected_anomaly_types = st.multiselect(
            "Anomaly types",
            options=list(ANOMALY_COLORS.keys()),
            default=list(ANOMALY_COLORS.keys()),
        )
        min_severity = st.slider("Min severity", 0.0, 1.0, 0.0, 0.05)
        selected_classes = st.multiselect(
            "Object classes",
            options=["car", "motorcycle", "bus", "truck", "person"],
            default=["car", "motorcycle", "bus", "truck", "person"],
        )

        st.divider()
        st.markdown("### ℹ️ Project Root")
        st.code(str(_SEARCH), language=None)

    return {
        "mode":                   mode,
        "tracks_path":            tracks_path,
        "anomalies_path":         anomalies_path,
        "video_path":             video_path,
        "selected_anomaly_types": selected_anomaly_types,
        "min_severity":           min_severity,
        "selected_classes":       selected_classes,
    }


# ── KPI metrics ───────────────────────────────────────────────────────────────

def render_metrics(tracks_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    unique_tracks  = tracks_df["track_id"].nunique()       if not tracks_df.empty    else 0
    total_frames   = tracks_df["frame_idx"].nunique()      if not tracks_df.empty    else 0
    total_anom     = len(anomalies_df)                     if not anomalies_df.empty else 0
    avg_speed      = tracks_df["speed_smooth_kmh"].mean()  if "speed_smooth_kmh" in tracks_df.columns else 0.0
    max_speed      = tracks_df["speed_smooth_kmh"].max()   if "speed_smooth_kmh" in tracks_df.columns else 0.0
    with c1: st.metric("🚗 Unique Tracks",    f"{unique_tracks:,}")
    with c2: st.metric("🎞️ Frames Analyzed",  f"{total_frames:,}")
    with c3: st.metric("⚠️ Anomaly Events",   f"{total_anom:,}")
    with c4: st.metric("📊 Avg Speed",         f"{avg_speed:.1f} km/h")
    with c5: st.metric("🔺 Peak Speed",        f"{max_speed:.1f} km/h")


# ── Charts ─────────────────────────────────────────────────────────────────────

def render_anomaly_timeline(anomalies_df: pd.DataFrame) -> None:
    st.markdown('<p class="section-header">⚠️ Anomaly Timeline</p>', unsafe_allow_html=True)
    if anomalies_df.empty:
        st.info("No anomaly events to display.")
        return
    hover = [c for c in ["track_id","class_name","severity","description"] if c in anomalies_df.columns]
    fig = px.scatter(
        anomalies_df, x="frame_idx", y="anomaly_type",
        color="anomaly_type", size="severity", size_max=16,
        color_discrete_map=ANOMALY_COLORS, hover_data=hover,
        labels={"frame_idx":"Frame","anomaly_type":"Anomaly Type"},
        template="plotly_dark",
    )
    fig.update_layout(plot_bgcolor="#1a1d27", paper_bgcolor="#1a1d27",
                      height=320, margin=dict(l=10,r=10,t=10,b=40),
                      xaxis=dict(gridcolor="#2a2d3a"), yaxis=dict(gridcolor="#2a2d3a"))
    st.plotly_chart(fig, use_container_width=True)


def render_speed_distribution(tracks_df: pd.DataFrame) -> None:
    st.markdown('<p class="section-header">🏎️ Speed Distribution</p>', unsafe_allow_html=True)
    if "speed_smooth_kmh" not in tracks_df.columns or tracks_df.empty:
        st.info("No speed data available.")
        return
    speeds = tracks_df["speed_smooth_kmh"].dropna()
    speeds = speeds[speeds > 0]
    fig = go.Figure(go.Histogram(x=speeds, nbinsx=50, marker_color="#457b9d", opacity=0.85))
    fig.add_vline(x=120, line_dash="dash", line_color="#e63946", annotation_text="Max 120")
    fig.update_layout(xaxis_title="Speed (km/h)", yaxis_title="Count",
                      template="plotly_dark", plot_bgcolor="#1a1d27",
                      paper_bgcolor="#1a1d27", height=300, margin=dict(l=10,r=10,t=10,b=40))
    st.plotly_chart(fig, use_container_width=True)


def render_anomaly_breakdown(anomalies_df: pd.DataFrame) -> None:
    st.markdown('<p class="section-header">📊 Anomaly Breakdown</p>', unsafe_allow_html=True)
    if anomalies_df.empty:
        st.info("No anomalies detected.")
        return
    counts = anomalies_df["anomaly_type"].value_counts().reset_index()
    counts.columns = ["anomaly_type", "count"]
    fig = px.pie(counts, names="anomaly_type", values="count", hole=0.5,
                 color="anomaly_type", color_discrete_map=ANOMALY_COLORS,
                 template="plotly_dark")
    fig.update_layout(plot_bgcolor="#1a1d27", paper_bgcolor="#1a1d27",
                      height=300, margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_track_heatmap(tracks_df: pd.DataFrame) -> None:
    st.markdown('<p class="section-header">🗺️ Object Position Heatmap</p>', unsafe_allow_html=True)
    if "cx" not in tracks_df.columns or tracks_df.empty:
        st.info("No position data.")
        return
    fig = go.Figure(go.Histogram2dContour(
        x=tracks_df["cx"], y=tracks_df["cy"],
        colorscale="Hot", reversescale=True, showscale=True,
        line=dict(width=0),
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="X (px)", yaxis_title="Y (px)",
                      template="plotly_dark", plot_bgcolor="#1a1d27",
                      paper_bgcolor="#1a1d27", height=350, margin=dict(l=10,r=10,t=10,b=40))
    st.plotly_chart(fig, use_container_width=True)


def render_speed_over_time(tracks_df: pd.DataFrame, max_tracks: int = 10) -> None:
    st.markdown('<p class="section-header">📈 Speed Over Time</p>', unsafe_allow_html=True)
    if "speed_smooth_kmh" not in tracks_df.columns or tracks_df.empty:
        st.info("No speed data.")
        return
    top = tracks_df["track_id"].value_counts().head(max_tracks).index.tolist()
    fig = px.line(
        tracks_df[tracks_df["track_id"].isin(top)],
        x="frame_idx", y="speed_smooth_kmh", color="track_id",
        labels={"frame_idx":"Frame","speed_smooth_kmh":"Speed (km/h)","track_id":"Track ID"},
        template="plotly_dark",
    )
    fig.update_layout(plot_bgcolor="#1a1d27", paper_bgcolor="#1a1d27",
                      height=320, margin=dict(l=10,r=10,t=10,b=40),
                      xaxis=dict(gridcolor="#2a2d3a"), yaxis=dict(gridcolor="#2a2d3a"))
    st.plotly_chart(fig, use_container_width=True)


def render_severity_bar(anomalies_df: pd.DataFrame) -> None:
    st.markdown('<p class="section-header">🎯 Avg Severity by Type</p>', unsafe_allow_html=True)
    if anomalies_df.empty or "severity" not in anomalies_df.columns:
        st.info("No severity data.")
        return
    sev = (anomalies_df.groupby("anomaly_type")["severity"]
           .mean().reset_index().sort_values("severity", ascending=True))
    fig = px.bar(sev, x="severity", y="anomaly_type", orientation="h",
                 color="anomaly_type", color_discrete_map=ANOMALY_COLORS,
                 template="plotly_dark")
    fig.update_layout(plot_bgcolor="#1a1d27", paper_bgcolor="#1a1d27",
                      height=280, showlegend=False, margin=dict(l=10,r=10,t=10,b=40))
    st.plotly_chart(fig, use_container_width=True)


def render_raw_tables(tracks_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> None:
    with st.expander("📋 Raw Tracking Data", expanded=False):
        st.dataframe(tracks_df.head(500), use_container_width=True, height=300)
        st.download_button("⬇ Download Tracks CSV",
                           data=tracks_df.to_csv(index=False).encode(),
                           file_name="tracks.csv", mime="text/csv")
    with st.expander("⚠️ Raw Anomaly Events", expanded=True):
        if not anomalies_df.empty:
            st.dataframe(anomalies_df.sort_values("frame_idx"), use_container_width=True, height=300)
            st.download_button("⬇ Download Anomalies CSV",
                               data=anomalies_df.to_csv(index=False).encode(),
                               file_name="anomalies.csv", mime="text/csv")
        else:
            st.success("✅ No anomalies detected.")


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline_in_browser(video_file) -> Optional[dict]:
    """
    Save uploaded video to a temp file, run the full pipeline, return summary.
    The sys.path fix at the top of this file ensures src.pipeline is importable.
    """
    try:
        from src.pipeline import run_pipeline   # safe now — sys.path fixed above
    except ImportError as e:
        st.error(f"Cannot import pipeline: {e}\nProject root detected: {_SEARCH}")
        return None

    suffix = Path(video_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_file.read())
        tmp_path = tmp.name

    try:
        with st.spinner("🔄 Running pipeline… this may take a few minutes."):
            summary = run_pipeline(input_video=tmp_path, skip_frames=1)
        return summary
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        return None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.markdown(
        "<h1 style='color:#f1f3f5;'>🚦 Urban Traffic Anomaly Detection</h1>"
        "<p style='color:#8b8fa8;margin-top:-12px;'>"
        "Dashcam Footage Analysis • YOLOv8 + DeepSORT + Isolation Forest</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    controls = render_sidebar()

    # ── Session state init ─────────────────────────────────────────────────────
    for key, default in [
        ("tracks_df",    pd.DataFrame()),
        ("anomalies_df", pd.DataFrame()),
        ("run_pipeline", False),
        ("load_csvs",    False),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Load CSVs on button click ─────────────────────────────────────────────
    if st.session_state.get("load_csvs"):
        st.session_state["load_csvs"] = False
        tp = controls.get("tracks_path", "")
        ap = controls.get("anomalies_path", "")
        # Support both absolute and project-relative paths
        for raw_path, key, loader in [
            (tp, "tracks_df",    load_tracks_csv),
            (ap, "anomalies_df", load_anomalies_csv),
        ]:
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.is_absolute():
                p = _SEARCH / p   # make relative to project root
            if p.exists():
                st.session_state[key] = loader(str(p))
                st.success(f"✅ Loaded: {p.name} ({len(st.session_state[key])} rows)")
            else:
                st.error(f"File not found: {p}")

    # ── Run pipeline on button click ──────────────────────────────────────────
    if st.session_state.get("run_pipeline") and controls.get("video_path"):
        st.session_state["run_pipeline"] = False
        summary = run_pipeline_in_browser(controls["video_path"])
        if summary:
            for path_key, df_key, loader in [
                ("csv_tracks",    "tracks_df",    load_tracks_csv),
                ("csv_anomalies", "anomalies_df", load_anomalies_csv),
            ]:
                p = Path(summary.get(path_key, ""))
                if p.exists():
                    st.session_state[df_key] = loader(str(p))

            # Cast every value to the right type before formatting
            n_frames    = int(summary.get("frames_processed",   summary.get("total_frames_processed", 0)))
            n_anomalies = int(summary.get("total_anomalies",    summary.get("total_anomaly_events",   0)))
            t_sec       = float(summary.get("processing_time_sec", 0))
            st.success(f"✅ Done! {n_frames} frames | {n_anomalies} anomalies | {t_sec:.1f}s")

    tracks_df    = st.session_state["tracks_df"].copy()
    anomalies_df = st.session_state["anomalies_df"].copy()

    # ── Apply sidebar filters ─────────────────────────────────────────────────
    if not anomalies_df.empty:
        sel_types = controls["selected_anomaly_types"]
        if sel_types and "anomaly_type" in anomalies_df.columns:
            anomalies_df = anomalies_df[anomalies_df["anomaly_type"].isin(sel_types)]
        if "severity" in anomalies_df.columns:
            # Cast to float — CSV loading can return strings
            anomalies_df["severity"] = pd.to_numeric(anomalies_df["severity"], errors="coerce").fillna(0.0)
            anomalies_df = anomalies_df[anomalies_df["severity"] >= controls["min_severity"]]

    if not tracks_df.empty and "class_name" in tracks_df.columns:
        sel_cls = controls["selected_classes"]
        if sel_cls:
            tracks_df = tracks_df[tracks_df["class_name"].isin(sel_cls)]

    # ── Empty state ────────────────────────────────────────────────────────────
    if tracks_df.empty and anomalies_df.empty:
        st.markdown("""
        <div style='text-align:center;padding:60px;color:#666;'>
            <h2>📂 No Data Loaded</h2>
            <p>Use the sidebar to load existing CSV results or upload a video to process.</p>
            <p style='font-size:0.85rem;color:#444;'>
                Quick start: click <b>Load CSV Files</b> in the sidebar —<br>
                the demo CSVs are pre-filled from the smoke test run.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Show quick-load helper
        with st.expander("🚀 Quick Start — generate demo data first", expanded=True):
            st.code("""# Run this in your terminal inside the project folder:
python scripts/run_demo.py

# Then click "Load CSV Files" in the sidebar.
# Default paths are already filled in.""", language="bash")
        return

    # ── Metrics ───────────────────────────────────────────────────────────────
    render_metrics(tracks_df, anomalies_df)
    st.divider()

    # ── Row 1 ──────────────────────────────────────────────────────────────────
    c1, c2 = st.columns([3, 1])
    with c1: render_anomaly_timeline(anomalies_df)
    with c2: render_anomaly_breakdown(anomalies_df)

    # ── Row 2 ──────────────────────────────────────────────────────────────────
    c3, c4 = st.columns([1, 2])
    with c3: render_speed_distribution(tracks_df)
    with c4: render_speed_over_time(tracks_df)

    # ── Row 3 ──────────────────────────────────────────────────────────────────
    c5, c6 = st.columns([2, 1])
    with c5: render_track_heatmap(tracks_df)
    with c6: render_severity_bar(anomalies_df)

    st.divider()
    render_raw_tables(tracks_df, anomalies_df)


if __name__ == "__main__":
    main()
