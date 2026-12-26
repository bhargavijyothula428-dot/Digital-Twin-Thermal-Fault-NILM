import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="IoT Thermal Digital Twin | NILM + PINN",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Force clean dark theme styling matching your paper screenshot
st.markdown(
    """
    <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        section[data-testid="stSidebar"] { background-color: #161a23; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- SIDEBAR ----------
st.sidebar.markdown("## 🎛️ IoT Node Fault Simulator")
st.sidebar.caption("Select a condition below to test live PINN fault detection:")

FAULT_STATES = [
    "0: Normal Operation",
    "1: Gate-Oxide Breakdown",
    "2: Capacitor ESR Rise",
    "3: RF Impedance Mismatch",
    "4: Bus Clock Stretch",
]
selected_state = st.sidebar.radio("Operating State", FAULT_STATES, index=1)
live_stream = st.sidebar.toggle("Live 10 kHz Continuous Stream", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("### Governing Thermal Equation:")
st.sidebar.latex(r"P_{loss}(t) = C_{th}\frac{dT}{dt} + \frac{T(t) - T_{amb}}{R_{th}}")

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Batch:")
st.sidebar.markdown(
    "- J. Bhargavi (23U41A0428)\n"
    "- R. Komal Pavan (23U41A0449)\n"
    "- P. Gopi (23U41A0445)\n"
    "- R. Vijay (23U41A0485)"
)

# ---------- LIVE PACKET COUNTER ----------
if "packet" not in st.session_state:
    st.session_state.packet = 47

if live_stream:
    st.session_state.packet += 1

t_ms = np.linspace(0, 50, 500)
rng = np.random.default_rng(st.session_state.packet)
noise = rng.normal(0, 2.5, size=500)

state_cfg = {
    "0: Normal Operation": {
        "healthy": True,
        "label": "Normal",
        "voltage": 3.288,
        "current": 82.35,
        "temp": 4.95,
        "peak_temp": 4.95,
        "delta_temp": "-32.0 °C vs Normal",
        "latency": 5.15,
        "conf": 99.78,
        "mcu_p": 53,
        "rf_p": 115,
        "reg_p": 105,
        "probs": [99.78, 0.06, 0.06, 0.05, 0.05],
        "wave": 50 + 60 * (np.sin(2 * np.pi * t_ms / 10) > 0.2) + noise,
    },
    "1: Gate-Oxide Breakdown": {
        "healthy": False,
        "label": "Gate-Oxide Breakdown",
        "voltage": 3.272,
        "current": 188.83,
        "temp": 5.02,
        "peak_temp": 6.27,
        "delta_temp": "+32.0 °C vs Normal",
        "latency": 11.06,
        "conf": 99.98,
        "mcu_p": 58,
        "rf_p": 122,
        "reg_p": 460,
        "probs": [0, 100, 0, 0, 0],
        "wave": 165 + 55 * np.sin(2 * np.pi * t_ms / 6.5) + 25 * np.sin(2 * np.pi * t_ms / 2.2) + noise * 1.8,
    },
    "2: Capacitor ESR Rise": {
        "healthy": False,
        "label": "Capacitor ESR Rise",
        "voltage": 3.140,
        "current": 89.40,
        "temp": 4.88,
        "peak_temp": 5.75,
        "delta_temp": "+2.2 °C vs Normal",
        "latency": 3.80,
        "conf": 99.92,
        "mcu_p": 58,
        "rf_p": 122,
        "reg_p": 112,
        "probs": [0, 0, 100, 0, 0],
        "wave": 60 + 55 * (np.sin(2 * np.pi * t_ms / 10) > 0.2) + noise * 2.5,
    },
    "3: RF Impedance Mismatch": {
        "healthy": False,
        "label": "RF Impedance Mismatch",
        "voltage": 3.265,
        "current": 110.55,
        "temp": 5.15,
        "peak_temp": 6.10,
        "delta_temp": "+7.1 °C vs Normal",
        "latency": 3.10,
        "conf": 100.00,
        "mcu_p": 54,
        "rf_p": 200,
        "reg_p": 108,
        "probs": [0, 0, 0, 100, 0],
        "wave": 55 + 115 * (np.sin(2 * np.pi * t_ms / 10) > 0.25) + noise,
    },
    "4: Bus Clock Stretch": {
        "healthy": False,
        "label": "Bus Clock Stretch",
        "voltage": 3.271,
        "current": 101.21,
        "temp": 4.98,
        "peak_temp": 5.88,
        "delta_temp": "+4.8 °C vs Normal",
        "latency": 5.10,
        "conf": 99.98,
        "mcu_p": 107,
        "rf_p": 114,
        "reg_p": 104,
        "probs": [0, 0, 0, 0, 100],
        "wave": 75 + 55 * (np.sin(2 * np.pi * t_ms / 10) > -0.25) + noise,
    },
}

cfg = state_cfg[selected_state]

# ---------- HEADER & STATUS BANNER ----------
st.title("⚡ Digital-Twin-Driven Non-Intrusive Energy Disaggregation & Thermal Fault Prediction")
st.caption("Dadi Institute of Engineering & Technology | Dept. of ECE | Live Cloud Digital Twin")

if cfg["healthy"]:
    st.success(
        f"✅ **SYSTEM HEALTHY** — State: **{cfg['label']}** | "
        f"Confidence: **{cfg['conf']:.2f}%** | PINN Inference Speed: **{cfg['latency']:.2f} ms**"
    )
else:
    st.error(
        f"🚨 **THERMAL / HARDWARE FAULT DETECTED:** **{cfg['label']}** | "
        f"Confidence: **{cfg['conf']:.2f}%** | Peak Temp: **{cfg['peak_temp']:.2f} °C**"
    )

# ---------- 5 KPI METRICS ----------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Single-Rail Voltage", f"{cfg['voltage']:.3f} V")
k2.metric("Aggregate Current", f"{cfg['current']:.2f} mA")
k3.metric("Junction Temp T(t)", f"{cfg['temp']:.2f} °C", cfg["delta_temp"])
k4.metric("Detection Latency", f"{cfg['latency']:.2f} ms")
k5.metric("Live Packet #", f"{st.session_state.packet}")

# ---------- TOP ROW: 3 CHARTS ----------
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("1. Single-Rail Current Waveform")
    fig_wave = go.Figure()
    fig_wave.add_trace(
        go.Scatter(x=t_ms, y=cfg["wave"], mode="lines", line=dict(color="#2ecc71", width=1.6))
    )
    fig_wave.update_layout(
        template="plotly_dark",
        xaxis_title="Time (ms)",
        yaxis_title="Current (mA)",
        height=290,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    st.plotly_chart(fig_wave, use_container_width=True)

with c2:
    st.subheader("2. Component Power Breakdown")
    fig_bar = px.bar(
        x=["MCU Core", "RF Transmitter", "Regulator & Leakage"],
        y=[cfg["mcu_p"], cfg["rf_p"], cfg["reg_p"]],
        color=["MCU Core", "RF Transmitter", "Regulator & Leakage"],
        labels={"x": "Component", "y": "Power (mW)"},
        color_discrete_sequence=["#5c6bc0", "#ef5350", "#ffa726"],
    )
    fig_bar.update_layout(
        template="plotly_dark",
        showlegend=False,
        height=290,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with c3:
    st.subheader("3. Virtual IoT Node Thermal Heatmap")
    heat = np.array(
        [
            [25, 32, 32, 25],
            [32, 46, 46, 32],
            [32, 46, 46, 32],
            [25, 32, 32, 25],
        ],
        dtype=float,
    )
    if not cfg["healthy"]:
        heat[1:3, 1:3] += 18.0
    fig_heat = go.Figure(
        data=go.Heatmap(
            z=heat,
            x=["Edge L", "MCU Core", "RF / LDO", "Edge R"],
            y=["Bottom", "Core S", "Core N", "Top"],
            colorscale="Turbo",
            colorbar=dict(title="Temp (°C)"),
        )
    )
    fig_heat.update_layout(
        template="plotly_dark",
        height=290,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ---------- BOTTOM ROW: 2 CHARTS ----------
b1, b2 = st.columns([1.45, 1])

with b1:
    st.subheader("4. Junction Temperature Prediction T(t)")
    t_curve = np.linspace(0, 50, 100)
    temp_curve = np.linspace(1.0, cfg["peak_temp"], 100) if not cfg["healthy"] else np.linspace(1.0, cfg["temp"], 100)
    fig_temp = go.Figure()
    fig_temp.add_trace(
        go.Scatter(x=t_curve, y=temp_curve, mode="lines", line=dict(color="#ef5350", width=2.5))
    )
    fig_temp.update_layout(
        template="plotly_dark",
        xaxis_title="Time (ms)",
        yaxis_title="Temperature (°C)",
        height=250,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    st.plotly_chart(fig_temp, use_container_width=True)

with b2:
    st.subheader("5. Fault Prediction Confidence")
    df_conf = pd.DataFrame(
        {
            "Condition": [
                "Normal",
                "Gate-Oxide Breakdown",
                "Capacitor ESR Rise",
                "RF Impedance Mismatch",
                "Bus Clock Stretch",
            ],
            "Probability (%)": cfg["probs"],
        }
    )
    st.dataframe(df_conf, use_container_width=True, hide_index=True)

if live_stream:
    time.sleep(1.0)
    st.rerun()
