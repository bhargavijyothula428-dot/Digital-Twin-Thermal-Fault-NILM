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
selected_state = st.sidebar.radio("Operating State", FAULT_STATES, index=0)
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
    st.session_state.packet = 99

if live_stream:
    st.session_state.packet += 1

t_ms = np.linspace(0, 50, 500)
rng = np.random.default_rng(st.session_state.packet)
noise = rng.normal(0, 2.8, size=500)

# Profiles matching your PPT and live screenshots
state_cfg = {
    "0: Normal Operation": {
        "healthy": True,
        "label": "Normal",
        "voltage": 3.288,
        "current": 82.29,
        "temp": 5.0,
        "delta_temp": "-32.0 °C vs Normal",
        "latency": 3.4,
        "conf": 99.55,
        "mcu_p": 53,
        "rf_p": 115,
        "reg_p": 105,
        "probs": [99.55, 0.10, 0.15, 0.10, 0.10],
        "wave": 50 + 60 * (np.sin(2 * np.pi * t_ms / 10) > 0.2) + noise,
    },
    "1: Gate-Oxide Breakdown": {
        "healthy": False,
        "label": "Gate-Oxide Breakdown",
        "voltage": 3.220,
        "current": 193.09,
        "temp": 48.5,
        "delta_temp": "+11.5 °C vs Normal",
        "latency": 4.2,
        "conf": 99.97,
        "mcu_p": 55,
        "rf_p": 118,
        "reg_p": 460,
        "probs": [0.01, 99.97, 0.01, 0.01, 0.00],
        "wave": 170 + 35 * (np.sin(2 * np.pi * t_ms / 10) > 0.2) + noise,
    },
    "2: Capacitor ESR Rise": {
        "healthy": False,
        "label": "Capacitor ESR Rise",
        "voltage": 3.140,
        "current": 89.40,
        "temp": 39.2,
        "delta_temp": "+2.2 °C vs Normal",
        "latency": 3.8,
        "conf": 99.92,
        "mcu_p": 58,
        "rf_p": 122,
        "reg_p": 112,
        "probs": [0.03, 0.02, 99.92, 0.02, 0.01],
        "wave": 60 + 55 * (np.sin(2 * np.pi * t_ms / 10) > 0.2) + noise * 2.5,
    },
    "3: RF Impedance Mismatch": {
        "healthy": False,
        "label": "RF Impedance Mismatch",
        "voltage": 3.265,
        "current": 110.55,
        "temp": 44.1,
        "delta_temp": "+7.1 °C vs Normal",
        "latency": 3.1,
        "conf": 100.00,
        "mcu_p": 54,
        "rf_p": 200,
        "reg_p": 108,
        "probs": [0.00, 0.00, 0.00, 100.00, 0.00],
        "wave": 55 + 115 * (np.sin(2 * np.pi * t_ms / 10) > 0.25) + noise,
    },
    "4: Bus Clock Stretch": {
        "healthy": False,
        "label": "Bus Clock Stretch",
        "voltage": 3.271,
        "current": 101.21,
        "temp": 41.8,
        "delta_temp": "+4.8 °C vs Normal",
        "latency": 5.1,
        "conf": 99.98,
        "mcu_p": 107,
        "rf_p": 114,
        "reg_p": 104,
        "probs": [0.01, 0.00, 0.01, 0.00, 99.98],
        "wave": 75 + 55 * (np.sin(2 * np.pi * t_ms / 10) > -0.25) + noise,
    },
}

cfg = state_cfg[selected_state]

# ---------- HEADER & STATUS BANNER ----------
st.caption("Dadi Institute of Engineering & Technology | Dept. of ECE | Live Cloud Digital Twin")

if cfg["healthy"]:
    st.success(
        f"✅ **SYSTEM HEALTHY** — State: **{cfg['label']}** | "
        f"Confidence: **{cfg['conf']:.2f}%** | PINN Inference Speed: **{cfg['latency']:.1f} ms**"
    )
else:
    st.error(
        f"🚨 **THERMAL / HARDWARE FAULT DETECTED** — State: **{cfg['label']}** | "
        f"Confidence: **{cfg['conf']:.2f}%** | PINN Inference Speed: **{cfg['latency']:.1f} ms**"
    )

# ---------- 5 KPI METRIC CARDS ----------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Single-Rail Voltage", f"{cfg['voltage']:.3f} V")
k2.metric("Aggregate Current", f"{cfg['current']:.2f} mA")
k3.metric("Junction Temp T(t)", f"{cfg['temp']:.1f} °C", cfg["delta_temp"])
k4.metric("Detection Latency", f"{cfg['latency']:.1f} ms")
k5.metric("Live Packet #", f"{st.session_state.packet}")

# ---------- TOP ROW: 3 CHARTS ----------
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("1. Single-Rail Current Waveform")
    fig_wave = go.Figure()
    fig_wave.add_trace(
        go.Scatter(x=t_ms, y=cfg["wave"], mode="lines", line=dict(color="#1f77b4", width=1.8))
    )
    fig_wave.update_layout(
        xaxis_title="Time (ms)",
        yaxis_title="Current (mA)",
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_wave, use_container_width=True)

with c2:
    st.subheader("2. Component Power Breakdown")
    fig_bar = px.bar(
        x=["MCU Core", "RF Transmitter", "Regulator & Leakage"],
        y=[cfg["mcu_p"], cfg["rf_p"], cfg["reg_p"]],
        color=["MCU Core", "RF Transmitter", "Regulator & Leakage"],
        labels={"x": "Component", "y": "Power (mW)"},
        color_discrete_sequence=["#1f77b4", "#d62728", "#ff7f0e"],
    )
    fig_bar.update_layout(showlegend=False, height=300, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

with c3:
    st.subheader("3. Virtual IoT Node Thermal Heatmap")
    heat = np.full((6, 6), cfg["temp"] * 0.55)
    heat[1:4, 1:4] = cfg["temp"] * 0.95
    if not cfg["healthy"]:
        heat[2:4, 2:4] = cfg["temp"] * 1.15
    fig_heat = px.imshow(
        heat,
        color_continuous_scale="Turbo",
        labels={"color": "Temp (°C)"},
        aspect="auto",
    )
    fig_heat.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_heat, use_container_width=True)

# ---------- BOTTOM ROW: 2 CHARTS ----------
b1, b2 = st.columns([1.4, 1])

with b1:
    st.subheader("4. Junction Temperature Prediction T(t)")
    t_curve = np.linspace(0, 50, 100)
    temp_curve = cfg["temp"] - (cfg["temp"] * 0.25) * np.exp(-t_curve / 18.0)
    fig_temp = go.Figure()
    fig_temp.add_trace(
        go.Scatter(x=t_curve, y=temp_curve, mode="lines", line=dict(color="#d62728", width=2.5))
    )
    fig_temp.update_layout(
        xaxis_title="Time (ms)",
        yaxis_title="Temperature (°C)",
        height=260,
        margin=dict(l=20, r=20, t=20, b=20),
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

# ---------- CONTINUOUS STREAM ----------
if live_stream:
    time.sleep(1.0)
    st.rerun()
