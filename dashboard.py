import time
import zmq
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="IoT Thermal Digital Twin | NILM + PINN",
    page_icon="⚡",
    layout="wide"
)

FAULT_OPTIONS = {
    "0: Normal Operation": 0,
    "1: Gate-Oxide Breakdown": 1,
    "2: Capacitor ESR Rise": 2,
    "3: RF Impedance Mismatch": 3,
    "4: Bus Clock Stretch": 4
}

if "zmq_ctx" not in st.session_state:
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect("tcp://127.0.0.1:5555")
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.setsockopt(zmq.CONFLATE, 1)

    ctrl = ctx.socket(zmq.PUB)
    ctrl.connect("tcp://127.0.0.1:5556")

    st.session_state.zmq_ctx = ctx
    st.session_state.sub = sub
    st.session_state.ctrl = ctrl

st.title("⚡ Digital-Twin-Driven Non-Intrusive Energy Disaggregation & Thermal Fault Prediction")
st.caption("Dadi Institute of Engineering & Technology | Dept. of ECE | Live Software Digital Twin")

with st.sidebar:
    st.header("🎛️ IoT Node Fault Simulator")
    st.write("Select a condition below to test live fault detection:")
    selected_label = st.radio("Operating State", list(FAULT_OPTIONS.keys()))
    selected_id = FAULT_OPTIONS[selected_label]
    if st.button("Apply State to IoT Node", type="primary", use_container_width=True):
        st.session_state.ctrl.send_json({"fault_id": selected_id})
        st.success(f"Applied: {selected_label}")

    st.divider()
    st.markdown("**Governing Thermal Equation:**")
    st.latex(r"P_{\text{loss}}(t) = C_{\text{th}}\frac{dT}{dt} + \frac{T(t) - T_{\text{amb}}}{R_{\text{th}}}")

try:
    pkt = st.session_state.sub.recv_json(flags=zmq.NOBLOCK)
except zmq.Again:
    st.warning("Waiting for live data... Make sure `python stream_publisher.py` is running in your first Command Prompt window!")
    time.sleep(0.5)
    st.rerun()

if pkt["pred_class_id"] == 0:
    st.success(f"✅ SYSTEM HEALTHY — State: **{pkt['pred_fault']}** | Confidence: **{pkt['confidence']}%** | Inference Speed: **{pkt['latency_ms']} ms**")
else:
    st.error(f"🚨 THERMAL / HARDWARE FAULT DETECTED: **{pkt['pred_fault']}** | Confidence: **{pkt['confidence']}%** | Peak Temp: **{pkt['peak_temp_c']} °C**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Single-Rail Voltage", f"{pkt['rail_voltage_v']} V")
k2.metric("Aggregate Current", f"{pkt['rail_current_ma']} mA")
k3.metric("Junction Temp T(t)", f"{pkt['junction_temp_c']} °C", delta=f"{round(pkt['junction_temp_c'] - 37.0, 1)} °C vs Normal", delta_color="inverse")
k4.metric("Detection Latency", f"{pkt['latency_ms']} ms")
k5.metric("Live Packet #", f"{pkt['packet_id']}")

col_left, col_mid, col_right = st.columns([1.2, 1.1, 1.1])

with col_left:
    st.subheader("1. Single-Rail Current Waveform")
    t_axis = np.linspace(0, 50, len(pkt["current_wave_ma"]))
    fig_curr = go.Figure()
    fig_curr.add_trace(go.Scatter(x=t_axis, y=pkt["current_wave_ma"], mode="lines", line=dict(color="#00CC96", width=2)))
    fig_curr.update_layout(xaxis_title="Time (ms)", yaxis_title="Current (mA)", height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_curr, use_container_width=True)

with col_mid:
    st.subheader("2. Component Power Breakdown")
    p_dict = pkt["power_breakdown_mw"]
    fig_bar = px.bar(
        x=list(p_dict.keys()),
        y=list(p_dict.values()),
        color=list(p_dict.keys()),
        labels={"x": "Component", "y": "Power (mW)"},
        color_discrete_sequence=["#636EFA", "#EF553B", "#FFA15A"]
    )
    fig_bar.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right:
    st.subheader("3. Virtual IoT Node Thermal Heatmap")
    t_j = pkt["junction_temp_c"]
    p_mcu, p_rf, p_reg = p_dict["MCU Core"], p_dict["RF Transmitter"], p_dict["Regulator & Leakage"]
    grid = np.array([
        [27.0, 29.0, 28.5, 27.0],
        [29.5, t_j * (0.95 + 0.0005 * p_mcu), t_j * (0.98 + 0.0006 * p_rf), 30.0],
        [28.5, t_j * (0.92 + 0.0008 * p_reg), t_j, 29.0],
        [26.5, 28.0, 27.5, 26.0]
    ])
    fig_heat = px.imshow(
        grid,
        zmin=25, zmax=65,
        color_continuous_scale="Turbo",
        labels=dict(color="Temp (°C)"),
        x=["Edge L", "MCU Zone", "RF / LDO", "Edge R"],
        y=["Top", "Core N", "Core S", "Bottom"]
    )
    fig_heat.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)

b_left, b_right = st.columns([1.4, 1])
with b_left:
    st.subheader("4. Junction Temperature Prediction T(t)")
    fig_temp = go.Figure()
    fig_temp.add_trace(go.Scatter(x=t_axis, y=pkt["temp_wave_c"], mode="lines", line=dict(color="#FF4B4B", width=3)))
    fig_temp.update_layout(xaxis_title="Time (ms)", yaxis_title="Temperature (°C)", height=260, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_temp, use_container_width=True)

with b_right:
    st.subheader("5. Fault Prediction Confidence")
    probs_df = pd.DataFrame({
        "Condition": list(pkt["all_probs"].keys()),
        "Probability (%)": list(pkt["all_probs"].values())
    })
    st.dataframe(probs_df, hide_index=True, use_container_width=True)

time.sleep(0.35)
st.rerun()