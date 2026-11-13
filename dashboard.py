import time
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from data_generator import simulate_iot_window, FAULT_NAMES
from train_pinn import extract_dwt_features, ThermalPINN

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

@st.cache_resource
def load_pinn_model():
    checkpoint = torch.load("pinn_digital_twin.pth", map_location="cpu", weights_only=False)
    model = ThermalPINN(in_dim=checkpoint["in_dim"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["feat_mean"], checkpoint["feat_std"]

model, feat_mean, feat_std = load_pinn_model()

if "packet_id" not in st.session_state:
    st.session_state.packet_id = 0
if "active_fault" not in st.session_state:
    st.session_state.active_fault = 0

st.title("⚡ Digital-Twin-Driven Non-Intrusive Energy Disaggregation & Thermal Fault Prediction")
st.caption("Dadi Institute of Engineering & Technology | Dept. of ECE | Live Cloud Digital Twin")

with st.sidebar:
    st.header("🎛️ IoT Node Fault Simulator")
    st.write("Select a condition below to test live PINN fault detection:")
    selected_label = st.radio("Operating State", list(FAULT_OPTIONS.keys()))
    st.session_state.active_fault = FAULT_OPTIONS[selected_label]

    live_stream = st.toggle("Live 10 kHz Continuous Stream", value=True)

    st.divider()
    st.markdown("**Governing Thermal Equation:**")
    st.latex(r"P_{\text{loss}}(t) = C_{\text{th}}\frac{dT}{dt} + \frac{T(t) - T_{\text{amb}}}{R_{\text{th}}}")
    st.markdown("**Project Batch:**\n- J. Bhargavi (23U41A0428)\n- R. Komal Pavan (23U41A0449)\n- P. Gopi (23U41A0445)\n- R. Vijay (23U41A0485)")

# Run 10 kHz simulation + DWT + PINN inference live
t0 = time.perf_counter()
st.session_state.packet_id += 1
i_tot, v_rl, p_ls, true_temp, true_comp = simulate_iot_window(
    st.session_state.active_fault, seed=st.session_state.packet_id + 1000
)

feats = extract_dwt_features(i_tot[None, :], v_rl[None, :])
feats_norm = (feats - feat_mean) / feat_std
with torch.no_grad():
    logits, pred_temp, pred_pow = model(torch.tensor(feats_norm, dtype=torch.float32))
    probs = torch.softmax(logits, dim=1).numpy()[0]
    pred_class = int(np.argmax(probs))
    t_curve = pred_temp.numpy()[0]
    p_comp = np.maximum(pred_pow.numpy()[0], 0.0) * 1000.0

latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
pred_fault = FAULT_NAMES[pred_class]
confidence = round(float(probs[pred_class]) * 100.0, 2)
junction_temp = round(float(np.mean(t_curve)), 2)
peak_temp = round(float(np.max(t_curve)), 2)

if pred_class == 0:
    st.success(f"✅ SYSTEM HEALTHY — State: **{pred_fault}** | Confidence: **{confidence}%** | PINN Inference Speed: **{latency_ms} ms**")
else:
    st.error(f"🚨 THERMAL / HARDWARE FAULT DETECTED: **{pred_fault}** | Confidence: **{confidence}%** | Peak Temp: **{peak_temp} °C**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Single-Rail Voltage", f"{round(float(np.mean(v_rl)), 3)} V")
k2.metric("Aggregate Current", f"{round(float(np.mean(i_tot) * 1000.0), 2)} mA")
k3.metric("Junction Temp T(t)", f"{junction_temp} °C", delta=f"{round(junction_temp - 37.0, 1)} °C vs Normal", delta_color="inverse")
k4.metric("Detection Latency", f"{latency_ms} ms")
k5.metric("Live Packet #", f"{st.session_state.packet_id}")

col_left, col_mid, col_right = st.columns([1.2, 1.1, 1.1])

with col_left:
    st.subheader("1. Single-Rail Current Waveform")
    wave_ma = i_tot[::5] * 1000.0
    t_axis = np.linspace(0, 50, len(wave_ma))
    fig_curr = go.Figure()
    fig_curr.add_trace(go.Scatter(x=t_axis, y=wave_ma, mode="lines", line=dict(color="#00CC96", width=2)))
    fig_curr.update_layout(xaxis_title="Time (ms)", yaxis_title="Current (mA)", height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_curr, width="stretch")

with col_mid:
    st.subheader("2. Component Power Breakdown")
    p_dict = {
        "MCU Core": round(float(p_comp[0]), 2),
        "RF Transmitter": round(float(p_comp[1]), 2),
        "Regulator & Leakage": round(float(p_comp[2]), 2)
    }
    fig_bar = px.bar(
        x=list(p_dict.keys()),
        y=list(p_dict.values()),
        color=list(p_dict.keys()),
        labels={"x": "Component", "y": "Power (mW)"},
        color_discrete_sequence=["#636EFA", "#EF553B", "#FFA15A"]
    )
    fig_bar.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_bar, width="stretch")

with col_right:
    st.subheader("3. Virtual IoT Node Thermal Heatmap")
    p_mcu, p_rf, p_reg = p_dict["MCU Core"], p_dict["RF Transmitter"], p_dict["Regulator & Leakage"]
    grid = np.array([
        [27.0, 29.0, 28.5, 27.0],
        [29.5, junction_temp * (0.95 + 0.0005 * p_mcu), junction_temp * (0.98 + 0.0006 * p_rf), 30.0],
        [28.5, junction_temp * (0.92 + 0.0008 * p_reg), junction_temp, 29.0],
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
    st.plotly_chart(fig_heat, width="stretch")

b_left, b_right = st.columns([1.4, 1])
with b_left:
    st.subheader("4. Junction Temperature Prediction T(t)")
    fig_temp = go.Figure()
    fig_temp.add_trace(go.Scatter(x=t_axis, y=t_curve[::5], mode="lines", line=dict(color="#FF4B4B", width=3)))
    fig_temp.update_layout(xaxis_title="Time (ms)", yaxis_title="Temperature (°C)", height=260, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_temp, width="stretch")

with b_right:
    st.subheader("5. Fault Prediction Confidence")
    probs_df = pd.DataFrame({
        "Condition": [FAULT_NAMES[k] for k in range(5)],
        "Probability (%)": [round(float(probs[k]) * 100.0, 1) for k in range(5)]
    })
    st.dataframe(probs_df, hide_index=True, width="stretch")

if live_stream:
    time.sleep(0.6)
    st.rerun()
