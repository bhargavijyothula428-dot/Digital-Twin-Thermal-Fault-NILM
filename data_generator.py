import numpy as np
from scipy.signal import square

# Simulation Parameters (Matches Abstract: 10 kHz transient sampling)
FS = 10000          # 10 kHz sampling rate
WINDOW_SEC = 0.05   # 50 ms window per sample (500 time steps)
N_SAMPLES_PER_CLASS = 400  # 2,000 total labeled transient windows
T_AMB = 25.0        # Ambient temperature (°C)
C_TH = 0.015        # Thermal capacitance (J/°C) for compact IoT IC package
R_TH = 35.0         # Thermal resistance (°C/W)

FAULT_NAMES = {
    0: "Normal",
    1: "Gate-Oxide Breakdown",
    2: "Capacitor ESR Rise",
    3: "RF Impedance Mismatch",
    4: "Bus Clock Stretch"
}

def simulate_iot_window(fault_id, seed=None):
    rng = np.random.default_rng(seed)
    n_steps = int(FS * WINDOW_SEC)
    t = np.linspace(0, WINDOW_SEC, n_steps, endpoint=False)
    dt = 1.0 / FS

    # Base supply voltage (3.3V nominal rail)
    v_nom = 3.3

    # 1. MCU Core Current (Clocked digital switching ~ 400 Hz task bursts + 2.5 kHz bus clock)
    mcu_duty = 0.35 if fault_id != 4 else rng.uniform(0.60, 0.80)  # Fault 4: Bus Clock Stretch
    mcu_freq = 400.0 if fault_id != 4 else rng.uniform(260.0, 320.0)
    i_mcu = 0.045 * (0.5 * (square(2 * np.pi * mcu_freq * t, duty=mcu_duty) + 1.0))
    i_mcu += 0.012 * np.sin(2 * np.pi * 2500 * t) * (i_mcu > 0.01)

    # 2. RF Transmitter Current (High-frequency packet bursts at 120 Hz carrier envelope)
    rf_envelope = (np.sin(2 * np.pi * 120 * t) > 0.3).astype(float)
    if fault_id == 3:  # Fault 3: RF Impedance Mismatch
        vswr_factor = rng.uniform(1.45, 1.85)
        i_rf = vswr_factor * 0.085 * rf_envelope * (1.0 + 0.35 * np.sin(2 * np.pi * 3800 * t))
    else:
        i_rf = 0.085 * rf_envelope * (1.0 + 0.08 * np.sin(2 * np.pi * 3800 * t))

    # 3. Voltage Regulator & Decoupling Capacitor Ripple (1.8 kHz switching ripple)
    esr = 0.15 if fault_id != 2 else rng.uniform(1.2, 2.2)  # Fault 2: Capacitor ESR Rise
    i_reg_ripple = 0.025 * np.sin(2 * np.pi * 1800 * t)
    i_reg = 0.030 + i_reg_ripple * (1.0 + (esr * 1.8 if fault_id == 2 else 0.0))

    # 4. Gate-Oxide Leakage Component (Fault 1)
    if fault_id == 1:
        leakage_base = rng.uniform(0.06, 0.11)
        i_leak = leakage_base * np.exp(8.0 * t) + 0.015 * rng.normal(0, 1, n_steps)
    else:
        i_leak = 0.002 + 0.002 * rng.normal(0, 1, n_steps)

    # Single-Rail Aggregate Current & Rail Voltage
    i_total = np.clip(i_mcu + i_rf + i_reg + i_leak + rng.normal(0, 0.0015, n_steps), 0.005, None)
    v_rail = v_nom - (i_total * esr) + rng.normal(0, 0.003, n_steps)

    # Instantaneous Dissipated Power P_loss(t) = V(t) * I_total(t)
    thermal_efficiency_loss = 0.55 if fault_id not in [1, 3] else 0.82
    p_loss = v_rail * i_total * thermal_efficiency_loss

    # Solve Governing Thermal ODE: C_th * dT/dt = P_loss(t) - (T(t) - T_amb) / R_th
    temp = np.zeros(n_steps)
    init_offsets = {0: 12.0, 1: 28.0, 2: 19.0, 3: 24.0, 4: 17.0}
    temp[0] = T_AMB + init_offsets[fault_id] + rng.uniform(-1.5, 1.5)

    for k in range(1, n_steps):
        dT_dt = (p_loss[k - 1] - (temp[k - 1] - T_AMB) / R_TH) / C_TH
        temp[k] = temp[k - 1] + dT_dt * dt

    # Component power ground truth for disaggregation validation
    p_components = np.array([
        np.mean(v_rail * i_mcu),
        np.mean(v_rail * i_rf),
        np.mean(v_rail * (i_reg + i_leak))
    ])

    return i_total, v_rail, p_loss, temp, p_components

def build_dataset():
    X_curr, X_volt, P_loss_all, T_all, P_comp_all, Y_all = [], [], [], [], [], []
    print("Generating 10 kHz IoT transient waveforms across 5 health states...")

    for fault_id in range(5):
        for idx in range(N_SAMPLES_PER_CLASS):
            i_tot, v_rl, p_ls, tmp, p_cmp = simulate_iot_window(fault_id, seed=fault_id * 10000 + idx)
            X_curr.append(i_tot)
            X_volt.append(v_rl)
            P_loss_all.append(p_ls)
            T_all.append(tmp)
            P_comp_all.append(p_cmp)
            Y_all.append(fault_id)

    np.savez_compressed(
        "iot_transient_data.npz",
        current=np.array(X_curr, dtype=np.float32),
        voltage=np.array(X_volt, dtype=np.float32),
        p_loss=np.array(P_loss_all, dtype=np.float32),
        temperature=np.array(T_all, dtype=np.float32),
        p_components=np.array(P_comp_all, dtype=np.float32),
        labels=np.array(Y_all, dtype=np.int64)
    )
    print("Saved 'iot_transient_data.npz' successfully! Shape:", np.array(X_curr).shape)

if __name__ == "__main__":
    build_dataset()