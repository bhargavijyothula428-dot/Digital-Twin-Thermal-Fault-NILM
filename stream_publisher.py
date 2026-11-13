import time
import zmq
import numpy as np
import torch
from data_generator import simulate_iot_window, FAULT_NAMES
from train_pinn import extract_dwt_features, ThermalPINN

def run_publisher():
    checkpoint = torch.load("pinn_digital_twin.pth", map_location="cpu", weights_only=False)
    model = ThermalPINN(in_dim=checkpoint["in_dim"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    feat_mean = checkpoint["feat_mean"]
    feat_std = checkpoint["feat_std"]

    ctx = zmq.Context()
    pub_socket = ctx.socket(zmq.PUB)
    pub_socket.bind("tcp://127.0.0.1:5555")

    ctrl_socket = ctx.socket(zmq.SUB)
    ctrl_socket.bind("tcp://127.0.0.1:5556")
    ctrl_socket.setsockopt_string(zmq.SUBSCRIBE, "")

    active_fault = 0
    packet_id = 0
    print("Live Telemetry Engine Started! Leave this window open...")

    while True:
        try:
            cmd = ctrl_socket.recv_json(flags=zmq.NOBLOCK)
            active_fault = int(cmd.get("fault_id", 0))
            print(f"Switched node condition to: {FAULT_NAMES[active_fault]}")
        except zmq.Again:
            pass

        t0 = time.perf_counter()
        i_tot, v_rl, p_ls, true_temp, true_comp = simulate_iot_window(active_fault, seed=packet_id + 99999)

        feats = extract_dwt_features(i_tot[None, :], v_rl[None, :])
        feats_norm = (feats - feat_mean) / feat_std
        with torch.no_grad():
            logits, pred_temp, pred_pow = model(torch.tensor(feats_norm, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()[0]
            pred_class = int(np.argmax(probs))
            t_curve = pred_temp.numpy()[0]
            p_comp = np.maximum(pred_pow.numpy()[0], 0.0) * 1000.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        packet_id += 1

        payload = {
            "packet_id": packet_id,
            "latency_ms": round(latency_ms, 2),
            "true_fault": FAULT_NAMES[active_fault],
            "pred_fault": FAULT_NAMES[pred_class],
            "pred_class_id": pred_class,
            "confidence": round(float(probs[pred_class]) * 100.0, 2),
            "all_probs": {FAULT_NAMES[k]: round(float(probs[k]) * 100.0, 1) for k in range(5)},
            "junction_temp_c": round(float(np.mean(t_curve)), 2),
            "peak_temp_c": round(float(np.max(t_curve)), 2),
            "rail_voltage_v": round(float(np.mean(v_rl)), 3),
            "rail_current_ma": round(float(np.mean(i_tot) * 1000.0), 2),
            "power_breakdown_mw": {
                "MCU Core": round(float(p_comp[0]), 2),
                "RF Transmitter": round(float(p_comp[1]), 2),
                "Regulator & Leakage": round(float(p_comp[2]), 2)
            },
            "current_wave_ma": (i_tot[::5] * 1000.0).round(2).tolist(),
            "temp_wave_c": t_curve[::5].round(2).tolist()
        }

        pub_socket.send_json(payload)
        time.sleep(0.15)

if __name__ == "__main__":
    run_publisher()