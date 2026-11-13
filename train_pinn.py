import numpy as np
import pywt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Thermodynamic constants matching data_generator.py & abstract ODE
T_AMB = 25.0
C_TH = 0.015
R_TH = 35.0
DT = 1.0 / 10000.0  # 10 kHz time step

def extract_dwt_features(current_batch, voltage_batch):
    """Discrete Wavelet Transform (db4, level 4) sub-band feature extraction."""
    features = []
    for i_sig, v_sig in zip(current_batch, voltage_batch):
        coeffs_i = pywt.wavedec(i_sig, 'db4', level=4)
        coeffs_v = pywt.wavedec(v_sig, 'db4', level=4)
        
        feat_vec = []
        for c in coeffs_i:
            feat_vec.extend([
                np.mean(c**2),                # Sub-band energy
                np.sqrt(np.mean(c**2)),       # RMS
                np.max(c) - np.min(c),        # Peak-to-peak transient amplitude
                np.std(c)                     # Spectral spread
            ])
        for c in coeffs_v:
            feat_vec.extend([
                np.mean(c**2),
                np.max(c) - np.min(c)
            ])
        p_inst = i_sig * v_sig
        feat_vec.extend([
            np.mean(i_sig), np.max(i_sig), np.std(i_sig),
            np.mean(v_sig), np.min(v_sig), np.mean(p_inst)
        ])
        features.append(feat_vec)
    return np.array(features, dtype=np.float32)

class ThermalPINN(nn.Module):
    """Multi-head Physics-Informed Neural Network for Fault, Temp & Power."""
    def __init__(self, in_dim, seq_len=500, num_classes=5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )
        self.fault_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
        self.temp_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, seq_len)
        )
        self.power_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        h = self.backbone(x)
        return self.fault_head(h), self.temp_head(h), self.power_head(h)

def physics_informed_loss(pred_logits, true_labels, pred_temp, true_temp, pred_power, true_power, p_loss):
    ce_loss = nn.CrossEntropyLoss()(pred_logits, true_labels)
    temp_data_loss = nn.MSELoss()(pred_temp, true_temp)
    power_loss = nn.MSELoss()(pred_power, true_power)

    # Governing Heat-Transfer ODE Residual:
    # P_loss(t) = C_th * (dT/dt) + (T(t) - T_amb) / R_th
    dT_dt = (pred_temp[:, 1:] - pred_temp[:, :-1]) / DT
    rhs_physics = C_TH * dT_dt + (pred_temp[:, :-1] - T_AMB) / R_TH
    ode_residual = nn.MSELoss()(rhs_physics, p_loss[:, :-1])

    total_loss = ce_loss + 0.05 * temp_data_loss + 5.0 * power_loss + 0.5 * ode_residual
    return total_loss, ode_residual.item()

def train():
    print("Loading 10 kHz dataset...")
    data = np.load("iot_transient_data.npz")
    X_curr, X_volt = data["current"], data["voltage"]
    P_loss, Temp = data["p_loss"], data["temperature"]
    P_comp, Labels = data["p_components"], data["labels"]

    print("Extracting Discrete Wavelet Transform (DWT db4) sub-band features...")
    X_feat = extract_dwt_features(X_curr, X_volt)

    feat_mean = X_feat.mean(axis=0, keepdims=True)
    feat_std = X_feat.std(axis=0, keepdims=True) + 1e-6
    X_norm = (X_feat - feat_mean) / feat_std

    idx_train, idx_val = train_test_split(np.arange(len(Labels)), test_size=0.2, random_state=42, stratify=Labels)

    train_ds = TensorDataset(
        torch.tensor(X_norm[idx_train]),
        torch.tensor(Labels[idx_train]),
        torch.tensor(Temp[idx_train]),
        torch.tensor(P_comp[idx_train]),
        torch.tensor(P_loss[idx_train])
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = ThermalPINN(in_dim=X_norm.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    print("Training Physics-Informed Neural Network (PINN)...")
    for epoch in range(1, 61):
        model.train()
        total_ode = 0.0
        for bx, by, bt, bp_comp, bp_loss in train_loader:
            optimizer.zero_grad()
            logits, p_temp, p_pow = model(bx)
            loss, ode_res = physics_informed_loss(logits, by, p_temp, bt, p_pow, bp_comp, bp_loss)
            loss.backward()
            optimizer.step()
            total_ode += ode_res

        if epoch % 15 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                v_logits, v_temp, _ = model(torch.tensor(X_norm[idx_val]))
                preds = v_logits.argmax(dim=1).numpy()
                acc = accuracy_score(Labels[idx_val], preds) * 100
                temp_mae = torch.mean(torch.abs(v_temp - torch.tensor(Temp[idx_val]))).item()
            print(f"Epoch {epoch:02d}/60 | Val Accuracy: {acc:.2f}% | Temp MAE: {temp_mae:.3f} C | Physics ODE Residual: {total_ode/len(train_loader):.5f}")

    model.eval()
    with torch.no_grad():
        v_logits, v_temp, _ = model(torch.tensor(X_norm[idx_val]))
        preds = v_logits.argmax(dim=1).numpy()
        final_acc = accuracy_score(Labels[idx_val], preds) * 100

    print("\n--- Final Validation Classification Report ---")
    names = ["Normal", "Gate-Oxide Breakdown", "Capacitor ESR Rise", "RF Impedance Mismatch", "Bus Clock Stretch"]
    print(classification_report(Labels[idx_val], preds, target_names=names, digits=4))

    torch.save({
        "model_state": model.state_dict(),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "in_dim": X_norm.shape[1]
    }, "pinn_digital_twin.pth")
    print(f"Saved trained PINN weights to 'pinn_digital_twin.pth' (Final Accuracy: {final_acc:.2f}%)")

if __name__ == "__main__":
    train()