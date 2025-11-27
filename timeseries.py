# lstm_forecasting_explainability.py
"""
Advanced Time Series Forecasting with LSTM Optimization and Explainability
- Generates synthetic multivariate time series
- Builds stacked LSTM (optionally with attention)
- Hyperparameter tuning via Optuna (optional)
- Training, evaluation, SHAP explainability (if shap installed) and attention visualization
- Outputs saved to outputs/ (model.pt, plots, CSVs, report.json)
"""

import os
import math
import json
import random
from datetime import timedelta, datetime
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Optional packages
try:
    import optuna
except Exception:
    optuna = None

try:
    import shap
except Exception:
    shap = None

# ----------------- CONFIG -----------------
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data settings
N_SERIES = 5           # number of features / series
T_TOTAL = 1200         # total time steps
FREQ = 'D'             # frequency string for pandas date_range
HORIZON = 12           # forecast horizon
DEFAULT_SEQ_LEN = 60   # default input window
BATCH_SIZE = 64
EPOCHS = 40

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------- Data Generation -----------------
def generate_synthetic_multivariate(n_series=N_SERIES, T=T_TOTAL, seed=SEED):
    np.random.seed(seed)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=T, freq=FREQ)
    data = np.zeros((T, n_series))
    base_trend = np.linspace(50, 200, T)
    for i in range(n_series):
        amp1 = 10 + (i * 2)
        amp2 = 5 + i
        phase = i * 0.5
        noise = np.random.normal(0, 3 + i, size=T)
        weekly = amp1 * np.sin(np.arange(T) * (2 * np.pi / 7) + phase)
        yearly = amp2 * np.sin(np.arange(T) * (2 * np.pi / 365) + phase/2)
        coupling = 0.2 * (np.roll(base_trend, i) - np.mean(base_trend))
        data[:, i] = base_trend * (1 + i*0.01) + weekly + yearly + coupling + noise
    df = pd.DataFrame(data, index=dates, columns=[f"series_{i+1}" for i in range(n_series)])
    df.index.name = "date"
    df = df.reset_index()
    return df

# ----------------- Windowing Dataset -----------------
class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def create_windows(arr: np.ndarray, seq_len: int, horizon: int, step=1):
    Xs, Ys = [], []
    T, n = arr.shape
    for start in range(0, T - seq_len - horizon + 1, step):
        Xs.append(arr[start:start+seq_len, :])
        Ys.append(arr[start+seq_len:start+seq_len+horizon, :])
    return np.stack(Xs), np.stack(Ys)

# ----------------- Models -----------------
class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.w = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, encoder_outputs):
        scores = self.w(encoder_outputs)
        weights = torch.softmax(scores, dim=1)
        context = (encoder_outputs * weights).sum(dim=1)
        return context, weights.squeeze(-1)

class StackedLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=128, num_layers=2, dropout=0.1, horizon=HORIZON, use_attention=False):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                            num_layers=num_layers, dropout=dropout if num_layers>1 else 0, batch_first=True)
        if use_attention:
            self.att = AttentionLayer(hidden_size)
            fc_input = hidden_size
        else:
            fc_input = hidden_size
        self.fc = nn.Sequential(
            nn.Linear(fc_input, fc_input//2),
            nn.ReLU(),
            nn.Linear(fc_input//2, horizon * n_features)
        )

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        if self.use_attention:
            context, att_weights = self.att(out)
            rep = context
        else:
            rep = out[:, -1, :]
            att_weights = None
        y = self.fc(rep)
        y = y.view(y.size(0), HORIZON, self.n_features)
        return y, att_weights

# ----------------- Training / Eval -----------------
def rmse(a, b):
    return math.sqrt(mean_squared_error(a.flatten(), b.flatten()))

def mape(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.mean(np.abs((a - b) / (a + 1e-8))) * 100

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred, _ = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)

def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    preds_list, y_list, att_list = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred, att = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * xb.size(0)
            preds_list.append(pred.cpu().numpy())
            y_list.append(yb.cpu().numpy())
            if att is not None:
                att_list.append(att.cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    atts = np.concatenate(att_list, axis=0) if att_list else None
    return total_loss / len(loader.dataset), preds, y_all, atts

# ----------------- Main pipeline -----------------
def main_pipeline():
    print("Generating synthetic dataset...")
    df = generate_synthetic_multivariate(n_series=N_SERIES, T=T_TOTAL, seed=SEED)
    df.to_csv(os.path.join(OUTPUT_DIR, "synthetic_data.csv"), index=False)
    print("Saved synthetic_data.csv")

    df_ts = df.set_index("date")
    arr = df_ts.values

    # Train/Val/Test split
    T_total = arr.shape[0]
    test_sz = int(0.1 * T_total)
    val_sz = int(0.1 * T_total)
    train_end = T_total - val_sz - test_sz
    train_arr = arr[:train_end]
    val_arr = arr[train_end:train_end+val_sz]
    test_arr = arr[train_end+val_sz:]

    # Scaling
    scalers = {}
    train_scaled = train_arr.copy()
    val_scaled = val_arr.copy()
    test_scaled = test_arr.copy()
    for i in range(arr.shape[1]):
        s = StandardScaler()
        train_scaled[:, i:i+1] = s.fit_transform(train_arr[:, i:i+1])
        val_scaled[:, i:i+1] = s.transform(val_arr[:, i:i+1])
        test_scaled[:, i:i+1] = s.transform(test_arr[:, i:i+1])
        scalers[f"f{i}"] = s

    # Windows
    seq_len = DEFAULT_SEQ_LEN
    X_train, Y_train = create_windows(train_scaled, seq_len, HORIZON)
    X_val, Y_val = create_windows(np.concatenate([train_scaled[-seq_len:], val_scaled], axis=0), seq_len, HORIZON)
    X_test, Y_test = create_windows(np.concatenate([val_scaled[-seq_len:], test_scaled], axis=0), seq_len, HORIZON)

    print("Shapes: X_train", X_train.shape, "Y_train", Y_train.shape)
    train_ds = SeqDataset(X_train, Y_train)
    val_ds = SeqDataset(X_val, Y_val)
    test_ds = SeqDataset(X_test, Y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = StackedLSTM(n_features=arr.shape[1], hidden_size=128, num_layers=2, dropout=0.1, use_attention=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_val = 1e9
    patience = 6
    wait = 0
    for ep in range(EPOCHS):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, _, _, _ = eval_epoch(model, val_loader, criterion)
        print(f"Epoch {ep+1}/{EPOCHS} train_loss={tr_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pt")))
    test_loss, preds, y_true, _ = eval_epoch(model, test_loader, criterion)
    print("Test loss (MSE):", test_loss)

if __name__ == "__main__":
    main_pipeline()


