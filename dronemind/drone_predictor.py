# drone_predictor.py
"""
Load saved model (LSTM or RF) and scaler, provide predict_failure_risk(df_drone)
This module is safe: if no model exists, it returns a small simulated risk.
"""
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler

MODEL_DIR = "models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "drone_lstm_model.h5")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "drone_rf_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Try TF
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Load models if present
lstm_model = None
rf_model = None
scaler = None

if os.path.exists(SCALER_PATH):
    try:
        scaler = joblib.load(SCALER_PATH)
    except Exception:
        scaler = None

if TF_AVAILABLE and os.path.exists(LSTM_MODEL_PATH):
    try:
        lstm_model = load_model(LSTM_MODEL_PATH)
    except Exception:
        lstm_model = None

if os.path.exists(RF_MODEL_PATH):
    try:
        rf_model = joblib.load(RF_MODEL_PATH)
    except Exception:
        rf_model = None

SEQ_LEN = 10
FEATURE_COLS = ["battery", "temp", "vibration"]

def _aggregate_window(window):
    # window shape (seq_len, nfeat)
    mv = window.mean(axis=0)
    sd = window.std(axis=0)
    mn = window.min(axis=0)
    mx = window.max(axis=0)
    return np.hstack([mv, sd, mn, mx])

def predict_failure_risk(df_drone: pd.DataFrame) -> float:
    """
    df_drone: full historical DataFrame for this drone (must contain FEATURE_COLS and ordered by timestamp)
    Returns risk in percentage 0-100
    """
    if df_drone is None or df_drone.empty:
        return 0.0

    df = df_drone.sort_values("timestamp").reset_index(drop=True)
    vals = df[FEATURE_COLS].values.astype(float)

    if len(vals) < SEQ_LEN:
        # not enough data: fallback small simulated risk
        return float(np.clip(np.random.uniform(0, 5), 0, 100))

    # prepare last window
    window = vals[-SEQ_LEN:]

    # If LSTM available and scaler available => use it
    if lstm_model is not None and scaler is not None:
        try:
            flat = window.reshape(-1, window.shape[1])
            scaled_flat = scaler.transform(flat)
            X_scaled = scaled_flat.reshape(1, SEQ_LEN, window.shape[1])
            prob = lstm_model.predict(X_scaled, verbose=0)[0][0]
            return float(np.clip(prob * 100.0, 0.0, 100.0))
        except Exception:
            # fallback to RF if LSTM prediction fails
            pass

    # If RF model available: aggregate and predict_proba
    if rf_model is not None:
        try:
            agg = _aggregate_window(window).reshape(1, -1)
            if hasattr(rf_model, "predict_proba"):
                prob = rf_model.predict_proba(agg)[0,1]
                return float(np.clip(prob * 100.0, 0.0, 100.0))
            else:
                pred = rf_model.predict(agg)[0]
                return float(100.0 if pred==1 else 0.0)
        except Exception:
            pass

    # final fallback: small random risk
    return float(np.clip(np.random.uniform(0, 10), 0, 100))
