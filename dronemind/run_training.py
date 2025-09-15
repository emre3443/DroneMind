# run_training.py
"""
Train an LSTM classifier (fallback to RandomForest) using data/telemetry.csv
Saves model and scaler into models/
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Try import tensorflow; if not available, we'll fallback to RF
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier

# Config
DATA_FILE = "data/telemetry.csv"
MODEL_DIR = "models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "drone_lstm_model.h5")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "drone_rf_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

SEQ_LEN = 10  # sliding window length
MIN_SAMPLES = 200  # minimum total windows required

# Helper: create windows and binary label (failure next step)
def create_sequences_for_all(df, seq_len=SEQ_LEN):
    """
    For each drone, create (X_windows, y_next_failure)
    failure condition for next step is heuristic:
      battery_next < 13.6 OR temperature_next > 60 OR vibration_next > 2.0
    """
    feature_cols = ["battery", "temp", "vibration"]
    X_list = []
    y_list = []
    df = df.copy()

    # sanity
    for col in ["timestamp", "drone_id"] + feature_cols:
        if col not in df.columns:
            raise ValueError(f"Required column missing in CSV: {col}")

    # ensure timestamp ordering
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except Exception:
        # if timestamp non-parseable, keep original order
        pass

    drone_ids = df["drone_id"].unique()
    for d in drone_ids:
        ddf = df[df["drone_id"] == d].sort_values("timestamp").reset_index(drop=True)
        if len(ddf) < seq_len + 1:
            continue

        # compute next-step failure label
        next_batt = ddf["battery"].shift(-1)
        next_temp = ddf["temp"].shift(-1)
        next_vib = ddf["vibration"].shift(-1)
        failure_next = ((next_batt < 13.6) | (next_temp > 60) | (next_vib > 2.0)).astype(int)

        vals = ddf[feature_cols].values.astype(float)

        # produce windows
        for i in range(0, len(vals) - seq_len):
            X_list.append(vals[i : i + seq_len])
            y_list.append(int(failure_next.iloc[i + seq_len - 0]))  # label refers to the timestep after the window

    if len(X_list) == 0:
        return None, None

    X = np.array(X_list)  # shape (n_samples, seq_len, n_features)
    y = np.array(y_list)  # shape (n_samples,)
    return X, y

def train_lstm(X, y, scaler, model_path=LSTM_MODEL_PATH, epochs=30):
    # X shape: (n, seq_len, nfeat)
    n_timesteps = X.shape[1]
    n_features = X.shape[2]

    model = Sequential()
    model.add(LSTM(64, input_shape=(n_timesteps, n_features), return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    # split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)

    # fit
    callbacks = []
    if TF_AVAILABLE:
        from tensorflow.keras.callbacks import EarlyStopping
        callbacks.append(EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True))

    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs, batch_size=32, callbacks=callbacks, verbose=1)

    # save
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(model_path)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[+] LSTM model saved to {model_path}")
    return model

def train_rf(X, y, model_path=RF_MODEL_PATH):
    # collapse windows into aggregated features (mean/std/min/max)
    n, seq_len, nfeat = X.shape
    agg = []
    for i in range(n):
        window = X[i]
        features = []
        features.extend(window.mean(axis=0).tolist())
        features.extend(window.std(axis=0).tolist())
        features.extend(window.min(axis=0).tolist())
        features.extend(window.max(axis=0).tolist())
        agg.append(features)
    X_agg = np.array(agg)  # shape (n, nfeat*4)

    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_agg, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)

    clf.fit(X_train, y_train)
    # save
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, model_path)
    print(f"[+] RF model saved to {model_path}")

    # metrics
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:,1] if hasattr(clf, "predict_proba") else None
    print(classification_report(y_val, y_pred, zero_division=0))
    if y_prob is not None:
        try:
            print("ROC-AUC:", roc_auc_score(y_val, y_prob))
        except Exception:
            pass
    return clf

def main():
    if not os.path.exists(DATA_FILE):
        print(f"[!] Data file not found: {DATA_FILE}. Run simulator first to generate data.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)
    print(f"[i] Loaded {len(df)} rows from {DATA_FILE}")

    X, y = create_sequences_for_all(df, seq_len=SEQ_LEN)
    if X is None:
        print("[!] Not enough data to create sequences. Let the simulator run longer.")
        sys.exit(1)

    print(f"[i] Created {X.shape[0]} windows (seq_len={SEQ_LEN}) from data.")

    if X.shape[0] < MIN_SAMPLES:
        warnings.warn(f"Only {X.shape[0]} samples available — recommended >= {MIN_SAMPLES} for stable training.")

    # Fit scaler on flattened windows
    n_samples, seq_len, nfeat = X.shape
    scaler = MinMaxScaler()
    X_flat = X.reshape(-1, nfeat)
    scaler.fit(X_flat)

    # scale and reshape
    X_scaled = scaler.transform(X_flat).reshape(n_samples, seq_len, nfeat)

    # if tensorflow available, try LSTM
    if TF_AVAILABLE:
        print("[i] TensorFlow available — training LSTM.")
        try:
            model = train_lstm(X_scaled, y, scaler, model_path=LSTM_MODEL_PATH, epochs=30)
            # evaluate quickly on holdout
            # build X_val and y_val in train_lstm printed output
        except Exception as e:
            print("[!] LSTM training failed, falling back to RandomForest. Error:", e)
            train_rf(X_scaled, y)
    else:
        print("[i] TensorFlow not available — training RandomForest fallback.")
        clf = train_rf(X_scaled, y)

    print("[✓] Training script finished.")

if __name__ == "__main__":
    main()
