"""Simple helper functions for loading the model and running predictions."""

from pathlib import Path
import pickle
import pickletools
import warnings

import joblib
import pandas as pd
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

BASE_DIR = Path(__file__).resolve().parent


def load_artifacts(base_dir=BASE_DIR):
    """Load and return (model, encoder, scaler) from disk."""
    base = Path(base_dir)

    with open(base / "encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaler = joblib.load(base / "scaler.pkl")

    model_path = base / "best_xgb_model.pkl"
    try:
        model = joblib.load(model_path)
    except (XGBoostError, OSError, ValueError, TypeError):
        # Fallback for cross-environment XGBoost pickles: load embedded UBJSON Model payload.
        raw = model_path.read_bytes()
        buf = next(
            arg
            for _, arg, _ in pickletools.genops(raw)
            if isinstance(arg, (bytes, bytearray)) and len(arg) > 100
        )
        model_ubj = bytearray(buf[buf.find(b"Model{") + 5 : -1])
        model = XGBClassifier()
        model.load_model(model_ubj)

    return model, encoder, scaler


def prepare_features(data, encoder, scaler):
    """Convert raw client dict or DataFrame into scaled features matching training."""
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()

    for col in ("age", "y"):
        if col in df.columns:
            df = df.drop(columns=[col])

    for col in encoder["binary_cols"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().map({"yes": 1, "no": 0}).fillna(0)

    multi_cols = [c for c in encoder["multi_class_cols"] if c in df.columns]
    df_encoded = pd.get_dummies(df, columns=multi_cols)
    df_encoded = (
        df_encoded.reindex(columns=encoder["training_columns"], fill_value=0)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    return scaler.transform(df_encoded)


def predict_client(client_data, model, encoder, scaler):
    """Predict subscription (0 or 1) and probability (0.0 to 1.0) for one client."""
    X_scaled = prepare_features(client_data, encoder, scaler)
    probability = float(model.predict_proba(X_scaled)[0, 1])
    prediction = int(model.predict(X_scaled)[0])
    return prediction, probability


def predict_batch(df, model, encoder, scaler):
    """Score a DataFrame of clients and append probability and decision columns."""
    X_scaled = prepare_features(df, encoder, scaler)
    probs = model.predict_proba(X_scaled)[:, 1]
    preds = model.predict(X_scaled)

    result = df.copy()
    result["subscription_probability"] = probs.astype(float)
    result["predicted_subscription"] = ["yes" if p == 1 else "no" for p in preds]
    return result
