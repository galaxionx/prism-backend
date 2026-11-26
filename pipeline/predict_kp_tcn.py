import pickle
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline.model_loader import verify_artifact_sha256

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

FEATURE_COLS = [
    "flow_speed",
    "bz_gse",
    "p_dyn",
    "electric_field",
    "hour_sin",
    "hour_cos",
]
SEQUENCE_LEN = 24
MAX_OUTPUT_WINDOWS = 48

_ARTIFACTS = None


def load_artifacts(models_dir: Path = MODELS_DIR) -> dict:
    """Loads and caches the OMNI scaler and +3h/+6h Keras TCN models once per process."""
    global _ARTIFACTS
    if _ARTIFACTS is not None and models_dir == MODELS_DIR:
        return _ARTIFACTS

    print("Loading industry-grade TCN space weather models...")
    scaler_path = models_dir / "omni_scaler.pkl"
    model_3h_path = models_dir / "tcn_kp_forecast_3h.keras"
    model_6h_path = models_dir / "tcn_kp_forecast_6h.keras"

    verify_artifact_sha256(scaler_path)
    verify_artifact_sha256(model_3h_path)
    verify_artifact_sha256(model_6h_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    import tensorflow as tf

    model_3h = tf.keras.models.load_model(model_3h_path, compile=False)
    model_6h = tf.keras.models.load_model(model_6h_path, compile=False)

    artifacts = {
        "scaler": scaler,
        "model_3h": model_3h,
        "model_6h": model_6h,
    }
    if models_dir == MODELS_DIR:
        _ARTIFACTS = artifacts
    return artifacts


def prepare_tcn_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes the exact 6 physical/temporal features expected by omni_scaler.pkl."""
    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        work["time"] = pd.to_datetime(work["time"], utc=True)
        work = work.set_index("time")
    work = work.sort_index()

    work["electric_field"] = (work["flow_speed"] * work["bz_gse"] * -1.0) / 1000.0
    work["hour_sin"] = np.sin(2 * np.pi * work.index.hour / 24.0)
    work["hour_cos"] = np.cos(2 * np.pi * work.index.hour / 24.0)
    return work


def predict_sliding_windows(
    live_df: pd.DataFrame,
    artifacts: dict,
    max_windows: int = MAX_OUTPUT_WINDOWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs batched sliding-window TCN predictions so downstream persistence logic can operate."""
    work = prepare_tcn_features(live_df)
    n_rows = len(work)
    if n_rows < SEQUENCE_LEN:
        raise ValueError(
            f"Insufficient data for TCN sequence. Need at least {SEQUENCE_LEN} rows, got {n_rows}."
        )

    scaled_data = artifacts["scaler"].transform(work[FEATURE_COLS])

    start_end_idx = max(SEQUENCE_LEN, n_rows - max_windows + 1)
    end_indices = range(start_end_idx, n_rows + 1)

    sequences = np.stack(
        [scaled_data[end_i - SEQUENCE_LEN : end_i] for end_i in end_indices],
        axis=0,
    ).astype(np.float32)

    raw_3h = artifacts["model_3h"].predict(sequences, verbose=0).reshape(-1)
    raw_6h = artifacts["model_6h"].predict(sequences, verbose=0).reshape(-1)

    kp_3h = np.clip(raw_3h, 0.0, 9.0)
    kp_6h = np.clip(raw_6h, 0.0, 9.0)
    timestamps = [work.index[end_i - 1] for end_i in end_indices]

    df_3h = pd.DataFrame({"time": timestamps, "kp_pred": kp_3h})
    df_6h = pd.DataFrame({"time": timestamps, "kp_pred": kp_6h})
    return df_3h, df_6h


def main(data_dir: Path = DATA_DIR, models_dir: Path = MODELS_DIR):
    features_path = data_dir / "omni_features_live.csv"
    live_df = pd.read_csv(features_path)
    if len(live_df) < SEQUENCE_LEN:
        print(
            f"Insufficient data for TCN sequence. Need {SEQUENCE_LEN} rows, got {len(live_df)}."
        )
        return

    artifacts = load_artifacts(models_dir)
    print("Engineering physical features for batched TCN inference...")
    df_3h, df_6h = predict_sliding_windows(live_df, artifacts)

    df_3h.to_csv(data_dir / "kp_predictions_lead3h.csv", index=False)
    df_6h.to_csv(data_dir / "kp_predictions_lead6h.csv", index=False)

    print(
        f"TARGET ACQUIRED ({len(df_3h)} windows) | +3H Kp: {df_3h['kp_pred'].iloc[-1]:.2f} "
        f"| +6H Kp: {df_6h['kp_pred'].iloc[-1]:.2f}"
    )


if __name__ == "__main__":
    main()
