from pathlib import Path
import json
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


# ============================================================
# CONFIG
# ============================================================
INPUT_CSV = Path("india_no2_preprocessed_nn/model_ready_nn_dataset.csv")

OUTPUT_DIR = Path("india_no2_upward_spike_correction_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_no2_t_plus_1"
POINT_CODE_COL = "grid_id_code"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

RANDOM_SEED = 42

# Your requested small model settings
BATCH_SIZE = 4096
EPOCHS = 80
PATIENCE = 8
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-3

HIDDEN_DIMS = [128, 64]
DROPOUT = 0.25
POINT_EMBED_DIM = 8

# Upward spike definition:
# Threshold is fitted on TRAIN positive residuals only.
UPWARD_SPIKE_POSITIVE_RESIDUAL_QUANTILE = 0.90
EXTREME_UPWARD_POSITIVE_RESIDUAL_QUANTILE = 0.95
HIGH_TARGET_QUANTILE = 0.90

# Mild weighting for high-NO2 and upward-spike rows.
USE_BASE_SAMPLE_WEIGHTS = True

# Set e.g. 300_000 for fast debugging. Keep None for final run.
MAX_TRAIN_ROWS = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# METRICS
# ============================================================
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0

    if mask.sum() == 0:
        return float("nan")

    return float(
        100.0
        * np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask])
    )


def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "smape": smape(y_true, y_pred),
        "bias": float(np.mean(y_pred - y_true)),
    }


def print_metrics(title, metrics):
    print(f"\n{title}")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")


# ============================================================
# SPLITTING / FILTERING
# ============================================================
def chronological_split(df: pd.DataFrame):
    split_date_col = "target_date" if "target_date" in df.columns else "date"

    df = df.sort_values([split_date_col, "grid_id"]).reset_index(drop=True)

    unique_dates = np.array(sorted(df[split_date_col].unique()))
    n = len(unique_dates)

    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    train_df = df[df[split_date_col].isin(train_dates)].copy()
    val_df = df[df[split_date_col].isin(val_dates)].copy()
    test_df = df[df[split_date_col].isin(test_dates)].copy()

    return train_df, val_df, test_df


def filter_finite_supervised_rows(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    before = len(df)

    df = df.copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df["no2"] = pd.to_numeric(df["no2"], errors="coerce")

    target_arr = df[TARGET_COL].to_numpy(dtype=float)
    no2_arr = df["no2"].to_numpy(dtype=float)

    mask = (
        df[TARGET_COL].notna()
        & df["no2"].notna()
        & np.isfinite(target_arr)
        & np.isfinite(no2_arr)
        & (df[TARGET_COL] >= 0)
        & (df["no2"] >= 0)
    )

    df = df.loc[mask].copy()

    dropped = before - len(df)
    print(f"{split_name}: dropped {dropped} rows with missing/nonfinite target or no2")

    return df


def maybe_subsample_train(train_df: pd.DataFrame) -> pd.DataFrame:
    if MAX_TRAIN_ROWS is None:
        return train_df

    if len(train_df) <= MAX_TRAIN_ROWS:
        return train_df

    return (
        train_df
        .sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_SEED)
        .sort_values(["date", "grid_id"])
        .reset_index(drop=True)
    )


# ============================================================
# EXTRA SAFE FEATURES
# ============================================================
def add_upward_spike_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds current/past-only features.
    These are safe for next-day prediction because they use no future target.
    """
    df = df.copy()
    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    g = df.groupby("grid_id", group_keys=False)

    if "no2" in df.columns:
        df["no2_change_1"] = g["no2"].diff(1)
        df["no2_change_2"] = g["no2"].diff(2)
        df["no2_abs_change_1"] = df["no2_change_1"].abs()

        if "no2_lag_1" in df.columns:
            df["no2_minus_lag1"] = df["no2"] - df["no2_lag_1"]
            df["no2_ratio_lag1"] = df["no2"] / df["no2_lag_1"].replace(0, np.nan)

    weather_change_cols = [
        "temp",
        "dewpoint",
        "precip",
        "surface_pressure",
        "wind_u",
        "wind_v",
        "wind_speed",
        "temp_dewpoint_diff",
        "log_precip",
        "surface_pressure_hpa",
    ]

    for c in weather_change_cols:
        if c in df.columns:
            df[f"{c}_change_1"] = g[c].diff(1)

    if "wind_speed" in df.columns and "no2" in df.columns:
        df["no2_x_wind_speed"] = df["no2"] * df["wind_speed"]

    if "temp_dewpoint_diff" in df.columns and "no2" in df.columns:
        df["no2_x_temp_dewpoint_diff"] = df["no2"] * df["temp_dewpoint_diff"]

    if "log_precip" in df.columns and "no2" in df.columns:
        df["no2_x_log_precip"] = df["no2"] * df["log_precip"]

    if "month" in df.columns and "no2" in df.columns:
        df["is_winter"] = df["month"].isin([12, 1, 2]).astype("int8")
        df["is_pre_monsoon"] = df["month"].isin([3, 4, 5]).astype("int8")
        df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype("int8")
        df["is_post_monsoon"] = df["month"].isin([10, 11]).astype("int8")

        df["no2_x_is_winter"] = df["no2"] * df["is_winter"]
        df["no2_x_is_pre_monsoon"] = df["no2"] * df["is_pre_monsoon"]
        df["no2_x_is_post_monsoon"] = df["no2"] * df["is_post_monsoon"]

    return df


# ============================================================
# LABELS / WEIGHTS
# ============================================================
def fit_thresholds(train_df: pd.DataFrame):
    train_residual = (
        train_df[TARGET_COL].to_numpy(dtype=float)
        - train_df["no2"].to_numpy(dtype=float)
    )

    positive_residuals = train_residual[train_residual > 0]

    if len(positive_residuals) < 100:
        raise ValueError("Too few positive residuals to define upward spike threshold.")

    upward_spike_threshold = float(
        np.quantile(
            positive_residuals,
            UPWARD_SPIKE_POSITIVE_RESIDUAL_QUANTILE,
        )
    )

    extreme_upward_threshold = float(
        np.quantile(
            positive_residuals,
            EXTREME_UPWARD_POSITIVE_RESIDUAL_QUANTILE,
        )
    )

    high_target_threshold = float(
        np.quantile(
            train_df[TARGET_COL].to_numpy(dtype=float),
            HIGH_TARGET_QUANTILE,
        )
    )

    return {
        "upward_spike_positive_residual_quantile": UPWARD_SPIKE_POSITIVE_RESIDUAL_QUANTILE,
        "upward_spike_threshold": upward_spike_threshold,
        "extreme_upward_positive_residual_quantile": EXTREME_UPWARD_POSITIVE_RESIDUAL_QUANTILE,
        "extreme_upward_threshold": extreme_upward_threshold,
        "high_target_quantile": HIGH_TARGET_QUANTILE,
        "high_target_threshold": high_target_threshold,
    }


def add_labels_and_weights(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    df = df.copy()

    residual = (
        df[TARGET_COL].to_numpy(dtype=float)
        - df["no2"].to_numpy(dtype=float)
    )

    df["residual_target"] = residual
    df["abs_target_change"] = np.abs(residual)

    df["upward_spike_label"] = (
        residual >= thresholds["upward_spike_threshold"]
    ).astype("int8")

    df["extreme_upward_label"] = (
        residual >= thresholds["extreme_upward_threshold"]
    ).astype("int8")

    weights = np.ones(len(df), dtype=np.float32)

    # Mild weighting. Less aggressive than the previous two-stage model.
    weights[df[TARGET_COL].to_numpy(dtype=float) >= thresholds["high_target_threshold"]] *= 1.25
    weights[df["upward_spike_label"].to_numpy(dtype=bool)] *= 1.50
    weights[df["extreme_upward_label"].to_numpy(dtype=bool)] *= 1.50

    weights = weights / np.mean(weights)
    df["sample_weight"] = weights.astype(np.float32)

    return df


def summarize_labels(name: str, df: pd.DataFrame):
    n = len(df)
    n_up = int(df["upward_spike_label"].sum())
    n_extreme = int(df["extreme_upward_label"].sum())

    print(f"\n{name} label summary:")
    print("Rows:", n)
    print("Upward spike rows:", n_up)
    print("Upward spike frac:", round(n_up / max(n, 1), 4))
    print("Extreme upward rows:", n_extreme)
    print("Extreme upward frac:", round(n_extreme / max(n, 1), 4))
    print("Residual mean:", float(df["residual_target"].mean()))
    print("Residual std:", float(df["residual_target"].std()))
    print("Residual p90:", float(df["residual_target"].quantile(0.90)))
    print("Residual p95:", float(df["residual_target"].quantile(0.95)))


# ============================================================
# FEATURE PREPROCESSING
# ============================================================
def get_feature_columns(df: pd.DataFrame):
    non_features = {
        "date",
        "target_date",
        "grid_id",
        POINT_CODE_COL,
        TARGET_COL,
        "source_file",
        "residual_target",
        "abs_target_change",
        "upward_spike_label",
        "extreme_upward_label",
        "sample_weight",
        "base_residual_pred",
        "base_pred",
        "correction_target",
    }

    feature_cols = [
        c for c in df.columns
        if c not in non_features
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    all_missing_cols = [c for c in feature_cols if df[c].notna().sum() == 0]

    if all_missing_cols:
        print("\nDropping all-missing numeric columns:")
        for c in all_missing_cols:
            print("  ", c)

    feature_cols = [c for c in feature_cols if c not in all_missing_cols]

    return feature_cols


def fit_transform_numeric(train_df, val_df, test_df, feature_cols):
    all_missing_train_cols = [
        c for c in feature_cols
        if train_df[c].notna().sum() == 0
    ]

    if all_missing_train_cols:
        print("\nDropping columns all-missing in TRAIN:")
        for c in all_missing_train_cols:
            print("  ", c)

    feature_cols = [c for c in feature_cols if c not in all_missing_train_cols]

    train_num = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    val_num = val_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    test_num = test_df[feature_cols].replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(train_num)
    X_val_imp = imputer.transform(val_num)
    X_test_imp = imputer.transform(test_num)

    if X_train_imp.shape[1] != len(feature_cols):
        raise RuntimeError(
            f"Feature mismatch after imputation: expected {len(feature_cols)}, "
            f"got {X_train_imp.shape[1]}"
        )

    X_train = scaler.fit_transform(X_train_imp)
    X_val = scaler.transform(X_val_imp)
    X_test = scaler.transform(X_test_imp)

    if not np.isfinite(X_train).all():
        raise ValueError("X_train contains NaN/inf after preprocessing.")
    if not np.isfinite(X_val).all():
        raise ValueError("X_val contains NaN/inf after preprocessing.")
    if not np.isfinite(X_test).all():
        raise ValueError("X_test contains NaN/inf after preprocessing.")

    joblib.dump(imputer, OUTPUT_DIR / "numeric_imputer.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "numeric_scaler.joblib")

    with open(OUTPUT_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        feature_cols,
    )


# ============================================================
# TARGET SCALING
# ============================================================
def fit_target_scaler(y_train):
    y_train = np.asarray(y_train, dtype=np.float32)

    if not np.isfinite(y_train).all():
        bad = np.sum(~np.isfinite(y_train))
        raise ValueError(f"Target has {bad} NaN/inf values.")

    mean = float(np.mean(y_train))
    std = float(np.std(y_train))

    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError(f"Bad target scaler stats: mean={mean}, std={std}")

    if std == 0:
        std = 1.0

    return mean, std


def transform_target(y, mean, std):
    y = np.asarray(y, dtype=np.float32)

    if not np.isfinite(y).all():
        bad = np.sum(~np.isfinite(y))
        raise ValueError(f"Target has {bad} NaN/inf values.")

    return ((y - mean) / std).astype(np.float32)


def inverse_transform_target(y_scaled, mean, std):
    return y_scaled * std + mean


# ============================================================
# DATALOADERS
# ============================================================
def make_regression_loader(X, point_codes, y, weights, batch_size, shuffle):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(point_codes, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32).view(-1, 1),
        torch.tensor(weights, dtype=torch.float32).view(-1, 1),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def make_classifier_loader(X, point_codes, labels, weights, batch_size, shuffle):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(point_codes, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32).view(-1, 1),
        torch.tensor(weights, dtype=torch.float32).view(-1, 1),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def make_predict_loader(X, point_codes, batch_size):
    dummy_y = np.zeros(len(X), dtype=np.float32)
    dummy_w = np.ones(len(X), dtype=np.float32)

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(point_codes, dtype=torch.long),
        torch.tensor(dummy_y, dtype=torch.float32).view(-1, 1),
        torch.tensor(dummy_w, dtype=torch.float32).view(-1, 1),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# MODEL
# ============================================================
class SmallTabularNet(nn.Module):
    def __init__(
        self,
        n_numeric_features: int,
        n_points: int,
        point_embed_dim: int = 8,
        hidden_dims=None,
        dropout: float = 0.25,
        output_dim: int = 1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.point_embedding = nn.Embedding(n_points, point_embed_dim)

        layers = []
        in_dim = n_numeric_features + point_embed_dim

        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h

        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x_num, point_code):
        point_emb = self.point_embedding(point_code)
        x = torch.cat([x_num, point_emb], dim=1)
        return self.net(x)


# ============================================================
# TRAINING
# ============================================================
def run_regression_epoch(model, loader, optimizer, train: bool):
    model.train() if train else model.eval()

    total_loss = 0.0
    n_obs = 0

    for x_num, point_code, y, weights in loader:
        x_num = x_num.to(DEVICE)
        point_code = point_code.to(DEVICE)
        y = y.to(DEVICE)
        weights = weights.to(DEVICE)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            pred = model(x_num, point_code)

            loss_raw = F.smooth_l1_loss(
                pred,
                y,
                beta=0.25,
                reduction="none",
            )

            loss = (loss_raw * weights).sum() / weights.sum().clamp_min(1.0)

            if not torch.isfinite(loss):
                raise RuntimeError("Regression loss became NaN/inf.")

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        batch_n = x_num.size(0)
        total_loss += float(loss.item()) * batch_n
        n_obs += batch_n

    return total_loss / max(n_obs, 1)


def run_classifier_epoch(model, loader, optimizer, train: bool, pos_weight: float):
    model.train() if train else model.eval()

    total_loss = 0.0
    n_obs = 0

    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE)

    for x_num, point_code, y, weights in loader:
        x_num = x_num.to(DEVICE)
        point_code = point_code.to(DEVICE)
        y = y.to(DEVICE)
        weights = weights.to(DEVICE)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(x_num, point_code)

            loss_raw = F.binary_cross_entropy_with_logits(
                logits,
                y,
                pos_weight=pos_weight_tensor,
                reduction="none",
            )

            loss = (loss_raw * weights).sum() / weights.sum().clamp_min(1.0)

            if not torch.isfinite(loss):
                raise RuntimeError("Classifier loss became NaN/inf.")

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        batch_n = x_num.size(0)
        total_loss += float(loss.item()) * batch_n
        n_obs += batch_n

    return total_loss / max(n_obs, 1)


def train_regressor(model, train_loader, val_loader, name):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []

    best_path = OUTPUT_DIR / f"{name}.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_regression_epoch(
            model,
            train_loader,
            optimizer,
            train=True,
        )

        val_loss = run_regression_epoch(
            model,
            val_loader,
            optimizer=None,
            train=False,
        )

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
        })

        print(
            f"{name} Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print(f"{name}: early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    if best_epoch == -1:
        raise RuntimeError(f"{name}: no model checkpoint saved.")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / f"{name}_history.csv", index=False)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model


def train_classifier(model, train_loader, val_loader, pos_weight, name):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []

    best_path = OUTPUT_DIR / f"{name}.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_classifier_epoch(
            model,
            train_loader,
            optimizer,
            train=True,
            pos_weight=pos_weight,
        )

        val_loss = run_classifier_epoch(
            model,
            val_loader,
            optimizer=None,
            train=False,
            pos_weight=pos_weight,
        )

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
        })

        print(
            f"{name} Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print(f"{name}: early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    if best_epoch == -1:
        raise RuntimeError(f"{name}: no model checkpoint saved.")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / f"{name}_history.csv", index=False)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model


# ============================================================
# PREDICTION
# ============================================================
def predict_regressor(model, loader):
    model.eval()
    preds = []

    with torch.no_grad():
        for x_num, point_code, _, _ in loader:
            x_num = x_num.to(DEVICE)
            point_code = point_code.to(DEVICE)

            pred = model(x_num, point_code)
            preds.append(pred.cpu().numpy().reshape(-1))

    return np.concatenate(preds)


def predict_classifier_prob(model, loader):
    model.eval()
    probs = []

    with torch.no_grad():
        for x_num, point_code, _, _ in loader:
            x_num = x_num.to(DEVICE)
            point_code = point_code.to(DEVICE)

            logits = model(x_num, point_code)
            prob = torch.sigmoid(logits)
            probs.append(prob.cpu().numpy().reshape(-1))

    return np.concatenate(probs)


# ============================================================
# TUNING / SLICE METRICS
# ============================================================
def tune_correction_gate(
    val_df,
    val_base_pred,
    val_correction_pred,
    val_upward_prob,
):
    y_true = val_df[TARGET_COL].to_numpy(dtype=float)

    thresholds = [0.50, 0.60, 0.70, 0.80, 0.90]
    scales = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]

    rows = []

    for threshold in thresholds:
        for scale in scales:
            gate = np.where(
                val_upward_prob >= threshold,
                np.clip(val_upward_prob * scale, 0.0, 1.0),
                0.0,
            )

            pred = np.clip(
                val_base_pred + gate * val_correction_pred,
                0,
                None,
            )

            metrics = evaluate(y_true, pred)

            rows.append({
                "prob_threshold": threshold,
                "correction_scale": scale,
                **metrics,
            })

    out = pd.DataFrame(rows).sort_values("rmse", ascending=True)
    out.to_csv(OUTPUT_DIR / "correction_gate_tuning.csv", index=False)

    best = out.iloc[0].to_dict()

    print("\nCorrection gate tuning:")
    print(out.head(20))
    print("\nBest gate:")
    print(best)

    return float(best["prob_threshold"]), float(best["correction_scale"])


def add_eval_slices(df):
    df = df.copy()

    df["error_final"] = df["pred_final"] - df[TARGET_COL]
    df["abs_error_final"] = df["error_final"].abs()

    df["actual_change"] = df[TARGET_COL] - df["no2"]
    df["abs_actual_change"] = df["actual_change"].abs()

    df["target_quantile"] = pd.qcut(
        df[TARGET_COL],
        q=10,
        labels=[f"q{i}" for i in range(1, 11)],
        duplicates="drop",
    )

    df["abs_change_quantile"] = pd.qcut(
        df["abs_actual_change"],
        q=10,
        labels=[f"q{i}" for i in range(1, 11)],
        duplicates="drop",
    )

    if "month" in df.columns:
        def season_from_month(m):
            if m in [12, 1, 2]:
                return "winter"
            if m in [3, 4, 5]:
                return "pre_monsoon"
            if m in [6, 7, 8, 9]:
                return "monsoon"
            return "post_monsoon"

        df["season"] = df["month"].apply(season_from_month)

    return df


def group_metrics(df, group_col, pred_col="pred_final"):
    rows = []

    for key, g in df.groupby(group_col, observed=True):
        y = g[TARGET_COL].to_numpy(dtype=float)
        p = g[pred_col].to_numpy(dtype=float)

        rows.append({
            group_col: key,
            "n": len(g),
            **evaluate(y, p),
            "target_mean": float(np.mean(y)),
            "target_std": float(np.std(y)),
        })

    return pd.DataFrame(rows).sort_values("rmse", ascending=False)


def classifier_metrics(y_true, y_pred, y_prob):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = np.nan

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
    }


# ============================================================
# MAIN
# ============================================================
def main():
    set_seed(RANDOM_SEED)

    print("Using device:", DEVICE)

    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])

    if "target_date" in df.columns:
        df["target_date"] = pd.to_datetime(df["target_date"])

    if POINT_CODE_COL not in df.columns:
        raise ValueError(f"Missing {POINT_CODE_COL}. Run preprocessing first.")

    df = df[df[TARGET_COL].notna()].copy()
    df = add_upward_spike_features(df)

    train_df, val_df, test_df = chronological_split(df)

    train_df = filter_finite_supervised_rows(train_df, "Train")
    val_df = filter_finite_supervised_rows(val_df, "Val")
    test_df = filter_finite_supervised_rows(test_df, "Test")

    train_df = maybe_subsample_train(train_df)

    thresholds = fit_thresholds(train_df)

    print("\nThresholds fit on TRAIN only:")
    for k, v in thresholds.items():
        print(f"{k}: {v}")

    with open(OUTPUT_DIR / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    train_df = add_labels_and_weights(train_df, thresholds)
    val_df = add_labels_and_weights(val_df, thresholds)
    test_df = add_labels_and_weights(test_df, thresholds)

    summarize_labels("Train", train_df)
    summarize_labels("Val", val_df)
    summarize_labels("Test", test_df)

    print("\nRows:")
    print("Train:", len(train_df))
    print("Val:  ", len(val_df))
    print("Test: ", len(test_df))

    print("\nDate ranges:")
    print("Train:", train_df["date"].min(), "->", train_df["date"].max())
    print("Val:  ", val_df["date"].min(), "->", val_df["date"].max())
    print("Test: ", test_df["date"].min(), "->", test_df["date"].max())

    feature_cols = get_feature_columns(
        pd.concat([train_df, val_df, test_df], ignore_index=True)
    )

    X_train, X_val, X_test, feature_cols = fit_transform_numeric(
        train_df,
        val_df,
        test_df,
        feature_cols,
    )

    print("\nFinal numeric feature count:", len(feature_cols))

    train_point = train_df[POINT_CODE_COL].to_numpy(dtype=np.int64)
    val_point = val_df[POINT_CODE_COL].to_numpy(dtype=np.int64)
    test_point = test_df[POINT_CODE_COL].to_numpy(dtype=np.int64)

    n_points = int(df[POINT_CODE_COL].max()) + 1

    # ========================================================
    # 1) BASE RESIDUAL MODEL
    # ========================================================
    base_mean, base_std = fit_target_scaler(
        train_df["residual_target"].to_numpy(dtype=np.float32)
    )

    y_train_base = transform_target(
        train_df["residual_target"].to_numpy(dtype=np.float32),
        base_mean,
        base_std,
    )

    y_val_base = transform_target(
        val_df["residual_target"].to_numpy(dtype=np.float32),
        base_mean,
        base_std,
    )

    if USE_BASE_SAMPLE_WEIGHTS:
        base_train_weights = train_df["sample_weight"].to_numpy(dtype=np.float32)
    else:
        base_train_weights = np.ones(len(train_df), dtype=np.float32)

    base_val_weights = np.ones(len(val_df), dtype=np.float32)

    base_train_loader = make_regression_loader(
        X_train,
        train_point,
        y_train_base,
        base_train_weights,
        BATCH_SIZE,
        shuffle=True,
    )

    base_val_loader = make_regression_loader(
        X_val,
        val_point,
        y_val_base,
        base_val_weights,
        BATCH_SIZE,
        shuffle=False,
    )

    base_model = SmallTabularNet(
        n_numeric_features=len(feature_cols),
        n_points=n_points,
        point_embed_dim=POINT_EMBED_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT,
        output_dim=1,
    ).to(DEVICE)

    print("\nBase residual model:")
    print(base_model)

    print("\n==============================")
    print("Training base residual model")
    print("==============================")

    base_model = train_regressor(
        base_model,
        base_train_loader,
        base_val_loader,
        name="base_residual_model",
    )

    train_predict_loader = make_predict_loader(X_train, train_point, BATCH_SIZE)
    val_predict_loader = make_predict_loader(X_val, val_point, BATCH_SIZE)
    test_predict_loader = make_predict_loader(X_test, test_point, BATCH_SIZE)

    train_base_resid_scaled = predict_regressor(base_model, train_predict_loader)
    val_base_resid_scaled = predict_regressor(base_model, val_predict_loader)
    test_base_resid_scaled = predict_regressor(base_model, test_predict_loader)

    train_base_resid = inverse_transform_target(train_base_resid_scaled, base_mean, base_std)
    val_base_resid = inverse_transform_target(val_base_resid_scaled, base_mean, base_std)
    test_base_resid = inverse_transform_target(test_base_resid_scaled, base_mean, base_std)

    train_base_pred = np.clip(
        train_df["no2"].to_numpy(dtype=float) + train_base_resid,
        0,
        None,
    )

    val_base_pred = np.clip(
        val_df["no2"].to_numpy(dtype=float) + val_base_resid,
        0,
        None,
    )

    test_base_pred = np.clip(
        test_df["no2"].to_numpy(dtype=float) + test_base_resid,
        0,
        None,
    )

    # ========================================================
    # 2) UPWARD-SPIKE CLASSIFIER
    # ========================================================
    y_train_cls = train_df["upward_spike_label"].to_numpy(dtype=np.float32)
    y_val_cls = val_df["upward_spike_label"].to_numpy(dtype=np.float32)

    cls_train_weights = np.ones(len(train_df), dtype=np.float32)
    cls_train_weights[
        train_df[TARGET_COL].to_numpy(dtype=float) >= thresholds["high_target_threshold"]
    ] *= 1.25
    cls_train_weights = cls_train_weights / cls_train_weights.mean()

    cls_val_weights = np.ones(len(val_df), dtype=np.float32)

    n_pos = float(y_train_cls.sum())
    n_neg = float(len(y_train_cls) - y_train_cls.sum())
    pos_weight = n_neg / max(n_pos, 1.0)

    print("\nClassifier pos_weight:", pos_weight)

    classifier_train_loader = make_classifier_loader(
        X_train,
        train_point,
        y_train_cls,
        cls_train_weights,
        BATCH_SIZE,
        shuffle=True,
    )

    classifier_val_loader = make_classifier_loader(
        X_val,
        val_point,
        y_val_cls,
        cls_val_weights,
        BATCH_SIZE,
        shuffle=False,
    )

    classifier = SmallTabularNet(
        n_numeric_features=len(feature_cols),
        n_points=n_points,
        point_embed_dim=POINT_EMBED_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT,
        output_dim=1,
    ).to(DEVICE)

    print("\nUpward-spike classifier:")
    print(classifier)

    print("\n==============================")
    print("Training upward-spike classifier")
    print("==============================")

    classifier = train_classifier(
        classifier,
        classifier_train_loader,
        classifier_val_loader,
        pos_weight=pos_weight,
        name="upward_spike_classifier",
    )

    val_upward_prob = predict_classifier_prob(classifier, val_predict_loader)
    test_upward_prob = predict_classifier_prob(classifier, test_predict_loader)

    # ========================================================
    # 3) UPWARD CORRECTION MODEL
    # ========================================================
    # Correction target is only the extra amount needed above the base prediction.
    # It is nonnegative by construction.
    train_correction_target = np.maximum(
        0.0,
        train_df[TARGET_COL].to_numpy(dtype=float) - train_base_pred,
    )

    val_correction_target = np.maximum(
        0.0,
        val_df[TARGET_COL].to_numpy(dtype=float) - val_base_pred,
    )

    train_correction_mask = train_df["upward_spike_label"].to_numpy(dtype=bool)
    val_correction_mask = val_df["upward_spike_label"].to_numpy(dtype=bool)

    if train_correction_mask.sum() < 100:
        raise ValueError("Too few upward-spike rows for correction model.")

    if val_correction_mask.sum() < 100:
        raise ValueError("Too few validation upward-spike rows for correction model.")

    correction_mean, correction_std = fit_target_scaler(
        train_correction_target[train_correction_mask].astype(np.float32)
    )

    y_train_correction = transform_target(
        train_correction_target[train_correction_mask].astype(np.float32),
        correction_mean,
        correction_std,
    )

    y_val_correction = transform_target(
        val_correction_target[val_correction_mask].astype(np.float32),
        correction_mean,
        correction_std,
    )

    correction_train_weights = train_df.loc[
        train_correction_mask,
        "sample_weight",
    ].to_numpy(dtype=np.float32)

    correction_val_weights = np.ones(val_correction_mask.sum(), dtype=np.float32)

    correction_train_loader = make_regression_loader(
        X_train[train_correction_mask],
        train_point[train_correction_mask],
        y_train_correction,
        correction_train_weights,
        BATCH_SIZE,
        shuffle=True,
    )

    correction_val_loader = make_regression_loader(
        X_val[val_correction_mask],
        val_point[val_correction_mask],
        y_val_correction,
        correction_val_weights,
        BATCH_SIZE,
        shuffle=False,
    )

    correction_model = SmallTabularNet(
        n_numeric_features=len(feature_cols),
        n_points=n_points,
        point_embed_dim=POINT_EMBED_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT,
        output_dim=1,
    ).to(DEVICE)

    print("\nUpward correction model:")
    print(correction_model)

    print("\n==============================")
    print("Training upward correction model")
    print("==============================")

    correction_model = train_regressor(
        correction_model,
        correction_train_loader,
        correction_val_loader,
        name="upward_correction_model",
    )

    val_correction_scaled = predict_regressor(correction_model, val_predict_loader)
    test_correction_scaled = predict_regressor(correction_model, test_predict_loader)

    val_correction_pred = inverse_transform_target(
        val_correction_scaled,
        correction_mean,
        correction_std,
    )

    test_correction_pred = inverse_transform_target(
        test_correction_scaled,
        correction_mean,
        correction_std,
    )

    # Correction must be nonnegative.
    val_correction_pred = np.clip(val_correction_pred, 0, None)
    test_correction_pred = np.clip(test_correction_pred, 0, None)

    # ========================================================
    # 4) TUNE GATED CORRECTION ON VALIDATION
    # ========================================================
    best_gate_threshold, best_correction_scale = tune_correction_gate(
        val_df,
        val_base_pred,
        val_correction_pred,
        val_upward_prob,
    )

    with open(OUTPUT_DIR / "gate_config.json", "w") as f:
        json.dump(
            {
                "best_gate_threshold": best_gate_threshold,
                "best_correction_scale": best_correction_scale,
            },
            f,
            indent=2,
        )

    val_gate = np.where(
        val_upward_prob >= best_gate_threshold,
        np.clip(val_upward_prob * best_correction_scale, 0.0, 1.0),
        0.0,
    )

    test_gate = np.where(
        test_upward_prob >= best_gate_threshold,
        np.clip(test_upward_prob * best_correction_scale, 0.0, 1.0),
        0.0,
    )

    val_final_pred = np.clip(
        val_base_pred + val_gate * val_correction_pred,
        0,
        None,
    )

    test_final_pred = np.clip(
        test_base_pred + test_gate * test_correction_pred,
        0,
        None,
    )

    # ========================================================
    # METRICS
    # ========================================================
    y_val_true = val_df[TARGET_COL].to_numpy(dtype=float)
    y_test_true = test_df[TARGET_COL].to_numpy(dtype=float)

    val_persistence = val_df["no2"].to_numpy(dtype=float)
    test_persistence = test_df["no2"].to_numpy(dtype=float)

    val_base_metrics = evaluate(y_val_true, val_base_pred)
    test_base_metrics = evaluate(y_test_true, test_base_pred)

    val_final_metrics = evaluate(y_val_true, val_final_pred)
    test_final_metrics = evaluate(y_test_true, test_final_pred)

    val_persistence_metrics = evaluate(y_val_true, val_persistence)
    test_persistence_metrics = evaluate(y_test_true, test_persistence)

    print_metrics("Validation metrics - base model", val_base_metrics)
    print_metrics("Test metrics - base model", test_base_metrics)

    print_metrics("Validation metrics - final upward-corrected model", val_final_metrics)
    print_metrics("Test metrics - final upward-corrected model", test_final_metrics)

    print_metrics("Validation metrics - persistence", val_persistence_metrics)
    print_metrics("Test metrics - persistence", test_persistence_metrics)

    val_cls_true = val_df["upward_spike_label"].to_numpy(dtype=int)
    test_cls_true = test_df["upward_spike_label"].to_numpy(dtype=int)

    val_cls_pred_05 = (val_upward_prob >= 0.5).astype(int)
    test_cls_pred_05 = (test_upward_prob >= 0.5).astype(int)

    val_cls_metrics = classifier_metrics(val_cls_true, val_cls_pred_05, val_upward_prob)
    test_cls_metrics = classifier_metrics(test_cls_true, test_cls_pred_05, test_upward_prob)

    print_metrics("Validation upward-spike classifier metrics at p>=0.5", val_cls_metrics)
    print_metrics("Test upward-spike classifier metrics at p>=0.5", test_cls_metrics)

    metrics_df = pd.DataFrame([
        {"split": "val", "model": "base_residual", **val_base_metrics},
        {"split": "test", "model": "base_residual", **test_base_metrics},
        {"split": "val", "model": "upward_corrected", **val_final_metrics},
        {"split": "test", "model": "upward_corrected", **test_final_metrics},
        {"split": "val", "model": "persistence", **val_persistence_metrics},
        {"split": "test", "model": "persistence", **test_persistence_metrics},
    ])

    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    classifier_metrics_df = pd.DataFrame([
        {"split": "val", **val_cls_metrics},
        {"split": "test", **test_cls_metrics},
    ])

    classifier_metrics_df.to_csv(OUTPUT_DIR / "classifier_metrics.csv", index=False)

    # ========================================================
    # SAVE PREDICTIONS AND DIAGNOSTICS
    # ========================================================
    keep_cols = [
        "date",
        "target_date",
        "grid_id",
        TARGET_COL,
        "no2",
        "residual_target",
        "upward_spike_label",
        "extreme_upward_label",
        "abs_target_change",
    ]

    for c in ["month", "lat", "lon", "pop_density", "elevation", "slope"]:
        if c in test_df.columns and c not in keep_cols:
            keep_cols.append(c)

    test_predictions = test_df[keep_cols].copy()

    test_predictions["pred_persistence"] = test_persistence

    test_predictions["pred_base"] = test_base_pred
    test_predictions["base_residual_pred"] = test_base_resid

    test_predictions["upward_spike_prob"] = test_upward_prob
    test_predictions["correction_gate"] = test_gate
    test_predictions["correction_pred"] = test_correction_pred

    test_predictions["pred_final"] = test_final_pred

    test_predictions = add_eval_slices(test_predictions)

    test_predictions.to_csv(
        OUTPUT_DIR / "test_predictions_upward_corrected.csv",
        index=False,
    )

    group_metrics(test_predictions, "target_quantile").to_csv(
        OUTPUT_DIR / "metrics_by_target_quantile.csv",
        index=False,
    )

    group_metrics(test_predictions, "abs_change_quantile").to_csv(
        OUTPUT_DIR / "metrics_by_abs_change_quantile.csv",
        index=False,
    )

    if "season" in test_predictions.columns:
        group_metrics(test_predictions, "season").to_csv(
            OUTPUT_DIR / "metrics_by_season.csv",
            index=False,
        )

    worst = test_predictions.sort_values("abs_error_final", ascending=False).head(500)
    worst.to_csv(
        OUTPUT_DIR / "worst_500_upward_corrected_predictions.csv",
        index=False,
    )

    config = {
        "input_csv": str(INPUT_CSV),
        "target_col": TARGET_COL,
        "point_code_col": POINT_CODE_COL,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_dims": HIDDEN_DIMS,
        "dropout": DROPOUT,
        "point_embed_dim": POINT_EMBED_DIM,
        "n_numeric_features": len(feature_cols),
        "n_points": n_points,
        "thresholds": thresholds,
        "base_target_scaling": {
            "mean": base_mean,
            "std": base_std,
        },
        "correction_target_scaling": {
            "mean": correction_mean,
            "std": correction_std,
        },
        "gate": {
            "best_gate_threshold": best_gate_threshold,
            "best_correction_scale": best_correction_scale,
        },
        "use_base_sample_weights": USE_BASE_SAMPLE_WEIGHTS,
    }

    with open(OUTPUT_DIR / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nSaved:")
    print("Metrics:", (OUTPUT_DIR / "metrics.csv").resolve())
    print("Classifier metrics:", (OUTPUT_DIR / "classifier_metrics.csv").resolve())
    print("Predictions:", (OUTPUT_DIR / "test_predictions_upward_corrected.csv").resolve())
    print("Worst cases:", (OUTPUT_DIR / "worst_500_upward_corrected_predictions.csv").resolve())
    print("Gate tuning:", (OUTPUT_DIR / "correction_gate_tuning.csv").resolve())
    print("Model config:", (OUTPUT_DIR / "model_config.json").resolve())


if __name__ == "__main__":
    main()
