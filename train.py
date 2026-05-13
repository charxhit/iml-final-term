from pathlib import Path
import json
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIG
# ============================================================
INPUT_CSV = Path("india_no2_preprocessed_nn/model_ready_nn_dataset.csv")
FEATURE_META_JSON = Path("india_no2_preprocessed_nn/nn_feature_columns.json")

OUTPUT_DIR = Path("india_no2_nn_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_no2_t_plus_1"
POINT_CODE_COL = "grid_id_code"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

RANDOM_SEED = 42

BATCH_SIZE = 4096
EPOCHS = 80
PATIENCE = 8
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-3

HIDDEN_DIMS = [128, 64]
DROPOUT = 0.25
POINT_EMBED_DIM = 8

# Residual learning:
# Model predicts target_no2_t_plus_1 - no2,
# then final prediction = no2 + predicted_residual.
USE_RESIDUAL_TARGET = True

# Set this to a number like 500_000 for fast debugging.
# Keep as None for full training.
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
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "smape": smape(y_true, y_pred),
    }


# ============================================================
# DATA SPLIT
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
    """
    For residual training, both target_no2_t_plus_1 and current-day no2
    must be finite.

    Do not impute these target-side values.
    """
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


def get_feature_columns(df: pd.DataFrame):
    if FEATURE_META_JSON.exists():
        with open(FEATURE_META_JSON, "r") as f:
            meta = json.load(f)

        numeric_cols = meta["numeric_feature_cols"]
        numeric_cols = [c for c in numeric_cols if c in df.columns]

    else:
        non_features = {
            "date",
            "target_date",
            "grid_id",
            POINT_CODE_COL,
            TARGET_COL,
        }

        numeric_cols = [
            c for c in df.columns
            if c not in non_features
            and pd.api.types.is_numeric_dtype(df[c])
        ]

    # Remove columns with no observed values at all.
    # Otherwise SimpleImputer drops them and the NN input dimension mismatches.
    all_missing_cols = [c for c in numeric_cols if df[c].notna().sum() == 0]

    if all_missing_cols:
        print("\nDropping all-missing numeric columns:")
        for c in all_missing_cols:
            print("  ", c)

    numeric_cols = [c for c in numeric_cols if c not in all_missing_cols]

    return numeric_cols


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
# PREPROCESSORS
# ============================================================
def fit_transform_numeric(train_df, val_df, test_df, feature_cols):
    # Drop columns that are all-missing in the training split specifically.
    # This is the split used to fit the imputer.
    all_missing_train_cols = [
        c for c in feature_cols
        if train_df[c].notna().sum() == 0
    ]

    if all_missing_train_cols:
        print("\nDropping columns that are all-missing in TRAIN:")
        for c in all_missing_train_cols:
            print("  ", c)

    feature_cols = [c for c in feature_cols if c not in all_missing_train_cols]

    # Convert inf/-inf to NaN so the imputer can handle them.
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
            f"Feature mismatch after imputation: "
            f"expected {len(feature_cols)} columns, got {X_train_imp.shape[1]}"
        )

    X_train = scaler.fit_transform(X_train_imp)
    X_val = scaler.transform(X_val_imp)
    X_test = scaler.transform(X_test_imp)

    if not np.isfinite(X_train).all():
        raise ValueError("X_train contains NaN/inf after imputation/scaling.")

    if not np.isfinite(X_val).all():
        raise ValueError("X_val contains NaN/inf after imputation/scaling.")

    if not np.isfinite(X_test).all():
        raise ValueError("X_test contains NaN/inf after imputation/scaling.")

    joblib.dump(imputer, OUTPUT_DIR / "numeric_imputer.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "numeric_scaler.joblib")

    with open(OUTPUT_DIR / "final_used_numeric_features.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        feature_cols,
    )


def scale_targets(y_train, y_val, y_test):
    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    if not np.isfinite(y_train).all():
        bad = np.sum(~np.isfinite(y_train))
        raise ValueError(f"y_train contains {bad} NaN/inf values.")

    if not np.isfinite(y_val).all():
        bad = np.sum(~np.isfinite(y_val))
        raise ValueError(f"y_val contains {bad} NaN/inf values.")

    if not np.isfinite(y_test).all():
        bad = np.sum(~np.isfinite(y_test))
        raise ValueError(f"y_test contains {bad} NaN/inf values.")

    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))

    if not np.isfinite(y_mean) or not np.isfinite(y_std):
        raise ValueError(f"Bad target scaling stats: mean={y_mean}, std={y_std}")

    if y_std == 0:
        y_std = 1.0

    y_train_scaled = (y_train - y_mean) / y_std
    y_val_scaled = (y_val - y_mean) / y_std
    y_test_scaled = (y_test - y_mean) / y_std

    target_stats = {
        "target_mean": y_mean,
        "target_std": y_std,
        "use_residual_target": USE_RESIDUAL_TARGET,
    }

    with open(OUTPUT_DIR / "target_scaling.json", "w") as f:
        json.dump(target_stats, f, indent=2)

    return (
        y_train_scaled.astype(np.float32),
        y_val_scaled.astype(np.float32),
        y_test_scaled.astype(np.float32),
        y_mean,
        y_std,
    )


def inverse_scale_target(y_scaled, y_mean, y_std):
    return y_scaled * y_std + y_mean


def make_loader(X_num, point_codes, y, batch_size, shuffle):
    dataset = TensorDataset(
        torch.tensor(X_num, dtype=torch.float32),
        torch.tensor(point_codes, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32).view(-1, 1),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# MODEL
# ============================================================
class TabularNO2NN(nn.Module):
    def __init__(
        self,
        n_numeric_features: int,
        n_points: int,
        point_embed_dim: int = 8,
        hidden_dims=None,
        dropout: float = 0.25,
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

        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x_num, point_code):
        point_emb = self.point_embedding(point_code)
        x = torch.cat([x_num, point_emb], dim=1)
        return self.net(x)

# ============================================================
# TRAINING
# ============================================================
def run_one_epoch(model, loader, optimizer, criterion, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    n_obs = 0

    for x_num, point_code, y in loader:
        x_num = x_num.to(DEVICE)
        point_code = point_code.to(DEVICE)
        y = y.to(DEVICE)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            pred = model(x_num, point_code)
            loss = criterion(pred, y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Loss became NaN/inf. Check target values, input features, "
                    "residual construction, and learning rate."
                )

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        batch_n = x_num.size(0)
        total_loss += float(loss.item()) * batch_n
        n_obs += batch_n

    return total_loss / max(n_obs, 1)


def predict_scaled(model, loader):
    model.eval()
    preds = []

    with torch.no_grad():
        for x_num, point_code, _ in loader:
            x_num = x_num.to(DEVICE)
            point_code = point_code.to(DEVICE)

            pred = model(x_num, point_code)
            preds.append(pred.cpu().numpy().reshape(-1))

    return np.concatenate(preds)


def train_model(model, train_loader, val_loader, n_numeric_features):
    criterion = nn.SmoothL1Loss(beta=0.25)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    history = []

    best_path = OUTPUT_DIR / "best_no2_mlp.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            train=True,
        )

        val_loss = run_one_epoch(
            model,
            val_loader,
            optimizer=None,
            criterion=criterion,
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
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "n_numeric_features": n_numeric_features,
                    "n_points": model.point_embedding.num_embeddings,
                    "point_embed_dim": model.point_embedding.embedding_dim,
                    "hidden_dims": HIDDEN_DIMS,
                    "dropout": DROPOUT,
                    "use_residual_target": USE_RESIDUAL_TARGET,
                },
                best_path,
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    if best_epoch == -1:
        raise RuntimeError("No valid best model was saved. Check training/validation loss.")

    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    return model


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

    df = df[df[TARGET_COL].notna()].copy()

    if POINT_CODE_COL not in df.columns:
        raise ValueError(
            f"Missing {POINT_CODE_COL}. Run preprocess_for_nn.py first."
        )

    feature_cols = get_feature_columns(df)

    train_df, val_df, test_df = chronological_split(df)

    # This is required for residual learning:
    # residual = target_no2_t_plus_1 - no2
    #
    # It is also safe for direct-target learning because target and current no2
    # are both core supervised columns.
    train_df = filter_finite_supervised_rows(train_df, "Train")
    val_df = filter_finite_supervised_rows(val_df, "Val")
    test_df = filter_finite_supervised_rows(test_df, "Test")

    train_df = maybe_subsample_train(train_df)

    print("\nRows:")
    print("Train:", len(train_df))
    print("Val:  ", len(val_df))
    print("Test: ", len(test_df))

    print("\nDate ranges:")
    print("Train:", train_df["date"].min(), "->", train_df["date"].max())
    print("Val:  ", val_df["date"].min(), "->", val_df["date"].max())
    print("Test: ", test_df["date"].min(), "->", test_df["date"].max())

    print("\nNumeric feature count:", len(feature_cols))

    with open(OUTPUT_DIR / "used_numeric_features.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    X_train, X_val, X_test, feature_cols = fit_transform_numeric(
        train_df,
        val_df,
        test_df,
        feature_cols,
    )

    print("\nFinal numeric feature count after dropping unusable columns:", len(feature_cols))

    if USE_RESIDUAL_TARGET:
        train_target = (
            train_df[TARGET_COL].to_numpy(dtype=np.float32)
            - train_df["no2"].to_numpy(dtype=np.float32)
        )

        val_target = (
            val_df[TARGET_COL].to_numpy(dtype=np.float32)
            - val_df["no2"].to_numpy(dtype=np.float32)
        )

        test_target = (
            test_df[TARGET_COL].to_numpy(dtype=np.float32)
            - test_df["no2"].to_numpy(dtype=np.float32)
        )

        print("\nResidual target stats before scaling:")
        print("Train residual mean:", float(np.mean(train_target)))
        print("Train residual std: ", float(np.std(train_target)))
        print("Train residual min: ", float(np.min(train_target)))
        print("Train residual max: ", float(np.max(train_target)))

    else:
        train_target = train_df[TARGET_COL].to_numpy(dtype=np.float32)
        val_target = val_df[TARGET_COL].to_numpy(dtype=np.float32)
        test_target = test_df[TARGET_COL].to_numpy(dtype=np.float32)

        print("\nDirect target stats before scaling:")
        print("Train target mean:", float(np.mean(train_target)))
        print("Train target std: ", float(np.std(train_target)))
        print("Train target min: ", float(np.min(train_target)))
        print("Train target max: ", float(np.max(train_target)))

    y_train, y_val, y_test, y_mean, y_std = scale_targets(
        train_target,
        val_target,
        test_target,
    )

    train_point_codes = train_df[POINT_CODE_COL].to_numpy(dtype=np.int64)
    val_point_codes = val_df[POINT_CODE_COL].to_numpy(dtype=np.int64)
    test_point_codes = test_df[POINT_CODE_COL].to_numpy(dtype=np.int64)

    n_points = int(df[POINT_CODE_COL].max()) + 1

    train_loader = make_loader(
        X_train,
        train_point_codes,
        y_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = make_loader(
        X_val,
        val_point_codes,
        y_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = make_loader(
        X_test,
        test_point_codes,
        y_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = TabularNO2NN(
        n_numeric_features=len(feature_cols),
        n_points=n_points,
        point_embed_dim=POINT_EMBED_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT,
    ).to(DEVICE)

    print("\nModel:")
    print(model)

    model = train_model(
        model,
        train_loader,
        val_loader,
        n_numeric_features=len(feature_cols),
    )

    val_pred_scaled = predict_scaled(model, val_loader)
    test_pred_scaled = predict_scaled(model, test_loader)

    val_model_output = inverse_scale_target(val_pred_scaled, y_mean, y_std)
    test_model_output = inverse_scale_target(test_pred_scaled, y_mean, y_std)

    if USE_RESIDUAL_TARGET:
        val_pred = val_df["no2"].to_numpy(dtype=float) + val_model_output
        test_pred = test_df["no2"].to_numpy(dtype=float) + test_model_output
    else:
        val_pred = val_model_output
        test_pred = test_model_output

    val_pred = np.clip(val_pred, 0, None)
    test_pred = np.clip(test_pred, 0, None)

    y_val_true = val_df[TARGET_COL].to_numpy(dtype=float)
    y_test_true = test_df[TARGET_COL].to_numpy(dtype=float)

    val_metrics = evaluate(y_val_true, val_pred)
    test_metrics = evaluate(y_test_true, test_pred)

    print("\nValidation metrics")
    for k, v in val_metrics.items():
        print(f"{k}: {v:.6f}")

    print("\nTest metrics")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.6f}")

    # Persistence baseline:
    # tomorrow's NO2 = today's NO2
    val_persistence = val_df["no2"].to_numpy(dtype=float)
    test_persistence = test_df["no2"].to_numpy(dtype=float)

    val_persistence_metrics = evaluate(y_val_true, val_persistence)
    test_persistence_metrics = evaluate(y_test_true, test_persistence)

    print("\nValidation persistence baseline")
    for k, v in val_persistence_metrics.items():
        print(f"{k}: {v:.6f}")

    print("\nTest persistence baseline")
    for k, v in test_persistence_metrics.items():
        print(f"{k}: {v:.6f}")

    metrics_df = pd.DataFrame([
        {"split": "val", "model": "neural_net", **val_metrics},
        {"split": "test", "model": "neural_net", **test_metrics},
        {"split": "val", "model": "persistence", **val_persistence_metrics},
        {"split": "test", "model": "persistence", **test_persistence_metrics},
    ])

    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    test_predictions = test_df[["date", "target_date", "grid_id", TARGET_COL, "no2"]].copy()
    test_predictions["pred_no2_t_plus_1"] = test_pred
    test_predictions["pred_persistence"] = test_persistence

    if USE_RESIDUAL_TARGET:
        test_predictions["predicted_residual"] = test_model_output

    test_predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    print("\nSaved:")
    print("Model:", (OUTPUT_DIR / "best_no2_mlp.pt").resolve())
    print("Metrics:", (OUTPUT_DIR / "metrics.csv").resolve())
    print("Test predictions:", (OUTPUT_DIR / "test_predictions.csv").resolve())
    print("Training history:", (OUTPUT_DIR / "training_history.csv").resolve())


if __name__ == "__main__":
    main()