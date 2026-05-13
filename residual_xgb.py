from pathlib import Path
import json
import random
import warnings

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# CONFIG
# ============================================================
# Use the spike-preprocessed dataset because it already contains:
# - clean full panel rows
# - spatial neighbor features
# - anomaly features
# - target_no2_t_plus_1
# - actual_no2_change_t_plus_1
INPUT_CSV = Path("india_no2_preprocessed_spike/model_ready_spike_dataset.csv")

OUTPUT_DIR = Path("india_no2_tcn_residual_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_no2_t_plus_1"
RESIDUAL_COL = "actual_no2_change_t_plus_1"
POINT_CODE_COL = "grid_id_code"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

RANDOM_SEED = 42

# Sequence length: past 30 days ending at day t predicts target at t+1.
SEQ_LEN = 30

# Training settings.
BATCH_SIZE = 2048
EPOCHS = 60
PATIENCE = 10
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0

# Windows + large numpy arrays on Windows usually behave better with 0 workers.
# Increase only if you know your RAM can handle worker copies.
NUM_WORKERS = 0

# TCN architecture.
TCN_CHANNELS = [64, 64, 128, 128]
TCN_KERNEL_SIZE = 3
TCN_DROPOUT = 0.15

STATIC_HIDDEN_DIM = 32
GRID_EMBED_DIM = 16
HEAD_HIDDEN_DIMS = [128, 64]
HEAD_DROPOUT = 0.20

# Loss weighting for rare large residuals.
# This is different from your old flat MLP experiment: here the model sees sequences,
# so weighting may help once the architecture has access to temporal shape.
USE_WEIGHTED_LOSS = True
UP_RESIDUAL_QUANTILE = 0.90
DOWN_RESIDUAL_QUANTILE = 0.10
UP_RESIDUAL_WEIGHT = 3.0
DOWN_RESIDUAL_WEIGHT = 1.5
NORMAL_RESIDUAL_WEIGHT = 1.0

# Pick final checkpoint by validation RMSE on final NO2 prediction.
# Options: "val_loss", "val_rmse", "val_weighted_mae", "val_spike_mae"
MODEL_SELECTION_METRIC = "val_rmse"

CLIP_PREDICTIONS_AT_ZERO = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# FEATURE CONFIG
# ============================================================
# Dynamic features are read as a sequence: [t-SEQ_LEN+1, ..., t].
# These should be day-t available features only. Do NOT include target or residual.
CANDIDATE_DYNAMIC_FEATURES = [
    # Core pollutant + weather.
    "no2",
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
    "wind_dir_sin",
    "wind_dir_cos",

    # Calendar/time regime as sequence covariates.
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
    "is_winter",
    "is_pre_monsoon",
    "is_monsoon",
    "is_post_monsoon",

    # Spatial neighborhood signal at each day.
    "spatial_no2_knn3_wmean",
    "spatial_no2_knn5_wmean",
    "spatial_no2_knn10_wmean",

    # Current-day anomaly features created by spike preprocessing.
    # These are allowed because they use only information up to day t.
    "no2_delta_1",
    "no2_delta_2",
    "no2_delta_3",
    "no2_delta_7",
    "no2_accel_1",
    "no2_vs_roll_mean_3",
    "no2_vs_roll_mean_7",
    "no2_vs_roll_mean_14",
    "no2_vs_roll_max_3",
    "no2_vs_roll_max_7",
    "no2_vs_roll_max_14",
    "no2_drop_from_roll_max_3",
    "no2_drop_from_roll_max_7",
    "no2_drop_from_roll_max_14",
    "no2_spatial_anomaly_knn5",
    "no2_spatial_anomaly_knn10",
    "no2_spatial_ratio_knn5",
    "no2_spatial_ratio_knn10",
    "wind_speed_delta_1",
    "wind_vector_delta_1",
]

# Static / slowly changing features for the point.
CANDIDATE_STATIC_FEATURES = [
    "lat",
    "lon",
    "abs_lat",
    "lat_bin_5deg",
    "lon_bin_5deg",
    "elevation",
    "slope",
    "pop_density",
    "log_pop_density",
]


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


def evaluate_predictions(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "smape": smape(y_true, y_pred),
    }


def clip_pred(arr):
    arr = np.asarray(arr, dtype=float)

    if CLIP_PREDICTIONS_AT_ZERO:
        arr = np.clip(arr, 0, None)

    return arr


# ============================================================
# DATA LOADING / SPLITTING
# ============================================================
def chronological_split_dates(df: pd.DataFrame):
    split_date_col = "target_date" if "target_date" in df.columns else "date"
    unique_dates = np.array(sorted(df[split_date_col].dropna().unique()))
    n = len(unique_dates)

    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    return train_dates, val_dates, test_dates, split_date_col


def choose_features(df: pd.DataFrame):
    dynamic_features = [c for c in CANDIDATE_DYNAMIC_FEATURES if c in df.columns]
    static_features = [c for c in CANDIDATE_STATIC_FEATURES if c in df.columns]

    missing_dynamic = [c for c in CANDIDATE_DYNAMIC_FEATURES if c not in df.columns]
    missing_static = [c for c in CANDIDATE_STATIC_FEATURES if c not in df.columns]

    print("\nDynamic sequence features:", len(dynamic_features))
    for c in dynamic_features:
        print("  ", c)

    if missing_dynamic:
        print("\nDynamic features not found and skipped:")
        for c in missing_dynamic:
            print("  ", c)

    print("\nStatic features:", len(static_features))
    for c in static_features:
        print("  ", c)

    if missing_static:
        print("\nStatic features not found and skipped:")
        for c in missing_static:
            print("  ", c)

    if not dynamic_features:
        raise ValueError("No dynamic features found. Check preprocessing output columns.")

    if not static_features:
        raise ValueError("No static features found. Check preprocessing output columns.")

    return dynamic_features, static_features


def load_and_prepare_dataframe():
    print("Loading:", INPUT_CSV.resolve())

    df = pd.read_csv(INPUT_CSV)

    df["date"] = pd.to_datetime(df["date"])

    if "target_date" in df.columns:
        df["target_date"] = pd.to_datetime(df["target_date"])
    else:
        df["target_date"] = df["date"] + pd.Timedelta(days=1)

    if RESIDUAL_COL not in df.columns:
        df[RESIDUAL_COL] = df[TARGET_COL] - df["no2"]

    required = ["date", "target_date", "grid_id", POINT_CODE_COL, "no2", TARGET_COL, RESIDUAL_COL]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    # Defensive numeric conversion.
    for c in df.columns:
        if c not in ["date", "target_date", "grid_id"]:
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    print("Rows:", len(df))
    print("Date range:", df["date"].min(), "->", df["date"].max())
    print("Unique points:", df["grid_id"].nunique())

    return df


# ============================================================
# PANEL ARRAYS
# ============================================================
def make_panel_arrays(df, dynamic_features, static_features):
    """
    Creates dense arrays:
      dynamic_values: [n_grid, n_dates, n_dynamic_features]
      target:         [n_grid, n_dates]
      residual:       [n_grid, n_dates]
      no2:            [n_grid, n_dates]
      static_values:  [n_grid, n_static_features]

    Missing feature values stay as NaN. The Dataset handles imputation and masks.
    """
    grid_ids = np.array(sorted(df["grid_id"].dropna().unique()))
    dates = np.array(sorted(df["date"].dropna().unique()))

    n_grid = len(grid_ids)
    n_dates = len(dates)
    n_dyn = len(dynamic_features)
    n_static = len(static_features)

    print("\nBuilding panel arrays...")
    print("n_grid:", n_grid)
    print("n_dates:", n_dates)
    print("n_dynamic_features:", n_dyn)
    print("n_static_features:", n_static)

    grid_to_idx = {gid: i for i, gid in enumerate(grid_ids)}
    date_to_idx = {d: i for i, d in enumerate(dates)}

    g_idx = df["grid_id"].map(grid_to_idx).to_numpy(dtype=np.int32)
    t_idx = df["date"].map(date_to_idx).to_numpy(dtype=np.int32)

    dynamic_values = np.full((n_grid, n_dates, n_dyn), np.nan, dtype=np.float32)

    for j, c in enumerate(dynamic_features):
        vals = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        dynamic_values[g_idx, t_idx, j] = vals

    no2_mat = np.full((n_grid, n_dates), np.nan, dtype=np.float32)
    target_mat = np.full((n_grid, n_dates), np.nan, dtype=np.float32)
    residual_mat = np.full((n_grid, n_dates), np.nan, dtype=np.float32)
    point_code_mat = np.full((n_grid, n_dates), -1, dtype=np.int64)

    no2_mat[g_idx, t_idx] = pd.to_numeric(df["no2"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    target_mat[g_idx, t_idx] = pd.to_numeric(df[TARGET_COL], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    residual_mat[g_idx, t_idx] = pd.to_numeric(df[RESIDUAL_COL], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    point_code_mat[g_idx, t_idx] = pd.to_numeric(df[POINT_CODE_COL], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)

    # Static values: first finite value per grid. If none, NaN.
    static_values = np.full((n_grid, n_static), np.nan, dtype=np.float32)

    for i, gid in enumerate(grid_ids):
        sub = df[df["grid_id"] == gid]
        for j, c in enumerate(static_features):
            vals = pd.to_numeric(sub[c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) > 0:
                static_values[i, j] = np.float32(vals.iloc[0])

    # One point code per grid.
    point_codes = np.full(n_grid, -1, dtype=np.int64)
    for i, gid in enumerate(grid_ids):
        vals = point_code_mat[i]
        vals = vals[vals >= 0]
        if len(vals) == 0:
            raise ValueError(f"No valid point code for grid_id={gid}")
        point_codes[i] = int(vals[0])

    # target_date for each current date.
    target_dates = pd.to_datetime(dates) + pd.Timedelta(days=1)
    target_dates_np = np.array(target_dates)

    panel = {
        "grid_ids": grid_ids,
        "dates": dates,
        "target_dates": target_dates_np,
        "dynamic_values": dynamic_values,
        "static_values": static_values,
        "no2_mat": no2_mat,
        "target_mat": target_mat,
        "residual_mat": residual_mat,
        "point_codes": point_codes,
        "dynamic_features": dynamic_features,
        "static_features": static_features,
    }

    print("Finished panel arrays.")

    return panel


def make_sample_indices(panel, train_dates, val_dates, test_dates):
    no2 = panel["no2_mat"]
    target = panel["target_mat"]
    residual = panel["residual_mat"]
    target_dates = panel["target_dates"]

    n_grid, n_dates = no2.shape

    finite_supervised = (
        np.isfinite(no2)
        & np.isfinite(target)
        & np.isfinite(residual)
        & (no2 >= 0)
        & (target >= 0)
    )

    enough_history = np.zeros(n_dates, dtype=bool)
    enough_history[SEQ_LEN - 1:] = True

    target_dates_pd = pd.to_datetime(target_dates)
    target_dates_set_array = np.array(target_dates_pd)

    train_date_mask = np.array([d in train_dates for d in target_dates_set_array], dtype=bool)
    val_date_mask = np.array([d in val_dates for d in target_dates_set_array], dtype=bool)
    test_date_mask = np.array([d in test_dates for d in target_dates_set_array], dtype=bool)

    train_mask = finite_supervised & enough_history[None, :] & train_date_mask[None, :]
    val_mask = finite_supervised & enough_history[None, :] & val_date_mask[None, :]
    test_mask = finite_supervised & enough_history[None, :] & test_date_mask[None, :]

    train_samples = np.argwhere(train_mask).astype(np.int32)
    val_samples = np.argwhere(val_mask).astype(np.int32)
    test_samples = np.argwhere(test_mask).astype(np.int32)

    print("\nSample counts after sequence construction:")
    print("Train:", len(train_samples))
    print("Val:  ", len(val_samples))
    print("Test: ", len(test_samples))

    if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
        raise RuntimeError("One split has zero samples. Check date split or SEQ_LEN.")

    return train_samples, val_samples, test_samples


# ============================================================
# SCALING / IMPUTATION STATS
# ============================================================
def compute_scaling_stats(panel, train_samples):
    dyn = panel["dynamic_values"]
    static = panel["static_values"]
    residual = panel["residual_mat"]

    train_g = train_samples[:, 0]
    train_t = train_samples[:, 1]

    # Dynamic stats over all windows in train samples.
    # This collects training windows; memory is okay for ~1M x 30 x ~40 only if not concatenated.
    # So we accumulate sums/counts without materializing all windows at once.
    n_dyn = dyn.shape[-1]
    sum_dyn = np.zeros(n_dyn, dtype=np.float64)
    sumsq_dyn = np.zeros(n_dyn, dtype=np.float64)
    count_dyn = np.zeros(n_dyn, dtype=np.float64)

    chunk = 20000
    for start in range(0, len(train_samples), chunk):
        part = train_samples[start:start + chunk]
        windows = np.stack([
            dyn[g, t - SEQ_LEN + 1:t + 1, :]
            for g, t in part
        ], axis=0).astype(np.float32)

        finite = np.isfinite(windows)
        vals = np.where(finite, windows, 0.0).astype(np.float64)

        sum_dyn += vals.sum(axis=(0, 1))
        sumsq_dyn += (vals ** 2).sum(axis=(0, 1))
        count_dyn += finite.sum(axis=(0, 1))

    dyn_mean = np.divide(sum_dyn, count_dyn, out=np.zeros_like(sum_dyn), where=count_dyn > 0)
    dyn_var = np.divide(sumsq_dyn, count_dyn, out=np.zeros_like(sumsq_dyn), where=count_dyn > 0) - dyn_mean ** 2
    dyn_std = np.sqrt(np.maximum(dyn_var, 1e-12))

    dyn_median = np.zeros(n_dyn, dtype=np.float64)
    # Median is more expensive; approximate by using training dates only, not all repeated windows.
    train_time_unique = np.unique(train_t)
    train_dyn_flat = dyn[:, train_time_unique, :].reshape(-1, n_dyn)
    dyn_median = np.nanmedian(train_dyn_flat, axis=0)
    dyn_median = np.where(np.isfinite(dyn_median), dyn_median, dyn_mean)
    dyn_median = np.where(np.isfinite(dyn_median), dyn_median, 0.0)

    # Static stats over train grids.
    train_grid_unique = np.unique(train_g)
    train_static = static[train_grid_unique]

    static_mean = np.nanmean(train_static, axis=0)
    static_std = np.nanstd(train_static, axis=0)
    static_median = np.nanmedian(train_static, axis=0)

    static_mean = np.where(np.isfinite(static_mean), static_mean, 0.0)
    static_std = np.where(np.isfinite(static_std) & (static_std > 0), static_std, 1.0)
    static_median = np.where(np.isfinite(static_median), static_median, static_mean)

    # Target scaling on train residuals only.
    train_resid = residual[train_g, train_t].astype(np.float64)
    y_mean = float(np.mean(train_resid))
    y_std = float(np.std(train_resid))
    if not np.isfinite(y_std) or y_std == 0:
        y_std = 1.0

    up_thr = float(np.quantile(train_resid, UP_RESIDUAL_QUANTILE))
    down_thr = float(np.quantile(train_resid, DOWN_RESIDUAL_QUANTILE))

    stats = {
        "dyn_mean": dyn_mean.astype(np.float32),
        "dyn_std": dyn_std.astype(np.float32),
        "dyn_median": dyn_median.astype(np.float32),
        "static_mean": static_mean.astype(np.float32),
        "static_std": static_std.astype(np.float32),
        "static_median": static_median.astype(np.float32),
        "target_mean": y_mean,
        "target_std": y_std,
        "up_residual_threshold": up_thr,
        "down_residual_threshold": down_thr,
    }

    print("\nScaling / target stats:")
    print("Residual train mean:", y_mean)
    print("Residual train std: ", y_std)
    print("Upper residual threshold:", up_thr)
    print("Lower residual threshold:", down_thr)

    serializable = {
        "dynamic_features": panel["dynamic_features"],
        "static_features": panel["static_features"],
        "seq_len": SEQ_LEN,
        "target_mean": y_mean,
        "target_std": y_std,
        "up_residual_quantile": UP_RESIDUAL_QUANTILE,
        "down_residual_quantile": DOWN_RESIDUAL_QUANTILE,
        "up_residual_threshold": up_thr,
        "down_residual_threshold": down_thr,
        "dyn_mean": stats["dyn_mean"].tolist(),
        "dyn_std": stats["dyn_std"].tolist(),
        "dyn_median": stats["dyn_median"].tolist(),
        "static_mean": stats["static_mean"].tolist(),
        "static_std": stats["static_std"].tolist(),
        "static_median": stats["static_median"].tolist(),
    }

    with open(OUTPUT_DIR / "tcn_scaling_stats.json", "w") as f:
        json.dump(serializable, f, indent=2)

    return stats


# ============================================================
# DATASET
# ============================================================
class NO2SequenceDataset(Dataset):
    def __init__(self, panel, samples, stats, return_meta=False):
        self.panel = panel
        self.samples = samples.astype(np.int32)
        self.stats = stats
        self.return_meta = return_meta

        self.dynamic_values = panel["dynamic_values"]
        self.static_values = panel["static_values"]
        self.no2_mat = panel["no2_mat"]
        self.target_mat = panel["target_mat"]
        self.residual_mat = panel["residual_mat"]
        self.point_codes = panel["point_codes"]
        self.grid_ids = panel["grid_ids"]
        self.dates = panel["dates"]
        self.target_dates = panel["target_dates"]

        self.dyn_mean = stats["dyn_mean"]
        self.dyn_std = stats["dyn_std"]
        self.dyn_median = stats["dyn_median"]
        self.static_mean = stats["static_mean"]
        self.static_std = stats["static_std"]
        self.static_median = stats["static_median"]
        self.y_mean = stats["target_mean"]
        self.y_std = stats["target_std"]
        self.up_thr = stats["up_residual_threshold"]
        self.down_thr = stats["down_residual_threshold"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, t = self.samples[idx]

        window = self.dynamic_values[g, t - SEQ_LEN + 1:t + 1, :].astype(np.float32)
        mask = ~np.isfinite(window)

        # Median-impute values, but append mask as extra channels so the TCN knows what was missing.
        window_imp = np.where(mask, self.dyn_median[None, :], window)
        window_scaled = (window_imp - self.dyn_mean[None, :]) / self.dyn_std[None, :]
        window_mask = mask.astype(np.float32)

        x_seq = np.concatenate([window_scaled, window_mask], axis=1).astype(np.float32)

        static = self.static_values[g].astype(np.float32)
        static_mask = ~np.isfinite(static)
        static_imp = np.where(static_mask, self.static_median, static)
        static_scaled = (static_imp - self.static_mean) / self.static_std
        x_static = np.concatenate([static_scaled, static_mask.astype(np.float32)], axis=0).astype(np.float32)

        residual = float(self.residual_mat[g, t])
        y_scaled = np.float32((residual - self.y_mean) / self.y_std)

        if USE_WEIGHTED_LOSS:
            weight = NORMAL_RESIDUAL_WEIGHT
            if residual >= self.up_thr:
                weight = UP_RESIDUAL_WEIGHT
            elif residual <= self.down_thr:
                weight = DOWN_RESIDUAL_WEIGHT
        else:
            weight = 1.0

        point_code = int(self.point_codes[g])
        current_no2 = np.float32(self.no2_mat[g, t])
        target = np.float32(self.target_mat[g, t])

        if self.return_meta:
            # DataLoader will collate these. Keep strings out for speed; use indices.
            return (
                torch.tensor(x_seq, dtype=torch.float32),
                torch.tensor(x_static, dtype=torch.float32),
                torch.tensor(point_code, dtype=torch.long),
                torch.tensor(y_scaled, dtype=torch.float32),
                torch.tensor(weight, dtype=torch.float32),
                torch.tensor(current_no2, dtype=torch.float32),
                torch.tensor(target, dtype=torch.float32),
                torch.tensor(g, dtype=torch.long),
                torch.tensor(t, dtype=torch.long),
            )

        return (
            torch.tensor(x_seq, dtype=torch.float32),
            torch.tensor(x_static, dtype=torch.float32),
            torch.tensor(point_code, dtype=torch.long),
            torch.tensor(y_scaled, dtype=torch.float32),
            torch.tensor(weight, dtype=torch.float32),
        )


# ============================================================
# MODEL
# ============================================================
class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.left_padding,
        )

    def forward(self, x):
        out = self.conv(x)
        if self.left_padding > 0:
            out = out[:, :, :-self.left_padding]
        return out


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()

        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        res = self.residual(x)

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act2(out)
        out = self.drop2(out)

        return out + res


class NO2TCNResidualModel(nn.Module):
    def __init__(
        self,
        seq_input_dim,
        static_input_dim,
        n_points,
        grid_embed_dim=16,
        tcn_channels=None,
        kernel_size=3,
        dropout=0.15,
        static_hidden_dim=32,
        head_hidden_dims=None,
        head_dropout=0.20,
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [64, 64, 128, 128]

        if head_hidden_dims is None:
            head_hidden_dims = [128, 64]

        self.grid_embedding = nn.Embedding(n_points, grid_embed_dim)

        blocks = []
        in_ch = seq_input_dim

        for i, out_ch in enumerate(tcn_channels):
            dilation = 2 ** i
            blocks.append(
                TCNBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_ch = out_ch

        self.tcn = nn.Sequential(*blocks)

        self.static_encoder = nn.Sequential(
            nn.Linear(static_input_dim, static_hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )

        head_in_dim = tcn_channels[-1] + static_hidden_dim + grid_embed_dim

        head_layers = []
        in_dim = head_in_dim

        for h in head_hidden_dims:
            head_layers.append(nn.Linear(in_dim, h))
            head_layers.append(nn.GELU())
            head_layers.append(nn.Dropout(head_dropout))
            in_dim = h

        head_layers.append(nn.Linear(in_dim, 1))

        self.head = nn.Sequential(*head_layers)

    def forward(self, x_seq, x_static, point_code):
        # x_seq: [batch, seq_len, seq_input_dim]
        x = x_seq.transpose(1, 2)  # [batch, channels, seq_len]
        z = self.tcn(x)

        # Use final causal time step.
        z_last = z[:, :, -1]

        static_z = self.static_encoder(x_static)
        grid_z = self.grid_embedding(point_code)

        h = torch.cat([z_last, static_z, grid_z], dim=1)
        out = self.head(h)

        return out.squeeze(1)


# ============================================================
# TRAINING / PREDICTION
# ============================================================
def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    total_n = 0

    for x_seq, x_static, point_code, y, weight in loader:
        x_seq = x_seq.to(DEVICE)
        x_static = x_static.to(DEVICE)
        point_code = point_code.to(DEVICE)
        y = y.to(DEVICE)
        weight = weight.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        pred = model(x_seq, x_static, point_code)
        loss_raw = criterion(pred, y)

        if USE_WEIGHTED_LOSS:
            loss = (loss_raw * weight).mean()
        else:
            loss = loss_raw.mean()

        if not torch.isfinite(loss):
            raise RuntimeError("Loss became NaN/inf.")

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        n = x_seq.size(0)
        total_loss += float(loss.item()) * n
        total_n += n

    return total_loss / max(total_n, 1)


@torch.no_grad()
def eval_loss(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_n = 0

    for batch in loader:
        x_seq, x_static, point_code, y, weight = batch[:5]
        x_seq = x_seq.to(DEVICE)
        x_static = x_static.to(DEVICE)
        point_code = point_code.to(DEVICE)
        y = y.to(DEVICE)

        pred = model(x_seq, x_static, point_code)
        loss_raw = criterion(pred, y)

        # Validation loss is unweighted for fair early stopping.
        loss = loss_raw.mean()

        n = x_seq.size(0)
        total_loss += float(loss.item()) * n
        total_n += n

    return total_loss / max(total_n, 1)


@torch.no_grad()
def predict_dataset(model, dataset, stats, panel, split_name):
    loader = make_loader(dataset, shuffle=False)
    model.eval()

    all_pred_scaled = []
    all_no2 = []
    all_target = []
    all_g = []
    all_t = []

    for batch in loader:
        x_seq, x_static, point_code, y, weight, current_no2, target, g, t = batch

        x_seq = x_seq.to(DEVICE)
        x_static = x_static.to(DEVICE)
        point_code = point_code.to(DEVICE)

        pred_scaled = model(x_seq, x_static, point_code)

        all_pred_scaled.append(pred_scaled.cpu().numpy())
        all_no2.append(current_no2.numpy())
        all_target.append(target.numpy())
        all_g.append(g.numpy())
        all_t.append(t.numpy())

    pred_scaled = np.concatenate(all_pred_scaled)
    no2 = np.concatenate(all_no2).astype(float)
    target = np.concatenate(all_target).astype(float)
    g_idx = np.concatenate(all_g).astype(int)
    t_idx = np.concatenate(all_t).astype(int)

    pred_residual = pred_scaled * stats["target_std"] + stats["target_mean"]
    pred_no2 = clip_pred(no2 + pred_residual)
    persistence = clip_pred(no2)

    actual_residual = target - no2

    out = pd.DataFrame({
        "date": pd.to_datetime(panel["dates"][t_idx]),
        "target_date": pd.to_datetime(panel["target_dates"][t_idx]),
        "grid_id": panel["grid_ids"][g_idx],
        "no2": no2,
        TARGET_COL: target,
        "actual_residual": actual_residual,
        "predicted_residual": pred_residual,
        "pred_no2_t_plus_1": pred_no2,
        "pred_persistence": persistence,
    })

    # Spike labels based on training threshold for analysis only.
    out["spike_label_train90"] = (
        out["actual_residual"].to_numpy(dtype=float) >= stats["up_residual_threshold"]
    ).astype("int8")

    out["prediction_error"] = out["pred_no2_t_plus_1"] - out[TARGET_COL]
    out["abs_error"] = out["prediction_error"].abs()

    out.to_csv(OUTPUT_DIR / f"{split_name}_tcn_predictions.csv", index=False)

    return out


def compute_split_metrics(pred_df, split_name, model_name):
    y = pred_df[TARGET_COL].to_numpy(dtype=float)

    if model_name == "tcn":
        pred = pred_df["pred_no2_t_plus_1"].to_numpy(dtype=float)
    elif model_name == "persistence":
        pred = pred_df["pred_persistence"].to_numpy(dtype=float)
    else:
        raise ValueError(model_name)

    m = evaluate_predictions(y, pred)
    m["split"] = split_name
    m["model"] = model_name
    m["n_rows"] = int(len(pred_df))

    spike_mask = pred_df["spike_label_train90"].to_numpy(dtype=int) == 1
    nonspike_mask = ~spike_mask

    weights = np.ones(len(pred_df), dtype=float)
    weights[spike_mask] = 1.0 + UP_RESIDUAL_WEIGHT
    m["weighted_mae"] = float(np.average(np.abs(pred - y), weights=weights))
    m["spike_rate"] = float(spike_mask.mean())

    if spike_mask.sum() > 0:
        m["spike_mae"] = float(mean_absolute_error(y[spike_mask], pred[spike_mask]))
        m["spike_rmse"] = rmse(y[spike_mask], pred[spike_mask])
        m["spike_underprediction_rate"] = float(np.mean(pred[spike_mask] < y[spike_mask]))
        m["spike_actual_residual_mean"] = float(pred_df.loc[spike_mask, "actual_residual"].mean())

        if model_name == "tcn":
            m["spike_predicted_residual_mean"] = float(pred_df.loc[spike_mask, "predicted_residual"].mean())
        else:
            m["spike_predicted_residual_mean"] = 0.0
    else:
        m["spike_mae"] = float("nan")
        m["spike_rmse"] = float("nan")
        m["spike_underprediction_rate"] = float("nan")
        m["spike_actual_residual_mean"] = float("nan")
        m["spike_predicted_residual_mean"] = float("nan")

    if nonspike_mask.sum() > 0:
        m["nonspike_mae"] = float(mean_absolute_error(y[nonspike_mask], pred[nonspike_mask]))
        m["nonspike_rmse"] = rmse(y[nonspike_mask], pred[nonspike_mask])
    else:
        m["nonspike_mae"] = float("nan")
        m["nonspike_rmse"] = float("nan")

    return m


def choose_selection_value(metrics, val_loss):
    if MODEL_SELECTION_METRIC == "val_loss":
        return val_loss
    if MODEL_SELECTION_METRIC == "val_rmse":
        return metrics["rmse"]
    if MODEL_SELECTION_METRIC == "val_weighted_mae":
        return metrics["weighted_mae"]
    if MODEL_SELECTION_METRIC == "val_spike_mae":
        return metrics["spike_mae"]
    raise ValueError(f"Unknown MODEL_SELECTION_METRIC: {MODEL_SELECTION_METRIC}")


# ============================================================
# MAIN
# ============================================================
def main():
    set_seed(RANDOM_SEED)

    print("Using device:", DEVICE)

    df = load_and_prepare_dataframe()
    dynamic_features, static_features = choose_features(df)

    train_dates, val_dates, test_dates, split_date_col = chronological_split_dates(df)

    print("\nDate split column:", split_date_col)
    print("Train dates:", min(train_dates), "->", max(train_dates), "n=", len(train_dates))
    print("Val dates:  ", min(val_dates), "->", max(val_dates), "n=", len(val_dates))
    print("Test dates: ", min(test_dates), "->", max(test_dates), "n=", len(test_dates))

    panel = make_panel_arrays(df, dynamic_features, static_features)
    train_samples, val_samples, test_samples = make_sample_indices(panel, train_dates, val_dates, test_dates)

    stats = compute_scaling_stats(panel, train_samples)

    train_ds = NO2SequenceDataset(panel, train_samples, stats, return_meta=False)
    val_ds_train = NO2SequenceDataset(panel, val_samples, stats, return_meta=False)
    val_ds_pred = NO2SequenceDataset(panel, val_samples, stats, return_meta=True)
    test_ds_pred = NO2SequenceDataset(panel, test_samples, stats, return_meta=True)

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader = make_loader(val_ds_train, shuffle=False)

    seq_input_dim = len(dynamic_features) * 2
    static_input_dim = len(static_features) * 2
    n_points = int(np.max(panel["point_codes"])) + 1

    model = NO2TCNResidualModel(
        seq_input_dim=seq_input_dim,
        static_input_dim=static_input_dim,
        n_points=n_points,
        grid_embed_dim=GRID_EMBED_DIM,
        tcn_channels=TCN_CHANNELS,
        kernel_size=TCN_KERNEL_SIZE,
        dropout=TCN_DROPOUT,
        static_hidden_dim=STATIC_HIDDEN_DIM,
        head_hidden_dims=HEAD_HIDDEN_DIMS,
        head_dropout=HEAD_DROPOUT,
    ).to(DEVICE)

    print("\nModel:")
    print(model)

    criterion = nn.SmoothL1Loss(beta=0.25, reduction="none")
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

    best_score = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    best_path = OUTPUT_DIR / "best_tcn_residual_model.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss = eval_loss(model, val_loader, criterion)

        # Full validation metrics can be costly, but still useful.
        val_pred_df = predict_dataset(model, val_ds_pred, stats, panel, split_name="val_latest")
        val_metrics = compute_split_metrics(val_pred_df, "val", "tcn")

        selection_score = choose_selection_value(val_metrics, val_loss)
        scheduler.step(selection_score)

        lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "selection_metric": MODEL_SELECTION_METRIC,
            "selection_score": selection_score,
            "lr": lr,
            **{f"val_{k}": v for k, v in val_metrics.items() if k not in ["split", "model"]},
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_rmse={val_metrics['rmse']:.8e} | "
            f"val_r2={val_metrics['r2']:.5f} | "
            f"val_spike_mae={val_metrics['spike_mae']:.8e} | "
            f"score={selection_score:.8e} | "
            f"lr={lr:.2e}"
        )

        pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

        if selection_score < best_score:
            best_score = selection_score
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "seq_input_dim": seq_input_dim,
                "static_input_dim": static_input_dim,
                "n_points": n_points,
                "grid_embed_dim": GRID_EMBED_DIM,
                "tcn_channels": TCN_CHANNELS,
                "kernel_size": TCN_KERNEL_SIZE,
                "tcn_dropout": TCN_DROPOUT,
                "static_hidden_dim": STATIC_HIDDEN_DIM,
                "head_hidden_dims": HEAD_HIDDEN_DIMS,
                "head_dropout": HEAD_DROPOUT,
                "dynamic_features": dynamic_features,
                "static_features": static_features,
                "seq_len": SEQ_LEN,
                "stats": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in stats.items()
                },
                "selection_metric": MODEL_SELECTION_METRIC,
                "best_score": best_score,
                "best_epoch": best_epoch,
            }

            torch.save(checkpoint, best_path)
            print("  Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    print("\nLoading best checkpoint:", best_path.resolve())
    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Final validation/test predictions.
    val_pred = predict_dataset(model, val_ds_pred, stats, panel, split_name="val")
    test_pred = predict_dataset(model, test_ds_pred, stats, panel, split_name="test")

    rows = []
    for split_name, pred_df in [("val", val_pred), ("test", test_pred)]:
        rows.append(compute_split_metrics(pred_df, split_name, "tcn"))
        rows.append(compute_split_metrics(pred_df, split_name, "persistence"))

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    print("\nFinal metrics:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(metrics_df)

    config = {
        "input_csv": str(INPUT_CSV),
        "output_dir": str(OUTPUT_DIR),
        "target_col": TARGET_COL,
        "residual_col": RESIDUAL_COL,
        "seq_len": SEQ_LEN,
        "dynamic_features": dynamic_features,
        "static_features": static_features,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "tcn_channels": TCN_CHANNELS,
        "kernel_size": TCN_KERNEL_SIZE,
        "tcn_dropout": TCN_DROPOUT,
        "static_hidden_dim": STATIC_HIDDEN_DIM,
        "grid_embed_dim": GRID_EMBED_DIM,
        "head_hidden_dims": HEAD_HIDDEN_DIMS,
        "head_dropout": HEAD_DROPOUT,
        "use_weighted_loss": USE_WEIGHTED_LOSS,
        "up_residual_quantile": UP_RESIDUAL_QUANTILE,
        "down_residual_quantile": DOWN_RESIDUAL_QUANTILE,
        "up_residual_weight": UP_RESIDUAL_WEIGHT,
        "down_residual_weight": DOWN_RESIDUAL_WEIGHT,
        "normal_residual_weight": NORMAL_RESIDUAL_WEIGHT,
        "model_selection_metric": MODEL_SELECTION_METRIC,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "device": DEVICE,
    }

    with open(OUTPUT_DIR / "tcn_model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nSaved:")
    print("Best checkpoint:", best_path.resolve())
    print("Metrics:", (OUTPUT_DIR / "metrics.csv").resolve())
    print("Training history:", (OUTPUT_DIR / "training_history.csv").resolve())
    print("Val predictions:", (OUTPUT_DIR / "val_tcn_predictions.csv").resolve())
    print("Test predictions:", (OUTPUT_DIR / "test_tcn_predictions.csv").resolve())
    print("Config:", (OUTPUT_DIR / "tcn_model_config.json").resolve())


if __name__ == "__main__":
    main()
