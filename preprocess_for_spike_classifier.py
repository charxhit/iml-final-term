
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
INPUT_DIR = Path("india_no2_monthwise/monthly_csvs")
OUTPUT_DIR = Path("india_no2_preprocessed_spike")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_CONCAT_OUT = OUTPUT_DIR / "raw_concat.csv"
FULL_PANEL_OUT = OUTPUT_DIR / "full_panel.csv"
POINT_QUALITY_OUT = OUTPUT_DIR / "point_quality_summary.csv"
DAILY_QUALITY_OUT = OUTPUT_DIR / "daily_quality_summary.csv"
CLEANED_FEATURES_OUT = OUTPUT_DIR / "cleaned_feature_table_spike.csv"
MODEL_READY_OUT = OUTPUT_DIR / "model_ready_spike_dataset.csv"
NEIGHBOR_LOOKUP_OUT = OUTPUT_DIR / "spatial_neighbor_lookup.csv"
FEATURE_COLUMNS_OUT = OUTPUT_DIR / "spike_feature_columns.json"

TARGET_COL = "target_no2_t_plus_1"

NO2_LAGS = [1, 2, 3, 5, 7, 14]
NO2_ROLL_WINDOWS = [3, 7, 14, 30]

WEATHER_LAGS = [1, 2, 3]
WEATHER_ROLL_WINDOWS = [3, 7]

SPATIAL_NEIGHBOR_KS = [3, 5, 10]
EARTH_RADIUS_KM = 6371.0088

DROP_POINTS_WITH_ANY_STATIC_MISSING = True
MAX_WEATHER_MISSING_FRAC_PER_POINT = 0.01
MIN_NONMISSING_NO2_FRAC_PER_POINT = 0.20
ENFORCE_FULL_PANEL = True

REQUIRED_COLUMNS = [
    "date", "grid_id", "lat", "lon",
    "no2", "temp", "dewpoint", "precip",
    "surface_pressure", "wind_u", "wind_v",
    "elevation", "pop_density", "slope"
]

WEATHER_COLS = [
    "temp", "dewpoint", "precip",
    "surface_pressure", "wind_u", "wind_v"
]

STATIC_COLS = [
    "elevation", "slope", "pop_density"
]

POINT_CONSTANT_COLS = [
    "row", "col", "lat", "lon",
    "elevation", "slope", "pop_density"
]


# ============================================================
# IO / CLEANING
# ============================================================
def load_monthly_csvs(input_dir: Path) -> pd.DataFrame:
    files = sorted(input_dir.glob("month_*.csv"))

    if not files:
        raise FileNotFoundError(f"No month_*.csv files found in {input_dir.resolve()}")

    dfs = []

    for f in files:
        print("Loading:", f.name)
        df = pd.read_csv(f)
        df["source_file"] = f.name
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)

    print("\nLoaded files:", len(files))
    print("Total rows:", len(out))

    return out


def check_required_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.drop(columns=["geo", "geo_x", "geo_y"], errors="ignore")
    df = df.drop(columns=["mslp"], errors="ignore")

    df["date"] = pd.to_datetime(df["date"])

    numeric_cols = [
        "row", "col", "lat", "lon",
        "year", "month", "doy",
        "no2", "temp", "dewpoint", "precip",
        "surface_pressure", "wind_u", "wind_v",
        "elevation", "pop_density", "slope"
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    df = df.drop_duplicates(subset=["date", "grid_id"], keep="first")
    print("Dropped duplicate (date, grid_id) rows:", before - len(df))

    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    return df


def fill_point_constant_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for c in POINT_CONSTANT_COLS:
        if c in df.columns:
            df[c] = df.groupby("grid_id")[c].transform(lambda s: s.ffill().bfill())

    return df


def build_full_panel(df: pd.DataFrame) -> pd.DataFrame:
    points = (
        df[["grid_id", "row", "col", "lat", "lon"]]
        .drop_duplicates(subset=["grid_id"])
        .copy()
    )

    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")

    panel = (
        points.assign(_tmp=1)
        .merge(pd.DataFrame({"date": all_dates, "_tmp": 1}), on="_tmp")
        .drop(columns="_tmp")
    )

    df_full = panel.merge(
        df,
        on=["date", "grid_id", "row", "col", "lat", "lon"],
        how="left",
        suffixes=("", "_dup")
    )

    dup_cols = [c for c in df_full.columns if c.endswith("_dup")]
    df_full = df_full.drop(columns=dup_cols, errors="ignore")

    df_full = fill_point_constant_cols(df_full)
    df_full = df_full.sort_values(["grid_id", "date"]).reset_index(drop=True)

    return df_full


def clean_physical_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "precip" in df.columns:
        df["precip"] = df["precip"].clip(lower=0)

    if "no2" in df.columns:
        df["no2"] = df["no2"].clip(lower=0)

    return df


# ============================================================
# QUALITY FILTERS
# ============================================================
def make_point_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("grid_id")

    summary = pd.DataFrame({
        "n_rows": g.size(),
        "static_missing_frac": g[STATIC_COLS].apply(lambda x: x.isna().any(axis=1).mean()),
        "weather_missing_frac": g[WEATHER_COLS].apply(lambda x: x.isna().any(axis=1).mean()),
        "no2_missing_frac": g["no2"].apply(lambda s: s.isna().mean()),
        "lat": g["lat"].first(),
        "lon": g["lon"].first(),
    }).reset_index()

    summary["drop_for_static"] = summary["static_missing_frac"] > 0

    summary["drop_for_weather"] = (
        summary["weather_missing_frac"] > MAX_WEATHER_MISSING_FRAC_PER_POINT
    )

    summary["drop_for_no2"] = (
        (1.0 - summary["no2_missing_frac"]) < MIN_NONMISSING_NO2_FRAC_PER_POINT
    )

    summary["drop_point"] = False

    if DROP_POINTS_WITH_ANY_STATIC_MISSING:
        summary["drop_point"] = summary["drop_point"] | summary["drop_for_static"]

    summary["drop_point"] = (
        summary["drop_point"]
        | summary["drop_for_weather"]
        | summary["drop_for_no2"]
    )

    return summary


def make_daily_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby("date").agg(
        n_rows=("grid_id", "size"),
        n_points=("grid_id", "nunique"),
        no2_missing_frac=("no2", lambda s: s.isna().mean()),
        weather_missing_frac=("temp", lambda s: s.isna().mean()),
    ).reset_index()

    return daily


def filter_bad_points(df: pd.DataFrame, point_summary: pd.DataFrame) -> pd.DataFrame:
    bad_points = set(point_summary.loc[point_summary["drop_point"], "grid_id"])

    print("\nPoints dropped globally:", len(bad_points))

    if bad_points:
        df = df[~df["grid_id"].isin(bad_points)].copy()

    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.dayofyear

    df["doy_sin"] = np.sin(2.0 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["doy"] / 365.25)

    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    # Extra simple calendar flags can help a classifier split regimes.
    df["is_winter"] = df["month"].isin([12, 1, 2]).astype("int8")
    df["is_pre_monsoon"] = df["month"].isin([3, 4, 5]).astype("int8")
    df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype("int8")
    df["is_post_monsoon"] = df["month"].isin([10, 11]).astype("int8")

    return df


def add_weather_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["wind_speed"] = np.sqrt(df["wind_u"] ** 2 + df["wind_v"] ** 2)
    df["temp_dewpoint_diff"] = df["temp"] - df["dewpoint"]
    df["log_precip"] = np.log1p(df["precip"].clip(lower=0))
    df["surface_pressure_hpa"] = df["surface_pressure"] / 100.0

    # Wind direction represented cyclically.
    df["wind_dir_rad"] = np.arctan2(df["wind_v"], df["wind_u"])
    df["wind_dir_sin"] = np.sin(df["wind_dir_rad"])
    df["wind_dir_cos"] = np.cos(df["wind_dir_rad"])

    return df


def add_static_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["log_pop_density"] = np.log1p(df["pop_density"].clip(lower=0))
    df["abs_lat"] = df["lat"].abs()

    # Broad spatial bands. These are not necessary for tree models,
    # but are useful for inspecting feature importance and regional regimes.
    df["lat_bin_5deg"] = np.floor(df["lat"] / 5.0) * 5.0
    df["lon_bin_5deg"] = np.floor(df["lon"] / 5.0) * 5.0

    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df[TARGET_COL] = df.groupby("grid_id")["no2"].shift(-1)
    df["target_date"] = df["date"] + pd.Timedelta(days=1)

    # Regression-style residual. The classifier script will convert this
    # to a spike label using a training-only quantile threshold.
    df["actual_no2_change_t_plus_1"] = df[TARGET_COL] - df["no2"]

    return df


def add_no2_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("grid_id", group_keys=False)

    for lag in NO2_LAGS:
        df[f"no2_lag_{lag}"] = g["no2"].shift(lag)

    shifted_no2 = g["no2"].shift(1)

    for w in NO2_ROLL_WINDOWS:
        roll = shifted_no2.groupby(df["grid_id"]).rolling(w)

        df[f"no2_roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        df[f"no2_roll_std_{w}"] = roll.std().reset_index(level=0, drop=True)
        df[f"no2_roll_min_{w}"] = roll.min().reset_index(level=0, drop=True)
        df[f"no2_roll_max_{w}"] = roll.max().reset_index(level=0, drop=True)

    return df


def add_weather_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("grid_id", group_keys=False)

    weather_feature_cols = [
        "temp", "dewpoint", "precip", "surface_pressure",
        "wind_u", "wind_v", "wind_speed",
        "temp_dewpoint_diff", "log_precip", "surface_pressure_hpa",
        "wind_dir_sin", "wind_dir_cos"
    ]

    for c in weather_feature_cols:
        if c not in df.columns:
            continue

        for lag in WEATHER_LAGS:
            df[f"{c}_lag_{lag}"] = g[c].shift(lag)

        shifted = g[c].shift(1)

        for w in WEATHER_ROLL_WINDOWS:
            df[f"{c}_roll_mean_{w}"] = (
                shifted.groupby(df["grid_id"])
                .rolling(w)
                .mean()
                .reset_index(level=0, drop=True)
            )

    return df


# ============================================================
# SPATIAL NEIGHBOR FEATURES
# ============================================================
def haversine_distance_matrix(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg.astype(float))
    lon = np.radians(lon_deg.astype(float))

    lat1 = lat[:, None]
    lat2 = lat[None, :]
    dlat = lat1 - lat2
    dlon = lon[:, None] - lon[None, :]

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )

    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))

    return EARTH_RADIUS_KM * c


def build_spatial_neighbor_lookup(df: pd.DataFrame, ks) -> pd.DataFrame:
    points = (
        df[["grid_id", "lat", "lon"]]
        .dropna()
        .drop_duplicates(subset=["grid_id"])
        .sort_values("grid_id")
        .reset_index(drop=True)
    )

    if len(points) < 2:
        raise ValueError("Need at least 2 unique points to build spatial neighbors.")

    max_k = max(ks)

    if len(points) <= max_k:
        raise ValueError(
            f"Not enough unique points ({len(points)}) for max neighbor k={max_k}. "
            f"Reduce SPATIAL_NEIGHBOR_KS."
        )

    dist_mat = haversine_distance_matrix(
        points["lat"].to_numpy(),
        points["lon"].to_numpy()
    )

    np.fill_diagonal(dist_mat, np.inf)

    neighbor_order = np.argsort(dist_mat, axis=1)[:, :max_k]

    rows = []
    point_ids = points["grid_id"].to_numpy()

    for i, target_grid_id in enumerate(point_ids):
        neighbor_idx = neighbor_order[i]
        neighbor_dist = dist_mat[i, neighbor_idx]

        for rank, (j, dist_km) in enumerate(zip(neighbor_idx, neighbor_dist), start=1):
            rows.append({
                "grid_id": target_grid_id,
                "neighbor_grid_id": point_ids[j],
                "neighbor_rank": rank,
                "neighbor_distance_km": float(dist_km),
                "neighbor_weight": float(1.0 / (dist_km + 1e-6)),
            })

    return pd.DataFrame(rows)


def add_spatial_neighbor_weighted_means(
    df: pd.DataFrame,
    neighbor_lookup: pd.DataFrame,
    ks
) -> pd.DataFrame:
    """
    Faster spatial-neighbor feature builder.

    Avoids creating a giant merged table.
    Uses a date x grid_id pivot matrix instead.
    """
    df = df.copy()

    print("\nBuilding fast spatial neighbor features...")

    no2_matrix = (
        df.pivot(index="date", columns="grid_id", values="no2")
        .sort_index()
    )

    all_grid_ids = list(no2_matrix.columns)
    grid_to_col = {gid: i for i, gid in enumerate(all_grid_ids)}

    values = no2_matrix.to_numpy(dtype=float)
    dates = no2_matrix.index

    point_ids = (
        df[["grid_id"]]
        .drop_duplicates()
        .sort_values("grid_id")["grid_id"]
        .tolist()
    )

    for k in ks:
        print(f"  Computing spatial_no2_knn{k}_wmean...")

        out = np.full((len(dates), len(point_ids)), np.nan, dtype=float)

        for point_idx, grid_id in enumerate(point_ids):
            sub = neighbor_lookup[
                (neighbor_lookup["grid_id"] == grid_id)
                & (neighbor_lookup["neighbor_rank"] <= k)
            ].copy()

            neighbor_ids = sub["neighbor_grid_id"].tolist()
            weights = sub["neighbor_weight"].to_numpy(dtype=float)

            valid_mask = [gid in grid_to_col for gid in neighbor_ids]

            if not any(valid_mask):
                continue

            valid_neighbors = [
                gid for gid in neighbor_ids
                if gid in grid_to_col
            ]

            neighbor_cols = [grid_to_col[gid] for gid in valid_neighbors]
            valid_weights = weights[valid_mask]

            neighbor_values = values[:, neighbor_cols]
            valid_value_mask = ~np.isnan(neighbor_values)

            weighted_sum = np.nansum(
                neighbor_values * valid_weights[None, :],
                axis=1
            )

            valid_weight_sum = np.sum(
                valid_value_mask * valid_weights[None, :],
                axis=1
            )

            out[:, point_idx] = np.where(
                valid_weight_sum > 0,
                weighted_sum / valid_weight_sum,
                np.nan
            )

        spatial_df = pd.DataFrame(
            out,
            index=dates,
            columns=point_ids
        )

        spatial_long = (
            spatial_df
            .reset_index()
            .melt(
                id_vars="date",
                var_name="grid_id",
                value_name=f"spatial_no2_knn{k}_wmean"
            )
        )

        df = df.merge(spatial_long, on=["date", "grid_id"], how="left")

    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)
    g = df.groupby("grid_id", group_keys=False)

    for k in ks:
        col = f"spatial_no2_knn{k}_wmean"

        df[f"{col}_lag_1"] = g[col].shift(1)
        df[f"{col}_lag_3"] = g[col].shift(3)

    print("Finished fast spatial neighbor features.")

    return df


# ============================================================
# SPIKE / ANOMALY FEATURES
# ============================================================
def safe_ratio(numer, denom, eps=1e-10):
    """
    Safer ratio helper.

    For very small denominators, return NaN instead of extremely huge values.
    NaNs are later handled by the training script's imputer.
    """
    numer = np.asarray(numer, dtype=float)
    denom = np.asarray(denom, dtype=float)

    return np.where(np.abs(denom) > eps, numer / denom, np.nan)


def add_no2_spike_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds explicit change/anomaly features to help a classifier detect
    whether target_no2_t_plus_1 - no2 will be unusually positive.

    These features do NOT use target_no2_t_plus_1.
    They use only information available up to day t.
    """
    df = df.copy()
    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    g = df.groupby("grid_id", group_keys=False)

    # ------------------------------------------------------------
    # Local temporal movement
    # ------------------------------------------------------------
    df["no2_delta_1"] = df["no2"] - g["no2"].shift(1)
    df["no2_delta_2"] = g["no2"].shift(1) - g["no2"].shift(2)
    df["no2_delta_3"] = df["no2"] - g["no2"].shift(3)
    df["no2_delta_7"] = df["no2"] - g["no2"].shift(7)

    df["no2_accel_1"] = df["no2_delta_1"] - df["no2_delta_2"]

    # Was there a dip today after high recent NO2?
    # This may capture rebound-spike behavior.
    for w in [3, 7, 14, 30]:
        mean_col = f"no2_roll_mean_{w}"
        max_col = f"no2_roll_max_{w}"
        min_col = f"no2_roll_min_{w}"
        std_col = f"no2_roll_std_{w}"

        if mean_col in df.columns:
            df[f"no2_vs_roll_mean_{w}"] = df["no2"] - df[mean_col]
            df[f"no2_ratio_roll_mean_{w}"] = safe_ratio(df["no2"], df[mean_col])

        if max_col in df.columns:
            df[f"no2_vs_roll_max_{w}"] = df["no2"] - df[max_col]
            df[f"no2_drop_from_roll_max_{w}"] = df[max_col] - df["no2"]
            df[f"no2_ratio_roll_max_{w}"] = safe_ratio(df["no2"], df[max_col])

        if min_col in df.columns:
            df[f"no2_vs_roll_min_{w}"] = df["no2"] - df[min_col]

        if mean_col in df.columns and std_col in df.columns:
            df[f"no2_z_roll_{w}"] = safe_ratio(
                df["no2"] - df[mean_col],
                df[std_col]
            )

    # ------------------------------------------------------------
    # Spatial anomaly
    # ------------------------------------------------------------
    for k in SPATIAL_NEIGHBOR_KS:
        col = f"spatial_no2_knn{k}_wmean"
        lag1_col = f"{col}_lag_1"
        lag3_col = f"{col}_lag_3"

        if col in df.columns:
            df[f"no2_spatial_anomaly_knn{k}"] = df["no2"] - df[col]
            df[f"no2_spatial_ratio_knn{k}"] = safe_ratio(df["no2"], df[col])

        if lag1_col in df.columns:
            df[f"no2_spatial_anomaly_knn{k}_lag_1"] = df["no2"] - df[lag1_col]
            df[f"no2_spatial_ratio_knn{k}_lag_1"] = safe_ratio(df["no2"], df[lag1_col])

        if lag3_col in df.columns:
            df[f"no2_spatial_anomaly_knn{k}_lag_3"] = df["no2"] - df[lag3_col]
            df[f"no2_spatial_ratio_knn{k}_lag_3"] = safe_ratio(df["no2"], df[lag3_col])

        if col in df.columns and lag1_col in df.columns:
            df[f"spatial_no2_knn{k}_delta_1"] = df[col] - df[lag1_col]

        if lag1_col in df.columns and lag3_col in df.columns:
            df[f"spatial_no2_knn{k}_lag1_minus_lag3"] = df[lag1_col] - df[lag3_col]

    # ------------------------------------------------------------
    # Weather change / transport change
    # ------------------------------------------------------------
    weather_cols = [
        "temp",
        "dewpoint",
        "precip",
        "surface_pressure",
        "surface_pressure_hpa",
        "wind_u",
        "wind_v",
        "wind_speed",
        "temp_dewpoint_diff",
        "log_precip",
        "wind_dir_sin",
        "wind_dir_cos",
    ]

    for c in weather_cols:
        if c in df.columns:
            df[f"{c}_delta_1"] = df[c] - g[c].shift(1)
            df[f"{c}_delta_3"] = df[c] - g[c].shift(3)

        lag1 = f"{c}_lag_1"
        lag2 = f"{c}_lag_2"
        lag3 = f"{c}_lag_3"

        if lag1 in df.columns and lag2 in df.columns:
            df[f"{c}_lag_delta_1"] = df[lag1] - df[lag2]

        if lag1 in df.columns and lag3 in df.columns:
            df[f"{c}_lag1_minus_lag3"] = df[lag1] - df[lag3]

    # Wind vector change magnitude.
    if "wind_u_delta_1" in df.columns and "wind_v_delta_1" in df.columns:
        df["wind_vector_delta_1"] = np.sqrt(
            df["wind_u_delta_1"] ** 2 + df["wind_v_delta_1"] ** 2
        )

    if "wind_u_delta_3" in df.columns and "wind_v_delta_3" in df.columns:
        df["wind_vector_delta_3"] = np.sqrt(
            df["wind_u_delta_3"] ** 2 + df["wind_v_delta_3"] ** 2
        )

    return df


def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    protected = {
        TARGET_COL,
        "actual_no2_change_t_plus_1",
    }

    numeric_cols = [
        c for c in df.columns
        if c not in protected and pd.api.types.is_numeric_dtype(df[c])
    ]

    for c in numeric_cols:
        if df[c].isna().any():
            df[f"{c}_is_missing"] = df[c].isna().astype("int8")

    return df


def add_grid_id_codes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    unique_ids = sorted(df["grid_id"].dropna().unique())
    mapping = {gid: i for i, gid in enumerate(unique_ids)}

    df["grid_id_code"] = df["grid_id"].map(mapping).astype("int64")

    with open(OUTPUT_DIR / "grid_id_mapping.json", "w") as f:
        json.dump(mapping, f, indent=2)

    return df


# ============================================================
# MODEL TABLE
# ============================================================
def build_model_ready_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Keep rows where target is known.
    # Features may still be missing; train script imputes train-only.
    df = df[df[TARGET_COL].notna()].copy()

    df = df.sort_values(["date", "grid_id"]).reset_index(drop=True)

    return df


def select_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "date",
        "target_date",
        "grid_id",
        "grid_id_code",
    ]

    target_side_cols = [
        TARGET_COL,
        "actual_no2_change_t_plus_1",
    ]

    non_features = set(id_cols + target_side_cols + ["source_file"])

    numeric_feature_cols = [
        c for c in df.columns
        if c not in non_features
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    keep_cols = id_cols + target_side_cols + numeric_feature_cols
    out = df[keep_cols].copy()

    feature_info = {
        "target_col": TARGET_COL,
        "residual_col": "actual_no2_change_t_plus_1",
        "id_cols": id_cols,
        "numeric_feature_cols": numeric_feature_cols,
        "n_numeric_features": len(numeric_feature_cols),
    }

    with open(FEATURE_COLUMNS_OUT, "w") as f:
        json.dump(feature_info, f, indent=2)

    print("\nNumeric feature count:", len(numeric_feature_cols))
    print("Saved feature column metadata to:", FEATURE_COLUMNS_OUT.resolve())

    return out


def print_report(df: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title} ===")
    print("Rows:", len(df))
    print("Cols:", len(df.columns))

    if "date" in df.columns:
        print("Date range:", df["date"].min(), "->", df["date"].max())

    if "grid_id" in df.columns:
        print("Unique points:", df["grid_id"].nunique())


# ============================================================
# MAIN
# ============================================================
def main():
    df = load_monthly_csvs(INPUT_DIR)
    check_required_columns(df)

    df = basic_clean(df)
    print_report(df, "After basic cleaning")

    df.to_csv(RAW_CONCAT_OUT, index=False)
    print("Saved:", RAW_CONCAT_OUT.resolve())

    if ENFORCE_FULL_PANEL:
        df = build_full_panel(df)
        print_report(df, "After building full point-date panel")

        df.to_csv(FULL_PANEL_OUT, index=False)
        print("Saved:", FULL_PANEL_OUT.resolve())

    df = clean_physical_values(df)

    point_quality = make_point_quality_summary(df)
    daily_quality = make_daily_quality_summary(df)

    point_quality.to_csv(POINT_QUALITY_OUT, index=False)
    daily_quality.to_csv(DAILY_QUALITY_OUT, index=False)

    print("\nSaved point quality summary to:", POINT_QUALITY_OUT.resolve())
    print("Saved daily quality summary to:", DAILY_QUALITY_OUT.resolve())

    df = filter_bad_points(df, point_quality)
    print_report(df, "After dropping globally bad points")

    df = add_calendar_features(df)
    df = add_weather_derived_features(df)
    df = add_static_derived_features(df)
    df = add_target(df)

    df = add_no2_history_features(df)
    df = add_weather_history_features(df)

    neighbor_lookup = build_spatial_neighbor_lookup(df, SPATIAL_NEIGHBOR_KS)
    neighbor_lookup.to_csv(NEIGHBOR_LOOKUP_OUT, index=False)
    print("\nSaved spatial neighbor lookup to:", NEIGHBOR_LOOKUP_OUT.resolve())

    df = add_spatial_neighbor_weighted_means(df, neighbor_lookup, SPATIAL_NEIGHBOR_KS)

    # New spike/anomaly features.
    df = add_no2_spike_features(df)

    # Add missing indicators after all features are created.
    df = add_missing_indicators(df)
    df = add_grid_id_codes(df)

    df.to_csv(CLEANED_FEATURES_OUT, index=False)
    print("\nSaved cleaned feature table to:", CLEANED_FEATURES_OUT.resolve())

    df_model = build_model_ready_dataset(df)
    df_model = select_model_columns(df_model)

    df_model.to_csv(MODEL_READY_OUT, index=False)
    print("Saved model-ready spike dataset to:", MODEL_READY_OUT.resolve())

    print_report(df_model, "Final spike model-ready dataset")

    print("\nTop missing counts in final dataset:")
    print(df_model.isna().sum().sort_values(ascending=False).head(40))

    print("\nHead:")
    print(df_model.head())

    print("\nDone.")


if __name__ == "__main__":
    main()
