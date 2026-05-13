from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "xgboost is required for this script. Install it with:\n"
        "    pip install xgboost\n"
        "or in PyCharm, install the package named 'xgboost'."
    ) from e


warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# CONFIG
# ============================================================
INPUT_CSV = Path("india_no2_preprocessed_spike/model_ready_spike_dataset.csv")
FEATURE_META_JSON = Path("india_no2_preprocessed_spike/spike_feature_columns.json")

OUTPUT_DIR = Path("india_no2_spike_models_xgb_tuned")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_no2_t_plus_1"
RESIDUAL_COL = "actual_no2_change_t_plus_1"
POINT_CODE_COL = "grid_id_code"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

RANDOM_SEED = 42

# Spike is defined using the training residual distribution only:
# spike = residual >= train residual 90th percentile.
SPIKE_QUANTILE = 0.90

# Optional fast debug mode. Keep as None for full training.
MAX_TRAIN_ROWS = None

# Early stopping for longer XGBoost runs.
EARLY_STOPPING_ROUNDS = 150
VERBOSE_EVAL = 100

# Logistic baseline is optional and not used to choose the best XGBoost model.
TRAIN_LOGISTIC_BASELINE = False

# Native-NaN XGBoost experiments:
# 1) no median imputation; XGBoost handles NaNs natively
# 2) longer training with lower learning rate + early stopping
# 3) compare depth 4, 5, and 6
XGB_EXPERIMENTS = [
    {
        "name": "xgb_depth4_long_native_nan",
        "params": {
            "n_estimators": 3000,
            "max_depth": 4,
            "learning_rate": 0.015,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 20,
            "reg_lambda": 5.0,
            "reg_alpha": 0.0,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "name": "xgb_depth5_long_native_nan",
        "params": {
            "n_estimators": 2500,
            "max_depth": 5,
            "learning_rate": 0.020,
            "subsample": 0.82,
            "colsample_bytree": 0.82,
            "min_child_weight": 25,
            "reg_lambda": 7.0,
            "reg_alpha": 0.25,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
    {
        "name": "xgb_depth6_long_native_nan",
        "params": {
            "n_estimators": 2200,
            "max_depth": 6,
            "learning_rate": 0.020,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "min_child_weight": 30,
            "reg_lambda": 8.0,
            "reg_alpha": 0.50,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
    },
]


# ============================================================
# SPLIT / DATA HELPERS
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
    df[RESIDUAL_COL] = pd.to_numeric(df[RESIDUAL_COL], errors="coerce")

    target_arr = df[TARGET_COL].to_numpy(dtype=float)
    no2_arr = df["no2"].to_numpy(dtype=float)
    residual_arr = df[RESIDUAL_COL].to_numpy(dtype=float)

    mask = (
        df[TARGET_COL].notna()
        & df["no2"].notna()
        & df[RESIDUAL_COL].notna()
        & np.isfinite(target_arr)
        & np.isfinite(no2_arr)
        & np.isfinite(residual_arr)
        & (df[TARGET_COL] >= 0)
        & (df["no2"] >= 0)
    )

    df = df.loc[mask].copy()

    dropped = before - len(df)
    print(f"{split_name}: dropped {dropped} rows with missing/nonfinite target/no2/residual")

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


def get_feature_columns(df: pd.DataFrame):
    if FEATURE_META_JSON.exists():
        with open(FEATURE_META_JSON, "r") as f:
            meta = json.load(f)

        feature_cols = meta["numeric_feature_cols"]
        feature_cols = [c for c in feature_cols if c in df.columns]

    else:
        non_features = {
            "date",
            "target_date",
            "grid_id",
            POINT_CODE_COL,
            TARGET_COL,
            RESIDUAL_COL,
            "spike_label",
        }

        feature_cols = [
            c for c in df.columns
            if c not in non_features
            and pd.api.types.is_numeric_dtype(df[c])
        ]

    leakage_cols = {
        TARGET_COL,
        RESIDUAL_COL,
        "spike_label",
        "target_date",
    }

    bad = [c for c in feature_cols if c in leakage_cols]

    if bad:
        raise ValueError(f"Leaky columns found in feature list: {bad}")

    all_missing_cols = [c for c in feature_cols if df[c].notna().sum() == 0]

    if all_missing_cols:
        print("\nDropping all-missing numeric columns:")
        for c in all_missing_cols:
            print("  ", c)

    feature_cols = [c for c in feature_cols if c not in all_missing_cols]

    return feature_cols


def prepare_numeric_for_xgb(train_df, val_df, test_df, feature_cols):
    """
    Native-NaN preparation for XGBoost.

    This intentionally DOES NOT median-impute.
    XGBoost can learn default directions for missing values, and in this
    satellite setting missingness may itself carry useful signal.

    We still:
    - drop columns entirely missing in train
    - convert +/-inf to NaN
    - cast to float32
    """
    all_missing_train_cols = [
        c for c in feature_cols
        if train_df[c].notna().sum() == 0
    ]

    if all_missing_train_cols:
        print("\nDropping columns that are all-missing in TRAIN:")
        for c in all_missing_train_cols:
            print("  ", c)

    feature_cols = [c for c in feature_cols if c not in all_missing_train_cols]

    X_train_df = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X_val_df = val_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X_test_df = test_df[feature_cols].replace([np.inf, -np.inf], np.nan)

    for name, X_df in [("train", X_train_df), ("val", X_val_df), ("test", X_test_df)]:
        arr = X_df.to_numpy(dtype=np.float32)
        if np.isinf(arr).any():
            raise ValueError(f"X_{name} still contains inf values after replacement.")

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_val = X_val_df.to_numpy(dtype=np.float32)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    with open(OUTPUT_DIR / "final_used_spike_features.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    missing_summary = pd.DataFrame({
        "feature": feature_cols,
        "train_missing_frac": X_train_df.isna().mean().to_numpy(),
        "val_missing_frac": X_val_df.isna().mean().to_numpy(),
        "test_missing_frac": X_test_df.isna().mean().to_numpy(),
    }).sort_values("train_missing_frac", ascending=False)

    missing_summary.to_csv(OUTPUT_DIR / "feature_missingness_summary.csv", index=False)

    return X_train, X_val, X_test, feature_cols


def add_spike_labels(train_df, val_df, test_df):
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    threshold = float(train_df[RESIDUAL_COL].quantile(SPIKE_QUANTILE))

    for split_df in [train_df, val_df, test_df]:
        split_df["spike_label"] = (
            split_df[RESIDUAL_COL].to_numpy(dtype=float) >= threshold
        ).astype("int8")

    print("\nSpike definition")
    print(f"Residual column: {RESIDUAL_COL}")
    print(f"Spike quantile from TRAIN only: {SPIKE_QUANTILE:.2f}")
    print(f"Spike residual threshold: {threshold:.8e}")

    for name, split_df in [
        ("Train", train_df),
        ("Val", val_df),
        ("Test", test_df),
    ]:
        rate = float(split_df["spike_label"].mean())
        count = int(split_df["spike_label"].sum())
        print(f"{name} spike rows: {count} / {len(split_df)} ({rate:.4%})")

    threshold_info = {
        "spike_quantile": SPIKE_QUANTILE,
        "spike_residual_threshold": threshold,
        "residual_col": RESIDUAL_COL,
        "target_col": TARGET_COL,
        "definition": "spike_label = actual_no2_change_t_plus_1 >= train_quantile_threshold",
    }

    with open(OUTPUT_DIR / "spike_threshold.json", "w") as f:
        json.dump(threshold_info, f, indent=2)

    return train_df, val_df, test_df, threshold


# ============================================================
# METRIC HELPERS
# ============================================================
def safe_roc_auc(y_true, proba):
    if len(np.unique(y_true)) < 2:
        return float("nan")

    return float(roc_auc_score(y_true, proba))


def threshold_metrics(y_true, proba, threshold):
    y_pred = (proba >= threshold).astype(int)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "predicted_positive_rate": float(y_pred.mean()),
    }


def metrics_at_top_fraction(y_true, proba, frac):
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).astype(float)

    n = max(1, int(round(len(proba) * frac)))
    order = np.argsort(proba)[::-1]
    selected = order[:n]

    selected_spikes = int(y_true[selected].sum())
    total_spikes = int(y_true.sum())

    precision = selected_spikes / n
    recall = selected_spikes / max(total_spikes, 1)
    baseline_rate = float(y_true.mean())
    lift = precision / baseline_rate if baseline_rate > 0 else float("nan")

    return {
        "top_fraction": float(frac),
        "n_selected": int(n),
        "precision_at_top_frac": float(precision),
        "recall_at_top_frac": float(recall),
        "lift_at_top_frac": float(lift),
        "selected_spikes": selected_spikes,
        "total_spikes": total_spikes,
        "baseline_spike_rate": baseline_rate,
    }


def best_fbeta_threshold(y_true, proba, beta=2.0):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    precision = precision[:-1]
    recall = recall[:-1]

    beta2 = beta ** 2
    denom = beta2 * precision + recall

    score = np.where(
        denom > 0,
        (1 + beta2) * precision * recall / denom,
        0.0,
    )

    if len(score) == 0:
        return 0.5

    best_idx = int(np.argmax(score))
    return float(thresholds[best_idx])


def evaluate_probabilities(split_name, y_true, proba, experiment_name):
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).astype(float)

    return {
        "experiment": experiment_name,
        "split": split_name,
        "n_rows": int(len(y_true)),
        "spike_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": safe_roc_auc(y_true, proba),
        "mean_predicted_prob": float(np.mean(proba)),
        "mean_prob_true_spikes": float(np.mean(proba[y_true == 1])) if np.any(y_true == 1) else float("nan"),
        "mean_prob_non_spikes": float(np.mean(proba[y_true == 0])) if np.any(y_true == 0) else float("nan"),
    }


def make_probability_bins(y_true, proba, experiment_name, split_name, n_bins=10):
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).astype(int),
        "proba": np.asarray(proba).astype(float),
    })

    try:
        df["prob_bin"] = pd.qcut(df["proba"], q=n_bins, duplicates="drop")
    except ValueError:
        df["prob_bin"] = pd.cut(df["proba"], bins=n_bins)

    out = (
        df.groupby("prob_bin", observed=True)
        .agg(
            n_rows=("y_true", "size"),
            mean_predicted_prob=("proba", "mean"),
            actual_spike_rate=("y_true", "mean"),
            n_spikes=("y_true", "sum"),
        )
        .reset_index()
    )

    out["prob_bin"] = out["prob_bin"].astype(str)
    out["experiment"] = experiment_name
    out["split"] = split_name

    return out


def save_feature_importance(model, feature_cols, experiment_name):
    if not hasattr(model, "feature_importances_"):
        return None

    imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    })

    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)

    out_path = OUTPUT_DIR / f"{experiment_name}_feature_importance.csv"
    imp.to_csv(out_path, index=False)

    print(f"\nTop 40 feature importances for {experiment_name}:")
    print(imp.head(40))

    return imp


def get_best_iteration_info(model):
    best_iteration = getattr(model, "best_iteration", None)
    best_score = getattr(model, "best_score", None)
    best_ntree_limit = getattr(model, "best_ntree_limit", None)

    return {
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
        "best_score": float(best_score) if best_score is not None else None,
        "best_ntree_limit": int(best_ntree_limit) if best_ntree_limit is not None else None,
    }


def predict_proba_positive(model, X):
    return model.predict_proba(X)[:, 1]


# ============================================================
# XGBOOST TRAINING
# ============================================================
def build_xgb_model(params):
    """
    Different xgboost versions disagree about whether early_stopping_rounds
    belongs in __init__ or fit(). This helper handles both common cases.
    """
    params = dict(params)

    try:
        model = XGBClassifier(
            **params,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )
        return model, "constructor"
    except TypeError:
        model = XGBClassifier(**params)
        return model, "fit"


def fit_xgb_model(model, early_stopping_location, X_train, y_train, X_val, y_val):
    if early_stopping_location == "constructor":
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=VERBOSE_EVAL,
        )
        return model

    try:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=VERBOSE_EVAL,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )
    except TypeError:
        print(
            "\nWARNING: This xgboost version did not accept early_stopping_rounds "
            "in either constructor or fit(). Training will run all estimators."
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=VERBOSE_EVAL,
        )

    return model


def evaluate_experiment(
    experiment_name,
    model,
    X_val,
    y_val,
    X_test,
    y_test,
    val_df,
    test_df,
):
    val_proba = predict_proba_positive(model, X_val)
    test_proba = predict_proba_positive(model, X_test)

    prob_metrics = [
        evaluate_probabilities("val", y_val, val_proba, experiment_name),
        evaluate_probabilities("test", y_test, test_proba, experiment_name),
    ]

    best_val_f2_threshold = best_fbeta_threshold(y_val, val_proba, beta=2.0)

    threshold_rows = []

    for split_name, y, proba in [
        ("val", y_val, val_proba),
        ("test", y_test, test_proba),
    ]:
        for threshold_name, threshold in [
            ("0.50", 0.50),
            ("best_val_f2", best_val_f2_threshold),
        ]:
            row = threshold_metrics(y, proba, threshold)
            row["experiment"] = experiment_name
            row["split"] = split_name
            row["threshold_name"] = threshold_name
            threshold_rows.append(row)

    top_rows = []

    for split_name, y, proba in [
        ("val", y_val, val_proba),
        ("test", y_test, test_proba),
    ]:
        for frac in [0.01, 0.02, 0.05, 0.10, 0.20]:
            row = metrics_at_top_fraction(y, proba, frac)
            row["experiment"] = experiment_name
            row["split"] = split_name
            top_rows.append(row)

    val_bins = make_probability_bins(y_val, val_proba, experiment_name, "val", n_bins=10)
    test_bins = make_probability_bins(y_test, test_proba, experiment_name, "test", n_bins=10)

    val_predictions = val_df[
        ["date", "target_date", "grid_id", TARGET_COL, "no2", RESIDUAL_COL, "spike_label"]
    ].copy()

    val_predictions["spike_probability"] = val_proba
    val_predictions["pred_spike_best_val_f2"] = (
        val_proba >= best_val_f2_threshold
    ).astype("int8")

    test_predictions = test_df[
        ["date", "target_date", "grid_id", TARGET_COL, "no2", RESIDUAL_COL, "spike_label"]
    ].copy()

    test_predictions["spike_probability"] = test_proba
    test_predictions["pred_spike_best_val_f2"] = (
        test_proba >= best_val_f2_threshold
    ).astype("int8")

    return {
        "val_proba": val_proba,
        "test_proba": test_proba,
        "prob_metrics": prob_metrics,
        "threshold_rows": threshold_rows,
        "top_rows": top_rows,
        "val_bins": val_bins,
        "test_bins": test_bins,
        "val_predictions": val_predictions,
        "test_predictions": test_predictions,
        "best_val_f2_threshold": best_val_f2_threshold,
    }


def run_xgb_experiment(
    experiment,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    val_df,
    test_df,
    feature_cols,
    scale_pos_weight,
):
    experiment_name = experiment["name"]

    print("\n" + "=" * 80)
    print(f"Training experiment: {experiment_name}")
    print("=" * 80)

    params = dict(experiment["params"])
    params["scale_pos_weight"] = scale_pos_weight

    model, early_stopping_location = build_xgb_model(params)

    print("\nXGBoost parameters:")
    print(json.dumps(params, indent=2))
    print(f"Early stopping rounds: {EARLY_STOPPING_ROUNDS}")
    print(f"Early stopping location: {early_stopping_location}")

    model = fit_xgb_model(
        model,
        early_stopping_location,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    best_info = get_best_iteration_info(model)
    print("\nBest iteration info:")
    print(best_info)

    results = evaluate_experiment(
        experiment_name,
        model,
        X_val,
        y_val,
        X_test,
        y_test,
        val_df,
        test_df,
    )

    model_path = OUTPUT_DIR / f"{experiment_name}.joblib"
    joblib.dump(model, model_path)

    save_feature_importance(model, feature_cols, experiment_name)

    val_pr_auc = [
        row["pr_auc"]
        for row in results["prob_metrics"]
        if row["split"] == "val"
    ][0]

    test_pr_auc = [
        row["pr_auc"]
        for row in results["prob_metrics"]
        if row["split"] == "test"
    ][0]

    test_top10_precision = [
        row["precision_at_top_frac"]
        for row in results["top_rows"]
        if row["split"] == "test" and abs(row["top_fraction"] - 0.10) < 1e-12
    ][0]

    val_top10_precision = [
        row["precision_at_top_frac"]
        for row in results["top_rows"]
        if row["split"] == "val" and abs(row["top_fraction"] - 0.10) < 1e-12
    ][0]

    summary = {
        "experiment": experiment_name,
        "model_path": str(model_path),
        "val_pr_auc": float(val_pr_auc),
        "test_pr_auc": float(test_pr_auc),
        "val_top10_precision": float(val_top10_precision),
        "test_top10_precision": float(test_top10_precision),
        "best_val_f2_threshold": float(results["best_val_f2_threshold"]),
        **best_info,
    }

    print("\nExperiment summary:")
    print(json.dumps(summary, indent=2))

    return model, results, summary


# ============================================================
# OPTIONAL LOGISTIC BASELINE
# ============================================================
def train_logistic_baseline(X_train, y_train, X_val, y_val, X_test, y_test):
    print("\nTraining logistic-regression baseline...")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )

    clf.fit(X_train_scaled, y_train)

    val_proba = clf.predict_proba(X_val_scaled)[:, 1]
    test_proba = clf.predict_proba(X_test_scaled)[:, 1]

    val_metrics = evaluate_probabilities(
        "val_logistic",
        y_val,
        val_proba,
        "logistic_baseline",
    )

    test_metrics = evaluate_probabilities(
        "test_logistic",
        y_test,
        test_proba,
        "logistic_baseline",
    )

    print("\nLogistic baseline metrics:")
    print(pd.DataFrame([val_metrics, test_metrics]))

    joblib.dump(clf, OUTPUT_DIR / "logistic_spike_classifier.joblib")
    joblib.dump(imputer, OUTPUT_DIR / "logistic_imputer.joblib")
    joblib.dump(scaler, OUTPUT_DIR / "logistic_scaler.joblib")

    pd.DataFrame([val_metrics, test_metrics]).to_csv(
        OUTPUT_DIR / "logistic_metrics.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading:", INPUT_CSV.resolve())

    df = pd.read_csv(INPUT_CSV)

    df["date"] = pd.to_datetime(df["date"])

    if "target_date" in df.columns:
        df["target_date"] = pd.to_datetime(df["target_date"])

    if RESIDUAL_COL not in df.columns:
        if TARGET_COL not in df.columns or "no2" not in df.columns:
            raise ValueError(
                f"Missing {RESIDUAL_COL}, and cannot compute it because "
                f"{TARGET_COL} or no2 is missing."
            )

        df[RESIDUAL_COL] = df[TARGET_COL] - df["no2"]

    if POINT_CODE_COL not in df.columns:
        raise ValueError(
            f"Missing {POINT_CODE_COL}. Run the spike preprocessing script first."
        )

    feature_cols = get_feature_columns(df)

    train_df, val_df, test_df = chronological_split(df)

    train_df = filter_finite_supervised_rows(train_df, "Train")
    val_df = filter_finite_supervised_rows(val_df, "Val")
    test_df = filter_finite_supervised_rows(test_df, "Test")

    train_df = maybe_subsample_train(train_df)

    train_df, val_df, test_df, spike_threshold = add_spike_labels(
        train_df,
        val_df,
        test_df,
    )

    print("\nRows:")
    print("Train:", len(train_df))
    print("Val:  ", len(val_df))
    print("Test: ", len(test_df))

    print("\nDate ranges:")
    print("Train:", train_df["date"].min(), "->", train_df["date"].max())
    print("Val:  ", val_df["date"].min(), "->", val_df["date"].max())
    print("Test: ", test_df["date"].min(), "->", test_df["date"].max())

    print("\nInitial numeric feature count:", len(feature_cols))

    X_train, X_val, X_test, feature_cols = prepare_numeric_for_xgb(
        train_df,
        val_df,
        test_df,
        feature_cols,
    )

    y_train = train_df["spike_label"].to_numpy(dtype=np.int8)
    y_val = val_df["spike_label"].to_numpy(dtype=np.int8)
    y_test = test_df["spike_label"].to_numpy(dtype=np.int8)

    print("\nFinal numeric feature count after dropping unusable columns:", len(feature_cols))

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)

    if n_pos == 0:
        raise ValueError("No positive spike rows in training data. Lower SPIKE_QUANTILE.")

    scale_pos_weight = n_neg / n_pos

    print("\nClass balance")
    print("Train positives:", n_pos)
    print("Train negatives:", n_neg)
    print("scale_pos_weight:", scale_pos_weight)

    all_probability_metrics = []
    all_threshold_metrics = []
    all_top_fraction_metrics = []
    all_calibration_bins = []
    experiment_summaries = []

    best_model = None
    best_results = None
    best_summary = None

    for experiment in XGB_EXPERIMENTS:
        model, results, summary = run_xgb_experiment(
            experiment,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            val_df,
            test_df,
            feature_cols,
            scale_pos_weight,
        )

        all_probability_metrics.extend(results["prob_metrics"])
        all_threshold_metrics.extend(results["threshold_rows"])
        all_top_fraction_metrics.extend(results["top_rows"])
        all_calibration_bins.append(results["val_bins"])
        all_calibration_bins.append(results["test_bins"])
        experiment_summaries.append(summary)

        if best_summary is None or summary["val_pr_auc"] > best_summary["val_pr_auc"]:
            best_model = model
            best_results = results
            best_summary = summary

    probability_metrics_df = pd.DataFrame(all_probability_metrics)
    threshold_metrics_df = pd.DataFrame(all_threshold_metrics)
    top_fraction_metrics_df = pd.DataFrame(all_top_fraction_metrics)
    calibration_bins_df = pd.concat(all_calibration_bins, ignore_index=True)
    experiment_summary_df = pd.DataFrame(experiment_summaries)

    probability_metrics_df.to_csv(
        OUTPUT_DIR / "all_xgb_probability_metrics.csv",
        index=False,
    )

    threshold_metrics_df.to_csv(
        OUTPUT_DIR / "all_xgb_threshold_metrics.csv",
        index=False,
    )

    top_fraction_metrics_df.to_csv(
        OUTPUT_DIR / "all_xgb_top_fraction_metrics.csv",
        index=False,
    )

    calibration_bins_df.to_csv(
        OUTPUT_DIR / "all_xgb_probability_calibration_bins.csv",
        index=False,
    )

    experiment_summary_df.to_csv(
        OUTPUT_DIR / "xgb_experiment_summary.csv",
        index=False,
    )

    if best_model is None or best_results is None or best_summary is None:
        raise RuntimeError("No XGBoost experiment completed successfully.")

    joblib.dump(best_model, OUTPUT_DIR / "best_xgb_spike_classifier.joblib")

    best_experiment = best_summary["experiment"]

    best_results["val_predictions"].to_csv(
        OUTPUT_DIR / "best_val_spike_predictions.csv",
        index=False,
    )

    best_results["test_predictions"].to_csv(
        OUTPUT_DIR / "best_test_spike_predictions.csv",
        index=False,
    )

    model_config = {
        "best_experiment": best_experiment,
        "selection_metric": "val_pr_auc",
        "best_summary": best_summary,
        "spike_quantile": SPIKE_QUANTILE,
        "spike_residual_threshold": spike_threshold,
        "feature_count": len(feature_cols),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_spike_rate": float(y_train.mean()),
        "val_spike_rate": float(y_val.mean()),
        "test_spike_rate": float(y_test.mean()),
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "experiments": XGB_EXPERIMENTS,
    }

    with open(OUTPUT_DIR / "best_xgb_spike_model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)

    if TRAIN_LOGISTIC_BASELINE:
        train_logistic_baseline(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        )

    print("\n" + "=" * 80)
    print("ALL EXPERIMENT SUMMARIES")
    print("=" * 80)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print(experiment_summary_df.sort_values("val_pr_auc", ascending=False))

    print("\n" + "=" * 80)
    print("TOP-FRACTION METRICS")
    print("=" * 80)

    print(
        top_fraction_metrics_df
        .sort_values(["split", "top_fraction", "experiment"])
        .reset_index(drop=True)
    )

    print("\n" + "=" * 80)
    print("BEST MODEL")
    print("=" * 80)

    print(json.dumps(best_summary, indent=2))

    print("\nSaved:")
    print("Best model:", (OUTPUT_DIR / "best_xgb_spike_classifier.joblib").resolve())
    print("Best config:", (OUTPUT_DIR / "best_xgb_spike_model_config.json").resolve())
    print("Experiment summary:", (OUTPUT_DIR / "xgb_experiment_summary.csv").resolve())
    print("All probability metrics:", (OUTPUT_DIR / "all_xgb_probability_metrics.csv").resolve())
    print("All threshold metrics:", (OUTPUT_DIR / "all_xgb_threshold_metrics.csv").resolve())
    print("All top-fraction metrics:", (OUTPUT_DIR / "all_xgb_top_fraction_metrics.csv").resolve())
    print("Best val predictions:", (OUTPUT_DIR / "best_val_spike_predictions.csv").resolve())
    print("Best test predictions:", (OUTPUT_DIR / "best_test_spike_predictions.csv").resolve())

    print("\nMost important files to inspect:")
    print("  india_no2_spike_models_xgb_tuned/xgb_experiment_summary.csv")
    print("  india_no2_spike_models_xgb_tuned/all_xgb_top_fraction_metrics.csv")
    print("  india_no2_spike_models_xgb_tuned/best_test_spike_predictions.csv")


if __name__ == "__main__":
    main()
