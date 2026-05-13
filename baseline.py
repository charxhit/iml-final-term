import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

INPUT_CSV = "india_no2_preprocessed/model_ready_dataset.csv"

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    return np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100

def evaluate(name, y_true, y_pred):
    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", rmse(y_true, y_pred))
    print("R2:", r2_score(y_true, y_pred))
    print("SMAPE:", smape(y_true, y_pred))

df = pd.read_csv(INPUT_CSV)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "grid_id"])

# same split logic as your model
unique_dates = sorted(df["date"].unique())
n = len(unique_dates)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_dates = set(unique_dates[:train_end])
val_dates = set(unique_dates[train_end:val_end])
test_dates = set(unique_dates[val_end:])

train_df = df[df["date"].isin(train_dates)]
val_df = df[df["date"].isin(val_dates)]
test_df = df[df["date"].isin(test_dates)]

# baseline prediction
val_pred = val_df["no2"]
test_pred = test_df["no2"]

# actual target
y_val = val_df["target_no2_t_plus_1"]
y_test = test_df["target_no2_t_plus_1"]

evaluate("Validation baseline", y_val, val_pred)
evaluate("Test baseline", y_test, test_pred)