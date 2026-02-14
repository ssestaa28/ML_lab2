import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def baseline_median_value(train_df, target: str) -> float:
    return float(train_df[target].median())


def evaluate_baseline(df_part, target: str, baseline_value: float, name: str) -> None:
    y_true = df_part[target]
    y_pred = np.full(len(df_part), baseline_value)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"{name}:")
    print(f"  MAE  = {mae:.2f}")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  R2   = {r2:.4f}")
