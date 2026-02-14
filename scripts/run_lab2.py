import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import learning_curve

from src.config import TARGET, NUM_FEATURES, CAT_FEATURES, CAT_COLS
from src.data_io import load_hh_csv
from src.preprocess import clip_target_quantiles, add_text_features, split_by_published_at
from src.baseline import baseline_median_value, evaluate_baseline
from src.metrics import evaluate_model, evaluate_manual
from src.models_sklearn import (
    build_preprocessor,
    build_linear_regression_pipeline,
    build_ridge_pipeline,
    ridge_grid_search,
    mae_vs_alpha_curve,
)
from src.models_manual import manual_ridge_hyperparam_search


def main():
    os.makedirs("reports/figures", exist_ok=True)

    df = load_hh_csv("hh_data.csv")

    print("Размер датасета:", df.shape)
    print("\nКолонки:")
    print(df.columns.tolist())

    print("\nСтатистика таргета:")
    print(df[TARGET].describe())

    # 1) histogram
    plt.figure(figsize=(8, 4))
    plt.hist(df[TARGET], bins=50)
    plt.title("Распределение salary_mid")
    plt.xlabel("Зарплата, руб")
    plt.ylabel("Количество вакансий")
    plt.savefig("reports/figures/01_salary_mid_hist.png", dpi=150, bbox_inches="tight")
    plt.show()

    # 2) boxplot
    plt.figure(figsize=(6, 2))
    plt.boxplot(df[TARGET], vert=False)
    plt.title("Boxplot salary_mid")
    plt.savefig("reports/figures/02_salary_mid_boxplot.png", dpi=150, bbox_inches="tight")
    plt.show()

    # clipping
    df = clip_target_quantiles(df, TARGET, q_low=0.01, q_high=0.99)

    # text features
    df = add_text_features(df)

    # categorical counts
    print("\nКатегориальные признаки (value_counts):")
    for col in CAT_COLS:
        print(f"\n{col}:")
        print(df[col].value_counts())

    # time split
    train_df, val_df, test_df = split_by_published_at(df, time_col="published_at")
    print("\nSplit:")
    print("Train:", train_df.shape)
    print("Val:", val_df.shape)
    print("Test:", test_df.shape)

    # baseline
    baseline_value = baseline_median_value(train_df, TARGET)
    print("\nBaseline median:", baseline_value)

    evaluate_baseline(train_df, TARGET, baseline_value, "Train")
    evaluate_baseline(val_df, TARGET, baseline_value, "Validation")
    evaluate_baseline(test_df, TARGET, baseline_value, "Test")

    # data for models
    X_train = train_df[NUM_FEATURES + CAT_FEATURES]
    y_train = train_df[TARGET]

    X_val = val_df[NUM_FEATURES + CAT_FEATURES]
    y_val = val_df[TARGET]

    X_test = test_df[NUM_FEATURES + CAT_FEATURES]
    y_test = test_df[TARGET]

    # preprocess + linear regression
    preprocessor = build_preprocessor(NUM_FEATURES, CAT_FEATURES)

    model_lr = build_linear_regression_pipeline(preprocessor)
    model_lr.fit(X_train, y_train)

    print("\nLinearRegression:")
    evaluate_model(model_lr, X_train, y_train, "Train")
    evaluate_model(model_lr, X_val, y_val, "Validation")
    evaluate_model(model_lr, X_test, y_test, "Test")

    # ridge + grid search
    model_ridge = build_ridge_pipeline(preprocessor, random_state=42)
    grid = ridge_grid_search(model_ridge, X_train, y_train)

    print("\nRidge GridSearch:")
    print("Best params:", grid.best_params_)
    print("Best CV MAE:", -grid.best_score_)

    best_model = grid.best_estimator_

    evaluate_model(best_model, X_train, y_train, "Train")
    evaluate_model(best_model, X_val, y_val, "Validation")
    evaluate_model(best_model, X_test, y_test, "Test")

    # 3) MAE vs alpha
    alphas, train_mae, val_mae = mae_vs_alpha_curve(
        preprocessor,
        X_train,
        y_train,
        X_val,
        y_val,
        alphas=np.logspace(-3, 3, 15)
    )

    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, train_mae, label="Train MAE")
    plt.semilogx(alphas, val_mae, label="Validation MAE")
    plt.xlabel("alpha (regularization strength)")
    plt.ylabel("MAE")
    plt.title("MAE vs regularization strength (Ridge)")
    plt.legend()
    plt.grid(True)
    plt.savefig("reports/figures/03_ridge_mae_vs_alpha.png", dpi=150, bbox_inches="tight")
    plt.show()

    # 4) learning curve (Linear Regression)
    train_sizes, train_scores, val_scores = learning_curve(
        model_lr,
        X_train,
        y_train,
        scoring="neg_mean_absolute_error",
        train_sizes=np.linspace(0.1, 1.0, 5),
        cv=5,
        n_jobs=-1
    )

    train_mae_lc = -train_scores.mean(axis=1)
    val_mae_lc = -val_scores.mean(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mae_lc, marker="o", label="Train MAE")
    plt.plot(train_sizes, val_mae_lc, marker="o", label="Validation MAE")
    plt.xlabel("Training set size")
    plt.ylabel("MAE")
    plt.title("Learning curve (Linear Regression)")
    plt.legend()
    plt.grid(True)
    plt.savefig("reports/figures/04_learning_curve_lr.png", dpi=150, bbox_inches="tight")
    plt.show()

    # manual ridge
    X_train_prep = preprocessor.fit_transform(X_train)
    X_val_prep = preprocessor.transform(X_val)
    X_test_prep = preprocessor.transform(X_test)

    manual_model, manual_params, manual_best_mae = manual_ridge_hyperparam_search(
        X_train_prep,
        y_train,
        X_val_prep,
        y_val,
        alphas=(0.01, 0.1, 1.0, 10.0),
        fit_intercepts=(True, False),
    )

    print("\nManual Ridge:")
    print("Best params:", manual_params)
    print("Best validation MAE:", manual_best_mae)

    evaluate_manual(manual_model, X_train_prep, y_train, "Train")
    evaluate_manual(manual_model, X_val_prep, y_val, "Validation")
    evaluate_manual(manual_model, X_test_prep, y_test, "Test")


if __name__ == "__main__":
    main()
