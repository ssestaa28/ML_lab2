import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error


def build_preprocessor(num_features: list[str], cat_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )


def build_linear_regression_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LinearRegression())
        ]
    )


def build_ridge_pipeline(preprocessor: ColumnTransformer, random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(random_state=random_state))
        ]
    )


def ridge_grid_search(model_ridge: Pipeline, X_train, y_train):
    param_grid = {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        "model__fit_intercept": [True, False],
    }

    grid = GridSearchCV(
        model_ridge,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=5,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    return grid


def mae_vs_alpha_curve(preprocessor: ColumnTransformer, X_train, y_train, X_val, y_val, alphas=None):
    if alphas is None:
        alphas = np.logspace(-3, 3, 15)

    train_mae = []
    val_mae = []

    for alpha in alphas:
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", Ridge(alpha=alpha))
            ]
        )
        model.fit(X_train, y_train)

        train_mae.append(mean_absolute_error(y_train, model.predict(X_train)))
        val_mae.append(mean_absolute_error(y_val, model.predict(X_val)))

    return alphas, train_mae, val_mae
