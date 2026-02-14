import numpy as np
from sklearn.metrics import mean_absolute_error


class RidgeRegressionManual:
    def __init__(self, alpha=1.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        if self.fit_intercept:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        n_features = X.shape[1]
        I = np.eye(n_features)

        if self.fit_intercept:
            I[0, 0] = 0

        A = X.T @ X + self.alpha * I
        b = X.T @ y

        w = np.linalg.solve(A, b)

        if self.fit_intercept:
            self.intercept_ = w[0]
            self.coef_ = w[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = w

        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def manual_ridge_hyperparam_search(
    X_train_prep,
    y_train,
    X_val_prep,
    y_val,
    alphas=(0.01, 0.1, 1.0, 10.0),
    fit_intercepts=(True, False),
):
    best_score = float("inf")
    best_params = None
    best_model = None

    for alpha in alphas:
        for fit_intercept in fit_intercepts:
            model = RidgeRegressionManual(alpha=alpha, fit_intercept=fit_intercept)
            model.fit(X_train_prep, y_train)

            y_val_pred = model.predict(X_val_prep)
            mae = mean_absolute_error(y_val, y_val_pred)

            if mae < best_score:
                best_score = mae
                best_params = (alpha, fit_intercept)
                best_model = model

    return best_model, best_params, best_score
