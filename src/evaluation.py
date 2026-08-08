"""Model egitimi, hiperparametre arama ve metrik hesaplama yardimcilari."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def fit_best_estimator(model, param_grid, X_train, y_train, cv=5):
    """param_grid varsa GridSearchCV ile en iyi modeli, yoksa modeli dogrudan egitir."""
    if param_grid:
        search = GridSearchCV(model, param_grid, cv=cv, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        return search.best_estimator_, search.best_params_
    model.fit(X_train, y_train)
    return model, {}


def cross_validated_r2(estimator, X, y, folds=5, random_state=42):
    """5 katli capraz dogrulama ile R2 skorunun ortalama ve std sapmasini hesaplar."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(estimator, X, y, cv=kf, scoring="r2")
    return scores.mean(), scores.std(), scores


def build_comparison_table(results: list) -> pd.DataFrame:
    df = pd.DataFrame(results)
    return df.sort_values("RMSE", ascending=True).reset_index(drop=True)
