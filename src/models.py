"""Karsilastirilacak regresyon modellerinin ve hiperparametre gridlerinin tanimi."""

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# Her model icin: (kategori, model, gridsearch parametreleri ya da None)
MODEL_REGISTRY = {
    "Linear Regression (Baseline)": {
        "category": "Duzenlilestirilmemis (Baseline)",
        "model": LinearRegression(),
        "param_grid": None,
    },
    "Ridge": {
        "category": "Duzenlilestirilmis (Regularized)",
        "model": Ridge(),
        "param_grid": {"alpha": [0.01, 0.1, 1, 10, 100]},
    },
    "Lasso": {
        "category": "Duzenlilestirilmis (Regularized)",
        "model": Lasso(max_iter=20000),
        "param_grid": {"alpha": [0.001, 0.01, 0.1, 1, 10]},
    },
    "ElasticNet": {
        "category": "Duzenlilestirilmis (Regularized)",
        "model": ElasticNet(max_iter=20000),
        "param_grid": {"alpha": [0.001, 0.01, 0.1, 1], "l1_ratio": [0.2, 0.5, 0.8]},
    },
    "SVR (RBF)": {
        "category": "Kernel Tabanli",
        "model": SVR(kernel="rbf"),
        "param_grid": {"C": [1, 10, 100], "gamma": ["scale", "auto"], "epsilon": [0.1, 1, 5]},
    },
    "Decision Tree": {
        "category": "Agac Tabanli",
        "model": DecisionTreeRegressor(random_state=42),
        "param_grid": {"max_depth": [3, 4, 5, 6]},
    },
    "Random Forest": {
        "category": "Agac Tabanli & Topluluk (Ensemble)",
        "model": RandomForestRegressor(random_state=42, n_jobs=-1),
        "param_grid": {"n_estimators": [200, 300], "max_depth": [4, 5, 6]},
    },
    "Gradient Boosting": {
        "category": "Agac Tabanli & Topluluk (Ensemble)",
        "model": GradientBoostingRegressor(random_state=42),
        "param_grid": {"n_estimators": [150, 250], "max_depth": [2, 3], "learning_rate": [0.03, 0.05, 0.1]},
    },
}

if HAS_XGBOOST:
    MODEL_REGISTRY["XGBoost"] = {
        "category": "Agac Tabanli & Topluluk (Ensemble)",
        "model": XGBRegressor(random_state=42, verbosity=0),
        "param_grid": {"n_estimators": [200, 300], "max_depth": [2, 3], "learning_rate": [0.03, 0.05, 0.1]},
    }

SCALED_MODELS = {"Ridge", "Lasso", "ElasticNet", "SVR (RBF)"}
