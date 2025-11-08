# utils/model_utils.py
import numpy as np
from typing import Tuple, Dict, List, Optional

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def train_random_forest(X_train, y_train) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    if not HAS_XGB:
        return None
    model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test) -> Tuple[Dict[str, float], np.ndarray]:
    pred = model.predict(X_test)

    # MAE
    mae = float(mean_absolute_error(y_test, pred))

    # RMSE, with fallback for old scikit-learn (no “squared” arg)
    try:
        rmse = float(mean_squared_error(y_test, pred, squared=False))
    except TypeError:
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    # R2
    r2 = float(r2_score(y_test, pred))

    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2}
    return metrics, pred


def feature_importance(model, feature_names: List[str]) -> Tuple[List[str], List[float]]:
    try:
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            return [], []
        idx = np.argsort(importances)[::-1]
        names = [feature_names[i] for i in idx]
        vals = [float(importances[i]) for i in idx]
        return names, vals
    except Exception:
        return [], []
