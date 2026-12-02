"""基线 + 阈值规则 + 简单模型的统一入口。"""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    STATE_HAS_BIKES, STATE_EMPTY_RISK, STATE_INSUFFICIENT,
    THRESHOLDS, DEFAULT_MIN_HAS, DEFAULT_TREND_THRESH,
)


# ---------- 基线 ----------
def predict_baseline_inventory_unchanged(df: pd.DataFrame) -> pd.Series:
    """库存不变基线：10min 后库存 = 当前库存。

    输出 label 维度的预测：True = 预测会空站。
    """
    # 空站 = 当前 free_bikes == 0
    pred_empty = df["free_bikes_now"] == 0
    return pred_empty


# ---------- 阈值规则 ----------
def predict_threshold_rule(df: pd.DataFrame, city: str | None = None) -> pd.Series:
    """结合当前库存 + 近期趋势的启发式规则。

    - free_bikes_now == 0 → empty_risk（必空）
    - free_bikes_now <= min_has 且 trend < trend_thresh → empty_risk
    - free_bikes_now > min_has → has_bikes
    - free_bikes_now 在中间且趋势平稳 → has_bikes

    阈值按城市取，未识别则用 DEFAULT。
    """
    th = THRESHOLDS.get(city, {"min_has": DEFAULT_MIN_HAS,
                               "trend_thresh": DEFAULT_TREND_THRESH})
    min_has = th["min_has"]
    trend_thresh = th["trend_thresh"]

    fb = df["free_bikes_now"].fillna(0)
    delta5 = df.get("delta_5min", pd.Series(0, index=df.index)).fillna(0)
    delta15 = df.get("delta_15min", pd.Series(0, index=df.index)).fillna(0)
    trend = delta5 + 0.5 * delta15

    states = pd.Series(STATE_HAS_BIKES, index=df.index, dtype="object")

    states[fb <= 0] = STATE_EMPTY_RISK
    states[(fb <= min_has) & (trend < trend_thresh)] = STATE_EMPTY_RISK
    states[fb >= min_has + 1] = STATE_HAS_BIKES
    states[(fb.isna()) | (trend.isna())] = STATE_INSUFFICIENT

    return states


# ---------- 逻辑回归（第一个可训练模型）----------
LR_FEATURES = [
    "free_bikes_now", "delta_5min", "delta_15min",
    "fb_mean_5min", "fb_mean_15min",
    "hour", "dayofweek", "is_weekend", "is_peak",
]


def train_logistic(X_train: pd.DataFrame, y_train: pd.Series,
                   features: list[str] | None = None):
    features = features or LR_FEATURES
    X = X_train[features].fillna(0)
    y = y_train.astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    return pipe, features


def predict_logistic(model, X: pd.DataFrame, features: list[str]) -> pd.Series:
    proba = model.predict_proba(X[features].fillna(0))[:, 1]  # P(empty)
    # 默认 0.5 阈值；跑过指标后再调
    pred = (proba >= 0.5).astype(bool)
    return pred, proba
