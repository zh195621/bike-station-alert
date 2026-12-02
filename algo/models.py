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
    TARGET_COVERAGE, SPATIAL_STRENGTH, SPATIAL_UPGRADE_WINDOW,
)

EPS = 1e-9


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


# ---------- 统一规则（自适应阈值 + 空间修正）----------
def fit_universal(train_df: pd.DataFrame,
                  target_coverage: float = TARGET_COVERAGE,
                  max_min_has: int = 20) -> float:
    """在训练集上自适应搜索 min_has —— coverage >= target_coverage 下 fallback 最低。

    Parameters
    ----------
    train_df : pd.DataFrame
        必须包含列 free_bikes_now, label_empty, data_ok
    target_coverage : float
        有车建议覆盖率下限，默认 0.65
    max_min_has : int
        搜索上限，默认 20

    Returns
    -------
    float
        自适应 min_has（整数型 float）
    """
    fb = train_df["free_bikes_now"].fillna(0)
    y_true = train_df["label_empty"].astype(bool)
    mask = train_df["data_ok"].fillna(False).astype(bool)
    yt_mask = y_true[mask]
    n_total = len(yt_mask)
    n_true_empty = yt_mask.sum()

    best: tuple[float, float, float, float] | None = None  # (min_has, fallback, coverage, recall)

    for mh in range(1, max_min_has + 1):
        # 误差判断：fb <= mh 视为"低库存"
        pred_empty = fb <= (mh + EPS)
        pred_mask = pred_empty[mask]
        n_pred_has = (~pred_mask).sum()
        coverage = n_pred_has / n_total if n_total > 0 else 0.0
        if coverage < (target_coverage - EPS):
            continue
        fallback = ((yt_mask & ~pred_mask).sum() / n_pred_has) if n_pred_has > 0 else 999.0
        recall = ((pred_mask & yt_mask).sum() / n_true_empty) if n_true_empty > 0 else 999.0
        if best is None or fallback < best[1] - EPS:
            best = (float(mh), fallback, coverage, recall)

    if best is None:
        # 兜底：用 max_min_has
        print(f"[fit_universal] 未找到满足 coverage≥{target_coverage} 的 min_has, "
              f"回退到 max_min_has={max_min_has}")
        return float(max_min_has)

    mh, fb_rate, cov, rec = best
    print(f"[fit_universal] min_has={mh:g}  fallback={fb_rate:.4f}  "
          f"coverage={cov:.3f}  recall={rec:.3f}")
    return mh


def predict_universal(df: pd.DataFrame,
                      min_has: float,
                      spatial_strength: float = SPATIAL_STRENGTH,
                      upgrade_window: int = SPATIAL_UPGRADE_WINDOW) -> pd.Series:
    """统一规则推理：自适应阈值 + 邻站空间风险修正。

    三段式判断（全部用误差判断替代精确相等）：
    1. 库存 <= min_has → 直接判空
    2. 库存在 (min_has, min_has + upgrade_window] 区间 → 若邻站空站比例 >= spatial_strength 也判空
    3. 库存 > min_has + upgrade_window → 判有车

    Parameters
    ----------
    df : pd.DataFrame
        必须包含列 free_bikes_now, nbr_empty_count, nbr_total_count
    min_has : float
        由 fit_universal 训练得到的自适应阈值
    spatial_strength : float
        空间风险修正强度，默认 0.3
    upgrade_window : int
        升级预警窗口上限差，默认 3

    Returns
    -------
    pd.Series[bool]
        True = 预测空站
    """
    fb = df["free_bikes_now"].fillna(0).astype(float)
    nbr_empty = df["nbr_empty_count"].fillna(0).astype(float)
    nbr_total = df["nbr_total_count"].fillna(0).astype(float).replace(0.0, 1.0)
    risk_ratio = nbr_empty / nbr_total

    threshold = float(min_has)
    upper = threshold + float(upgrade_window)

    pred_empty = pd.Series(False, index=df.index, dtype=bool)

    # 段 1：低库存直接判空 —— fb <= threshold
    pred_empty[fb <= (threshold + EPS)] = True

    # 段 2：中库存 + 空间风险 → 也判空
    mid_mask = (fb > (threshold + EPS)) & (fb <= (upper + EPS))
    risk_mask = risk_ratio >= (spatial_strength - EPS)
    pred_empty[mid_mask & risk_mask] = True

    return pred_empty
