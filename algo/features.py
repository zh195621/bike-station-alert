"""特征工程 —— 从时间序列构造机器学习特征。

输入：带 station + ts + free_bikes 的历史表
输出：特征表（可喂给 baseline / 逻辑回归 / 树模型）
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """从 ts 加 hour / weekday / is_weekend 等。"""
    ts = df["ts"].dt
    df = df.assign(
        hour      = ts.hour,
        dayofweek = ts.dayofweek,       # 0=Mon, 6=Sun
        is_weekend = (ts.dayofweek >= 5).astype(int),
        # 通勤高峰：7-9 / 17-19
        is_peak  = ((ts.hour.isin(range(7, 10))) | (ts.hour.isin(range(17, 20)))).astype(int),
    )
    return df


def add_trend_features(df: pd.DataFrame, windows: Iterable[int] = (5, 15),
                       grid_minutes: int = 5) -> pd.DataFrame:
    """同一站点，过去 N 分钟的变化趋势。

    按 (network_tag, station_id) 分组计算，避免跨站点污染。
    windows: 窗口分钟数
    grid_minutes: 时间网格粒度（build_labels 产出的 grid）
    """
    df = df.sort_values(["network_tag", "station_id", "ts"]).copy()
    g = df.groupby(["network_tag", "station_id"])["free_bikes_now"]

    for w in windows:
        shift_by = max(1, round(w / grid_minutes))
        df[f"delta_{w}min"] = df["free_bikes_now"] - g.shift(shift_by)
        df[f"fb_mean_{w}min"] = g.transform(
            lambda s: s.rolling(shift_by + 1, min_periods=1).mean()
        )

    # 趋势强度（0 稳定，>0 回升，<0 流失）
    if "delta_5min" in df.columns and "delta_15min" in df.columns:
        df["trend_sign"] = np.sign(df["delta_5min"].fillna(0) + 0.5 * df["delta_15min"].fillna(0))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """一键特征流水线。"""
    feats = add_time_features(df)
    feats = add_trend_features(feats)

    # 基础 safety
    feats["free_bikes_now"] = feats["free_bikes_now"].clip(lower=0)

    return feats
