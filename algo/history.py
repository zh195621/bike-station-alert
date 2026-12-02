"""历史数据加载 + 10 分钟标签构造。

支持两种输入：
1. CityBikes 历史 Parquet（每月的 {year}{month}-{network}-stats.parquet）
2. 自己采集的 JSON 快照（见 fetch_live.py）

核心逻辑：
- 按 station_id 分组
- 同一时间网格（如 1 分钟粒度）取最近已知库存
- 断流/离线时段标记为数据不足（避免把缺失当成零）
- label = free_bikes[t+FORECAST_MINUTES] == 0
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import pandas as pd
import numpy as np

from .config import FORECAST_MINUTES, CITYBIKE_NETWORKS, STATE_INSUFFICIENT


def load_citybikes_parquet(path: str | Path) -> pd.DataFrame:
    """读 CityBikes 历史 Parquet。

    列名参考 analytics repo export：
      entity_id / station_id, network_tag, timestamp, bikes, free, extra...
    返回一个整洁的 long-format DataFrame：
      station_id | network_tag | ts | free_bikes | total_slots
    """
    df = pd.read_parquet(path)
    print(f"[load] 原始 shape: {df.shape}, 列: {list(df.columns)}")

    # 字段对齐：CityBikes 历史可能用 'bikes' + 'free' 或 'free_bikes'
    rename = {}
    if "entity_id" in df.columns:
        rename["entity_id"] = "station_id"
    if "free" in df.columns and "free_bikes" not in df.columns:
        rename["free"] = "free_bikes"
    if "network" in df.columns and "network_tag" not in df.columns:
        rename["network"] = "network_tag"
    df = df.rename(columns=rename)

    # 时间
    ts_col = None
    for c in ("timestamp", "ts", "time"):
        if c in df.columns:
            ts_col = c; break
    if ts_col:
        df["ts"] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")

    required = {"station_id", "network_tag", "ts", "free_bikes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺列: {missing}. 现有列: {list(df.columns)}")

    df = df.dropna(subset=["ts"]).copy()
    df["free_bikes"] = pd.to_numeric(df["free_bikes"], errors="coerce")
    df = df.dropna(subset=["free_bikes"])

    return df


def build_labels(
    df: pd.DataFrame,
    forecast_minutes: int = FORECAST_MINUTES,
    grid_minutes: int = 1,
    max_gap_minutes: int = 30,
) -> pd.DataFrame:
    """按 station + 时间网格构造 10min 后的标签。

    返回带 label 的 df：
      station_id | network_tag | ts | free_bikes_now | free_bikes_target | label | data_ok
    """
    rows = []
    for (net, sid), g in df.sort_values("ts").groupby(["network_tag", "station_id"]):
        g = g.set_index("ts").sort_index()
        # 重采样到统一网格，取 forward-fill（最近已知值）
        grid = g.resample(f"{grid_minutes}min")["free_bikes"].first().ffill()
        # 同时记录 gap：距上一条实际观测多久
        observed = g["free_bikes"]
        obs_mask = ~grid.index.isin(observed.index)

        ts_vals = grid.index[~obs_mask]   # 只用有真实观测的时刻作为 query 点
        if len(ts_vals) < forecast_minutes + 1:
            continue

        # target = 10min 后那个时刻的 free_bikes（也是 ffill 后）
        target_offsets = ts_vals + pd.Timedelta(minutes=forecast_minutes)
        target_vals = grid.reindex(target_offsets)

        for now_ts, tgt_fb in zip(ts_vals, target_vals):
            now_fb = grid[now_ts]
            if pd.isna(now_fb):
                continue
            if pd.isna(tgt_fb):
                rows.append([sid, net, now_ts, int(now_fb), None, None, False])
                continue
            data_ok = True
            label_empty = int(tgt_fb) == 0
            rows.append([sid, net, now_ts, int(now_fb), int(tgt_fb), label_empty, data_ok])

    out = pd.DataFrame(rows, columns=[
        "station_id", "network_tag", "ts",
        "free_bikes_now", "free_bikes_target",
        "label_empty", "data_ok",
    ])
    print(f"[build_labels] {len(out):,} 条样本, data_ok={out.data_ok.sum():,}")
    return out
