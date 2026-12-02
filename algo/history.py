"""历史数据加载 + 10 分钟标签构造。

支持三种输入：
1. CityBikes 历史 Parquet（每月快照）
2. real_bikes.db（完整 SQLite，含 is_renting + 站点坐标）
3. 自己采集的 JSON 快照

核心逻辑：
- 按 station_id 分组
- 同一时间网格取最近已知库存
- 站点关闭（is_renting=0）时 free_bikes=0 不是真正空站，过滤掉
- label = free_bikes[t+FORECAST_MINUTES] == 0（仅在营业站点上）
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import sqlite3
import pandas as pd
import numpy as np

from .config import FORECAST_MINUTES, CITYBIKE_NETWORKS


def load_real_bikes_db(db_path: str | Path,
                       networks: list[str] | None = None,
                       require_renting: bool = True) -> pd.DataFrame:
    """从 real_bikes.db 的 inventory 表加载。

    返回列：station_id | network_tag | ts | free_bikes | is_renting
    """
    conn = sqlite3.connect(str(db_path))
    try:
        net_filter = ""
        params = []
        if networks:
            placeholders = ",".join("?" * len(networks))
            net_filter = f"WHERE network_id IN ({placeholders})"
            params.extend(networks)
        sql = f"""
            SELECT network_id AS network_tag, station_id,
                   observed_at AS ts, available_bikes AS free_bikes,
                   is_renting
            FROM inventory
            {net_filter}
        """
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()

    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["free_bikes"] = pd.to_numeric(df["free_bikes"], errors="coerce")
    df["is_renting"] = pd.to_numeric(df["is_renting"], errors="coerce").fillna(1).astype(int)
    df = df.dropna(subset=["ts", "free_bikes"])

    if require_renting:
        n_closed = (df["is_renting"] == 0).sum()
        df = df[df["is_renting"] == 1].copy()
        print(f"[load_db] 过滤关闭站点 {n_closed:,} 条, 剩余 {len(df):,}")

    print(f"[load_db] {len(df):,} 行, "
          f"network={df.network_tag.value_counts().to_dict()}, "
          f"ts=[{df.ts.min()}, {df.ts.max()}]")
    return df


def load_stations_from_db(db_path: str | Path) -> pd.DataFrame:
    """从 stations 表加载站点坐标 + 名称。"""
    conn = sqlite3.connect(str(db_path))
    try:
        df = pd.read_sql_query(
            "SELECT network_id AS network_tag, station_id, name, "
            "latitude, longitude FROM stations",
            conn,
        )
    finally:
        conn.close()
    print(f"[stations] {len(df)} stations")
    return df


def load_citybikes_parquet(path: str | Path,
                           require_renting: bool = True) -> pd.DataFrame:
    """读 CityBikes 历史 Parquet。

    列名参考 analytics repo export：
      entity_id / station_id, network_tag, timestamp, bikes, free, extra...
    返回一个整洁的 long-format DataFrame：
      station_id | network_tag | ts | free_bikes [| is_renting]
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

    # 新的 Parquet 带 is_renting
    if "is_renting" in df.columns:
        df["is_renting"] = pd.to_numeric(df["is_renting"], errors="coerce").fillna(1).astype(int)
        if require_renting:
            n_closed = (df["is_renting"] == 0).sum()
            df = df[df["is_renting"] == 1].copy()
            print(f"  过滤关闭站点 {n_closed:,} 条, 剩余 {len(df):,}")

    return df


def build_labels(
    df: pd.DataFrame,
    forecast_minutes: int = FORECAST_MINUTES,
    grid_minutes: int = 5,
    max_gap_minutes: int = 30,
) -> pd.DataFrame:
    """按 station + 时间网格构造 10min 后的标签（向量化版本）。

    返回带 label 的 df：
      station_id | network_tag | ts | free_bikes_now | free_bikes_target | label_empty | data_ok
    """
    # 1. 一次性重采样所有站点到统一网格
    df = df.sort_values(["network_tag", "station_id", "ts"])
    grid = (df.groupby(["network_tag", "station_id"], group_keys=True)
              .apply(lambda x: x.set_index("ts")["free_bikes"]
                            .resample(f"{grid_minutes}min").first()))
    grid = grid.reset_index()
    grid.columns = ["network_tag", "station_id", "ts", "free_bikes"]

    # 2. 前向填充（每个站点独立）
    grid = grid.sort_values(["network_tag", "station_id", "ts"])
    grid["free_bikes"] = grid.groupby(["network_tag", "station_id"])["free_bikes"].ffill()

    # 3. shift 取 forecast_minutes 后的目标值
    shift_n = forecast_minutes // grid_minutes
    grid["free_bikes_target"] = grid.groupby(["network_tag", "station_id"])["free_bikes"].shift(-shift_n)

    # 4. 只保留有当前值和目标值的行
    out = grid.dropna(subset=["free_bikes", "free_bikes_target"]).copy()
    out["free_bikes_now"] = out["free_bikes"].astype(int)
    out["free_bikes_target"] = out["free_bikes_target"].astype(int)
    out["label_empty"] = (out["free_bikes_target"] == 0).astype(int)
    out["data_ok"] = True

    # 调整列顺序
    out = out[["station_id", "network_tag", "ts",
               "free_bikes_now", "free_bikes_target",
               "label_empty", "data_ok"]].reset_index(drop=True)

    print(f"[build_labels] {len(out):,} 条样本, "
          f"空站率={out.label_empty.mean():.3f}")
    return out
