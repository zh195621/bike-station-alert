"""一键跑：读 Parquet → 构造标签 → 基线 + 统一规则 → 评估两城。

用法：
    python -m algo.run --parquet data/2026-10-with-rental-status.parquet \\
                      --stations-parquet data/stations.parquet
    python -m algo.run --parquet data/xxx.parquet --city barcelona
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from .config import CITYBIKE_NETWORKS, FORECAST_MINUTES, DATA_DIR, SPATIAL_RADIUS_KM
from .history import load_citybikes_parquet, build_labels
from .spatial import build_neighbors, compute_spatial_risk
from .models import (
    predict_baseline_inventory_unchanged,
    fit_universal, predict_universal,
)
from .metrics import evaluate


def run_one_city(labels_df: pd.DataFrame,
                 city: str,
                 neighbors: dict | None = None) -> None:
    """跑单城市：基线 → 统一规则（需 neighbors）。"""
    print(f"\n{'='*60}\n  处理城市: {city}\n{'='*60}")

    # --- 基线：库存不变，仅需 free_bikes_now ---
    print("\n--- 库存不变基线 ---")
    base_pred = predict_baseline_inventory_unchanged(labels_df)
    evaluate(y_true=labels_df["label_empty"],
             y_pred_empty=base_pred,
             y_data_ok=labels_df["data_ok"],
             city=f"{city} baseline")

    # --- 统一规则（自适应阈值 + 空间修正）---
    if neighbors is not None:
        print("\n--- 统一规则（自适应阈值 + 空间修正） ---")
        sp_df = compute_spatial_risk(labels_df, neighbors)
        sp_df = sp_df.sort_values("ts")
        ok = sp_df["data_ok"].fillna(False)
        sp_ok = sp_df[ok].copy()
        mid = len(sp_ok) // 2
        train = sp_ok.iloc[:mid]
        test  = sp_ok.iloc[mid:]

        min_has = fit_universal(train)
        # 纯阈值（关闭空间修正，单独看阈值效果）
        pred_base = predict_universal(test, min_has, spatial_strength=10.0)
        evaluate(y_true=test["label_empty"],
                 y_pred_empty=pred_base,
                 city=f"{city} 纯阈值(min_has={min_has})")
        # 完整统一规则：阈值 + 空间修正
        pred_full = predict_universal(test, min_has)
        evaluate(y_true=test["label_empty"],
                 y_pred_empty=pred_full,
                 city=f"{city} +spatial(30%)")
    else:
        print("\n--- 统一规则（跳过，需 --stations-parquet 提供坐标） ---")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True, help="CityBikes 历史 Parquet 路径")
    p.add_argument("--stations-parquet", default=None,
                   help="站点坐标 Parquet（含 station_id, network_tag, lat, lon），提供则启用统一规则")
    p.add_argument("--city", default=None, help="只跑某城 (barcelona/paris)")
    args = p.parse_args()

    path = Path(args.parquet)
    if not path.exists():
        sys.exit(f"Parquet 不存在: {path}")

    print(f"读取快照: {path}")
    df = load_citybikes_parquet(path)
    print(f"总行数: {len(df):,}")
    print(f"network_tag 分布:\n{df['network_tag'].value_counts()}")

    # 站点坐标 + 邻站
    neighbors = None
    if args.stations_parquet:
        spath = Path(args.stations_parquet)
        if not spath.exists():
            sys.exit(f"站点 Parquet 不存在: {spath}")
        print(f"\n读取站点坐标: {spath}")
        stations = pd.read_parquet(spath)
        print(f"  {len(stations)} stations, networks={stations['network_tag'].value_counts().to_dict()}")
        neighbors = build_neighbors(stations, radius_km=SPATIAL_RADIUS_KM)
        total_nb = sum(len(v) for d in neighbors.values() for v in d.values())
        print(f"  邻站对总数: {total_nb:,}")

    # 按城市分开跑
    for city, net_tag in CITYBIKE_NETWORKS.items():
        if args.city and args.city != city:
            continue
        sub = df[df["network_tag"] == net_tag].copy()
        if len(sub) == 0:
            print(f"\n⚠️ {city} ({net_tag}) 无数据，跳过")
            continue

        print(f"\n构造标签: {city} ({net_tag}), {len(sub):,} 行原始记录")
        labels = build_labels(sub, forecast_minutes=FORECAST_MINUTES)
        if len(labels) == 0:
            print(f"  ⚠️ 标签表为空")
            continue

        run_one_city(labels, city, neighbors=neighbors)

    print("\n完成。")


if __name__ == "__main__":
    main()
