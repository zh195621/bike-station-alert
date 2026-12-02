"""一键跑：读 Parquet → 构造标签 → 基线 + 阈值 + 逻辑回归 → 评估两城。

用法：
    python -m algo.run --parquet data/202511-bicing-velib.parquet
    python -m algo.run --parquet data/202511-bicing-velib.parquet --city barcelona
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from .config import CITYBIKE_NETWORKS, FORECAST_MINUTES, DATA_DIR
from .history import load_citybikes_parquet, build_labels
from .features import build_features
from .models import (
    predict_baseline_inventory_unchanged,
    predict_threshold_rule,
    train_logistic, predict_logistic,
)
from .metrics import evaluate


def run_one_city(labels_df: pd.DataFrame, city: str, forecast_minutes: int) -> None:
    print(f"\n{'='*60}\n  处理城市: {city}\n{'='*60}")

    # 构造特征
    feats = build_features(labels_df)

    # 基线
    print("\n--- 库存不变基线 ---")
    base_pred = predict_baseline_inventory_unchanged(feats)
    evaluate(y_true=feats["label_empty"],
             y_pred_empty=base_pred,
             y_data_ok=feats["data_ok"],
             city=f"{city} baseline")

    # 阈值规则
    print("\n--- 阈值规则 ---")
    thr_states = predict_threshold_rule(feats, city=city)
    thr_pred_empty = thr_states == "empty_risk"
    evaluate(y_true=feats["label_empty"],
             y_pred_empty=thr_pred_empty,
             y_data_ok=feats["data_ok"],
             city=f"{city} threshold")

    # 逻辑回归（时间切片：前半 train，后半 test）
    print("\n--- 逻辑回归 ---")
    ok = feats["data_ok"].fillna(False)
    feats_ok = feats[ok].copy()
    feats_ok = feats_ok.sort_values("ts")
    mid = len(feats_ok) // 2
    train_idx = feats_ok.index[:mid]
    test_idx  = feats_ok.index[mid:]

    try:
        model, feats_used = train_logistic(feats_ok.loc[train_idx],
                                           feats_ok.loc[train_idx, "label_empty"])
        pred, _ = predict_logistic(model, feats_ok.loc[test_idx], feats_used)
        evaluate(y_true=feats_ok.loc[test_idx, "label_empty"],
                 y_pred_empty=pred,
                 city=f"{city} logistic (test)")
    except Exception as e:
        print(f"  逻辑回归训练失败: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True, help="CityBikes 历史 Parquet 路径")
    p.add_argument("--city", default=None, help="只跑某城 (barcelona/paris)")
    p.add_argument("--forecast", type=int, default=FORECAST_MINUTES)
    args = p.parse_args()

    path = Path(args.parquet)
    if not path.exists():
        sys.exit(f"Parquet 不存在: {path}")

    print(f"读取: {path}")
    df = load_citybikes_parquet(path)
    print(f"总行数: {len(df):,}")
    print(f"network_tag 分布:\n{df['network_tag'].value_counts()}")

    # 按城市分开跑
    for city, net_tag in CITYBIKE_NETWORKS.items():
        if args.city and args.city != city:
            continue
        sub = df[df["network_tag"] == net_tag].copy()
        if len(sub) == 0:
            print(f"\n⚠️ {city} ({net_tag}) 无数据，跳过")
            continue

        print(f"\n构造标签: {city} ({net_tag}), {len(sub):,} 行原始记录")
        labels = build_labels(sub, forecast_minutes=args.forecast)
        if len(labels) == 0:
            print(f"  ⚠️ 标签表为空")
            continue

        run_one_city(labels, city, args.forecast)

    print("\n完成。")


if __name__ == "__main__":
    main()
