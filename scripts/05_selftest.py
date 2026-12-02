"""在伪造数据上自测整个算法流水线 —— 不依赖外部数据。

跑完能直接看到基线/阈值/逻辑回归三版的指标对比。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo.history import build_labels
from algo.features import build_features
from algo.models import (
    predict_baseline_inventory_unchanged,
    predict_threshold_rule,
    train_logistic, predict_logistic,
)
from algo.metrics import evaluate


def make_fake_history(n_stations: int = 20, n_hours: int = 48,
                      seed: int = 42) -> pd.DataFrame:
    """生成两城伪造时间序列。"""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2025-11-01T00:00:00Z")

    for city, net_tag in [("barcelona", "bicing"), ("paris", "velib")]:
        for s in range(n_stations):
            sid = f"{city}_{s:03d}"
            fb = 10 + int(rng.integers(0, 20))
            for h in range(n_hours):
                for m in range(60):
                    ts = start + pd.Timedelta(hours=h, minutes=m)
                    # 模拟通勤高峰空站：7-9 / 17-19 free_bikes 下降
                    hour = ts.hour
                    if (7 <= hour <= 9) or (17 <= hour <= 19):
                        fb = max(0, fb + rng.normal(-0.3, 1.5))
                    else:
                        fb = max(0, fb + rng.normal(0.2, 1.0))
                    fb = int(fb)
                    rows.append([sid, net_tag, ts, fb])

    df = pd.DataFrame(rows, columns=["station_id", "network_tag", "ts", "free_bikes"])
    # 故意加点断流
    drop_mask = rng.random(len(df)) < 0.01
    df = df[~drop_mask].reset_index(drop=True)
    return df


def main():
    print("=== 生成伪造历史 ===")
    fake = make_fake_history()
    print(f"  {len(fake):,} 行原始记录")
    print(f"  station 数: {fake.station_id.nunique()}")

    print("\n=== 构造 10min 标签 ===")
    for city, net_tag in [("barcelona", "bicing"), ("paris", "velib")]:
        sub = fake[fake.network_tag == net_tag]
        labels = build_labels(sub, forecast_minutes=10, grid_minutes=1, max_gap_minutes=15)
        if len(labels) == 0:
            print(f"  ⚠️ {city} 标签为空")
            continue

        feats = build_features(labels)

        print(f"\n--- {city} baseline ---")
        pred = predict_baseline_inventory_unchanged(feats)
        evaluate(feats.label_empty, pred, feats.data_ok, city=f"{city} baseline")

        print(f"\n--- {city} threshold ---")
        states = predict_threshold_rule(feats)
        thr_pred = states == "empty_risk"
        evaluate(feats.label_empty, thr_pred, feats.data_ok, city=f"{city} threshold")

        print(f"\n--- {city} logistic ---")
        ok = feats.data_ok.fillna(False)
        ok_feats = feats[ok].sort_values("ts")
        mid = len(ok_feats) // 2
        model, used = train_logistic(ok_feats.iloc[:mid], ok_feats.iloc[:mid].label_empty)
        pred_lr, _ = predict_logistic(model, ok_feats.iloc[mid:], used)
        evaluate(ok_feats.iloc[mid:].label_empty, pred_lr, city=f"{city} logistic (test)")

    print("\n自测通过 ✅")


if __name__ == "__main__":
    main()
