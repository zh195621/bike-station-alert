"""用 GBFS 快照拼 DataFrame，直接跑 baseline + threshold + logistic 两城指标对比。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
from scripts._gbfs_helper import load_gbfs_snapshots
from algo.history import build_labels
from algo.features import build_features
from algo.models import (
    predict_baseline_inventory_unchanged,
    predict_threshold_rule,
    train_logistic, predict_logistic,
)
from algo.metrics import evaluate

df = load_gbfs_snapshots()
if len(df) == 0:
    exit("没有快照，先跑 08_gbfs_collect.py")

for city, net_tag in [("barcelona", "bicing"), ("paris", "velib")]:
    print(f"\n{'='*60}\n  {city}\n{'='*60}")
    sub = df[df.network_tag == net_tag].copy()
    labels = build_labels(sub, forecast_minutes=10, grid_minutes=1, max_gap_minutes=20)
    if len(labels) == 0:
        print("  ⚠️ 无标签样本")
        continue
    feats = build_features(labels)

    # baseline
    pred_base = predict_baseline_inventory_unchanged(feats)
    evaluate(feats.label_empty, pred_base, feats.data_ok, city=f"{city} baseline")

    # threshold
    states = predict_threshold_rule(feats)
    pred_thr = states == "empty_risk"
    evaluate(feats.label_empty, pred_thr, feats.data_ok, city=f"{city} threshold")

    # logistic
    ok = feats.data_ok.fillna(False)
    ok_feats = feats[ok].sort_values("ts")
    if len(ok_feats) > 20:
        mid = len(ok_feats) // 2
        try:
            model, used = train_logistic(ok_feats.iloc[:mid], ok_feats.iloc[:mid].label_empty)
            pred, _ = predict_logistic(model, ok_feats.iloc[mid:], used)
            evaluate(ok_feats.iloc[mid:].label_empty, pred, city=f"{city} logistic")
        except Exception as e:
            print(f"  logistic 失败: {e}")

print("\n完成 ✅")
