"""直接用后端交付的 parquet 跑完整流水线（巴塞罗那 + 巴黎）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
from algo.history import build_labels
from algo.features import build_features
from algo.models import (
    predict_baseline_inventory_unchanged,
    predict_threshold_rule,
    train_logistic, predict_logistic,
)
from algo.metrics import evaluate

parquet = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-2024-11(1).parquet"
print(f"加载 {parquet} ...")
df = pd.read_parquet(parquet)
print(f"总行数: {len(df):,}")
print(f"network_tag 分布:\n{df.network_tag.value_counts()}")

for city, net_tag in [("barcelona", "bicing"), ("paris", "velib")]:
    print(f"\n{'='*60}\n  {city} (network_tag={net_tag})\n{'='*60}")
    sub = df[df.network_tag == net_tag].copy()
    sub = sub.sort_values(["station_id", "ts"]).reset_index(drop=True)
    print(f"  快照行数: {len(sub):,}")
    print(f"  唯一站点: {sub.station_id.nunique()}")
    print(f"  时间范围: {sub.ts.min()} ~ {sub.ts.max()}")

    labels = build_labels(sub, forecast_minutes=10, grid_minutes=1, max_gap_minutes=20)
    print(f"  标签样本数: {len(labels):,}")
    if len(labels) == 0:
        print("  ⚠️ 无标签样本，跳过")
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
