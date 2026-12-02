"""分析逻辑回归为什么比基线差。"""
import pandas as pd, numpy as np
from algo.history import load_citybikes_parquet, build_labels
from algo.features import build_features
from algo.models import train_logistic, predict_logistic

df = load_citybikes_parquet("data/bicing-velib-2024-11(1).parquet")

for city, net in [("barcelona","bicing"), ("paris","velib")]:
    print(f"\n{'='*60}")
    print(f"  {city} ({net})")
    print(f"{'='*60}")
    sub = df[df["network_tag"]==net].copy()
    labels = build_labels(sub)
    feats = build_features(labels)

    ok = feats["data_ok"].fillna(False)
    feats_ok = feats[ok].copy().sort_values("ts")
    mid = len(feats_ok) // 2
    train_idx = feats_ok.index[:mid]
    test_idx  = feats_ok.index[mid:]

    model, feats_used = train_logistic(feats_ok.loc[train_idx],
                                       feats_ok.loc[train_idx, "label_empty"])

    # 特征系数
    coef = model.named_steps["logisticregression"].coef_[0]
    print(f"\n特征系数（按绝对值排序）:")
    for f, c in sorted(zip(feats_used, coef), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {f:20s}: {c:+.4f}")

    # 训练集 vs 测试集空站率
    tr_rate = feats_ok.loc[train_idx, "label_empty"].mean()
    te_rate = feats_ok.loc[test_idx, "label_empty"].mean()
    print(f"\n训练集空站率: {tr_rate:.4f}  测试集空站率: {te_rate:.4f}")

    # 概率分布
    _, proba = predict_logistic(model, feats_ok.loc[test_idx], feats_used)
    y_true = feats_ok.loc[test_idx, "label_empty"].values
    print(f"\n预测概率分布:")
    print(f"  mean={proba.mean():.4f}, std={proba.std():.4f}")
    print(f"  P>0.5: {(proba > 0.5).mean():.4f}")
    print(f"  P>0.3: {(proba > 0.3).mean():.4f}")
    print(f"  P>0.1: {(proba > 0.1).mean():.4f}")
    print(f"  P>0.05: {(proba > 0.05).mean():.4f}")

    # 找最优阈值
    print(f"\n阈值扫描:")
    best_f1 = 0
    best_t = 0.5
    for t in [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]:
        pred = (proba >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        fallback = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1 = 2*recall*(1-fallback)/(recall + (1-fallback)) if (recall + (1-fallback)) > 0 else float("nan")
        coverage = (pred == 0).mean()  # 预测有车的比例
        print(f"  t={t:.2f}: fallback={fallback:.4f}, recall={recall:.4f}, coverage={coverage:.4f}")
        if not np.isnan(f1) and f1 > best_f1:
            best_f1 = f1
            best_t = t
    print(f"  最佳阈值: {best_t}, F1={best_f1:.4f}")
