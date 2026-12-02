"""阈值规则网格搜索 —— 找最优 MIN_BIKES_HAS / 趋势阈值组合。"""
import pandas as pd, numpy as np
from itertools import product
from algo.history import load_citybikes_parquet, build_labels
from algo.features import build_features
from algo.models import predict_threshold_rule
from algo.config import STATE_EMPTY_RISK, STATE_HAS_BIKES, STATE_INSUFFICIENT


def eval_threshold(feats, min_empty_risk, min_has, trend_thresh):
    """自定义阈值评估。"""
    fb = feats["free_bikes_now"].fillna(0)
    delta5 = feats.get("delta_5min", pd.Series(0, index=feats.index)).fillna(0)
    delta15 = feats.get("delta_15min", pd.Series(0, index=feats.index)).fillna(0)
    trend = delta5 + 0.5 * delta15

    # 规则
    pred = pd.Series(False, index=feats.index)  # True = 预测空站
    pred[fb <= min_empty_risk] = True
    pred[(fb <= min_has) & (trend < trend_thresh)] = True

    y_true = feats["label_empty"].astype(bool)
    mask = feats["data_ok"].fillna(False).astype(bool)
    yt = y_true[mask]
    yp = pred[mask]

    n_true_empty = yt.sum()
    n_true_has = (~yt).sum()
    n_pred_empty = yp.sum()
    n_pred_has = (~yp).sum()

    fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else float("nan")
    coverage = n_pred_has / len(yt)
    recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else float("nan")

    return fallback, coverage, recall


df = load_citybikes_parquet("data/bicing-velib-2024-11(1).parquet")

for city, net in [("barcelona","bicing"), ("paris","velib")]:
    print(f"\n{'='*60}")
    print(f"  {city} ({net}) —— 阈值网格搜索")
    print(f"{'='*60}")
    sub = df[df["network_tag"]==net].copy()
    labels = build_labels(sub)
    feats = build_features(labels)

    # 时间切分：前半训练阈值，后半测试
    feats_sorted = feats.sort_values("ts")
    mid = len(feats_sorted) // 2
    train = feats_sorted.iloc[:mid]
    test  = feats_sorted.iloc[mid:]

    # 网格
    min_has_range = [2, 3, 4, 5, 6, 8, 10]
    trend_range   = [-3, -2, -1.5, -1, -0.5, 0]
    min_empty_range = [0]  # 这个基本确定是 0

    results = []
    for min_empty, min_has, trend_t in product(min_empty_range, min_has_range, trend_range):
        fb, cov, rec = eval_threshold(train, min_empty, min_has, trend_t)
        # 综合打分：扑空率低 + 召回高
        # 比赛可能更看重扑空率？或者加权
        score = (1 - fb) * rec  # F-beta-like
        results.append((score, min_empty, min_has, trend_t, fb, cov, rec))

    results.sort(key=lambda x: x[0], reverse=True)
    print("\nTop 10 (按 score=(1-fallback)*recall):")
    print(f"{'score':>7s} {'min_empty':>9s} {'min_has':>8s} {'trend':>7s} {'fallback':>9s} {'coverage':>9s} {'recall':>7s}")
    for r in results[:10]:
        print(f"{r[0]:7.4f} {r[1]:9d} {r[2]:8d} {r[3]:7.1f} {r[4]:9.4f} {r[5]:9.4f} {r[6]:7.4f}")

    # 验证最优组合在测试集上
    best = results[0]
    print(f"\n最优: min_empty={best[1]}, min_has={best[2]}, trend={best[3]}")
    fb_t, cov_t, rec_t = eval_threshold(test, best[1], best[2], best[3])
    print(f"  测试集: fallback={fb_t:.4f}, coverage={cov_t:.4f}, recall={rec_t:.4f}")

    # 当前 config 里的阈值
    fb0, cov0, rec0 = eval_threshold(test, 0, 3, -1)
    print(f"  当前阈值(0,3,-1): fallback={fb0:.4f}, coverage={cov0:.4f}, recall={rec0:.4f}")
