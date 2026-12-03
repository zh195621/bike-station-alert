"""调配模块快速验证 —— 简化版"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np

from algo.history import load_citybikes_parquet, build_labels
from algo.spatial import build_neighbors, compute_spatial_risk
from algo.models import fit_universal, predict_universal
from algo.rebalance import gen_fleet, simulate_rebalance

print("Loading data...")
df = load_citybikes_parquet(r"data\bicing-velib-2026-10-with-rental-status.parquet")
stations = pd.read_parquet(r"data\bicing-velib-stations-2026-10(1).parquet")
neighbors = build_neighbors(stations, 0.5)

for net, label in [("bicing", "Barcelona"), ("velib", "Paris")]:
    print(f"\n{'='*55}\n  {label}\n{'='*55}")
    sub = df[df.network_tag == net].copy()
    labels = build_labels(sub)
    sp_df = compute_spatial_risk(labels, neighbors)
    sp_df = sp_df.sort_values("ts")
    sp_ok = sp_df[sp_df.data_ok.fillna(False)].copy()
    mid = len(sp_ok) // 2
    train = sp_ok.iloc[:mid]
    test = sp_ok.iloc[mid:].copy()
    min_has_val = fit_universal(train)
    pred = predict_universal(test, min_has_val)

    # 原始 fallback 数
    ok = test.data_ok.fillna(False).astype(bool)
    orig_pred_has = (~pred.reindex(test.index)).astype(bool)
    orig_is_empty = test.label_empty.astype(bool)
    n_orig_fallback = int((ok & orig_pred_has & orig_is_empty).sum())
    n_orig_empty = int((ok & orig_is_empty).sum())
    print(f"  test={len(test):,}  min_has={min_has_val:g}")
    print(f"  原始实际空站={n_orig_empty:,}  原始漏报={n_orig_fallback:,}")

    if n_orig_fallback == 0:
        print("  无漏报，跳过调配模拟")
        continue

    for n in (5, 10, 20):
        t0 = time.time()
        fleet = gen_fleet(stations, n_per_network={net: n})
        res = simulate_rebalance(test, stations, pred, fleet=fleet,
                                 time_subsample_hours=6, max_routes_per_cycle=20)
        elapsed = time.time() - t0
        saved_pct = res["saved_ratio"] * 100
        print(f"  🚛 fleet={n:2d}  saved={res['n_saved']:>5,}/{n_orig_fallback:,} "
              f"({saved_pct:5.1f}%)  sampled_h={res['sampled_hours']}  ({elapsed:.1f}s)")
