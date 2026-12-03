"""调配模块全时段验证 —— 24h 全量跑"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd

from algo.history import load_citybikes_parquet, build_labels
from algo.spatial import build_neighbors, compute_spatial_risk
from algo.models import fit_universal, predict_universal
from algo.rebalance import gen_fleet, simulate_rebalance

print("Loading data...")
df = load_citybikes_parquet(r"data\bicing-velib-2026-10-with-rental-status.parquet")
stations = pd.read_parquet(r"data\bicing-velib-stations-2026-10(1).parquet")
neighbors = build_neighbors(stations, 0.5)

print("\n" + "=" * 70)
print("  调配规划反事实模拟（24h 全时段）")
print("=" * 70)

for net, label in [("bicing", "Barcelona"), ("velib", "Paris")]:
    print(f"\n{'─'*60}\n  {label}\n{'─'*60}")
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

    ok = test.data_ok.fillna(False).astype(bool)
    orig_pred_has = (~pred.reindex(test.index)).astype(bool)
    orig_is_empty = test.label_empty.astype(bool)
    n_orig_fallback = int((ok & orig_pred_has & orig_is_empty).sum())
    n_orig_empty = int((ok & orig_is_empty).sum())

    fb_now_avg = int(test.free_bikes_now.mean())
    print(f"  test={len(test):,}  min_has={min_has_val:g}  平均库存={fb_now_avg}")
    print(f"  原始实际空站={n_orig_empty:,}  原始漏报={n_orig_fallback:,}")

    if n_orig_fallback == 0:
        print("  无漏报，跳过调配模拟")
        continue

    fleet_sizes = {"bicing": (5, 10, 20), "velib": (10, 25, 40)}
    for n in fleet_sizes.get(net, (5, 10, 20)):
        t0 = time.time()
        fleet = gen_fleet(stations, n_per_network={net: n})
        res = simulate_rebalance(test, stations, pred, fleet=fleet,
                                 time_subsample_hours=24, max_routes_per_cycle=30)
        saved_n = res["n_saved"]
        saved_pct = saved_n / n_orig_fallback * 100
        fb_after = (n_orig_fallback - saved_n) / n_orig_fallback * 100 if n_orig_fallback > 0 else 0
        elapsed = time.time() - t0
        print(f"  🚛 {n:3d}辆: 救回 {saved_n:>5,}/{n_orig_fallback:,} ({saved_pct:5.1f}%)  "
              f"漏报降至 {fb_after:5.1f}%  ({elapsed:.0f}s)")

print("\n完成。")
