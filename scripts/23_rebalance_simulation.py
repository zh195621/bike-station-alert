"""验证调配模块：在两城历史数据上跑反事实模拟，看能救回多少 fallback。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np

from algo.history import load_citybikes_parquet, build_labels
from algo.spatial import build_neighbors, compute_spatial_risk
from algo.models import fit_universal, predict_universal
from algo.rebalance import (
    gen_fleet, simulate_rebalance, speed_kmh_at,
    BIKE_LOAD_TIME_SEC, VEHICLE_CAPACITY, FORECAST_MINUTES,
)


DATA_PARQUET = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-2026-10-with-rental-status.parquet"
STATIONS_PARQUET = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-stations-2026-10(1).parquet"

print("==== 物理参数 ====")
print(f"VEHICLE_CAPACITY = {VEHICLE_CAPACITY} 辆")
print(f"BIKE_LOAD_TIME   = {BIKE_LOAD_TIME_SEC} s/辆")
print(f"FORECAST_WINDOW  = {FORECAST_MINUTES} min")
print("速度分档（km/h）:")
for h in range(24):
    if h in (0, 6, 8, 10, 17, 19, 22):
        print(f"  h={h:02d} → {speed_kmh_at(h):.0f}")

stations = pd.read_parquet(STATIONS_PARQUET)
print(f"\n坐标表: {len(stations)} stations, net={stations.network_tag.value_counts().to_dict()}")
neighbors = build_neighbors(stations, 0.5)

CITIES = [("bicing", "Barcelona"), ("velib", "Paris")]
df = load_citybikes_parquet(DATA_PARQUET)

print("\n" + "=" * 70)
print("  反事实调配模拟：统一规则输出 → 贪心派车 → 救回比例")
print("=" * 70)

for net, label in CITIES:
    print(f"\n{'─'*60}\n  {label} ({net})\n{'─'*60}")

    sub = df[df["network_tag"] == net].copy()
    t0 = time.time()
    labels = build_labels(sub)
    sp_df = compute_spatial_risk(labels, neighbors)
    sp_df = sp_df.sort_values("ts")
    sp_ok = sp_df[sp_df["data_ok"].fillna(False)].copy()
    mid = len(sp_ok) // 2
    train = sp_ok.iloc[:mid]
    test = sp_ok.iloc[mid:].copy()
    print(f"  {label} min_has={fit_universal(train):g}  "
          f"test n={len(test):,}  ({time.time()-t0:.1f}s)")

    min_has_val = fit_universal(train, max_min_has=20)
    pred = predict_universal(test, min_has_val)

    # --- 无车辆调配 baseline ---
    from algo.metrics import evaluate
    evaluate(y_true=test["label_empty"], y_pred_empty=pred, city=f"{label} (no rebalance)")

    # --- 调配模拟：不同车队规模 ---
    for n_vehicles in (5, 10, 20):
        fleet = gen_fleet(stations, n_per_network={net: n_vehicles})
        res = simulate_rebalance(
            sp_df=test, stations=stations, neighbors=neighbors,
            pred_empty=pred, min_has=min_has_val,
            fleet=fleet, supply_threshold=15, max_routes_per_cycle=20,
        )
        if res["n_orig_fallback"] > 0:
            print(f"  🚛 {label} 车队={n_vehicles}辆  "
                  f"原始漏报={res['n_orig_fallback']:,}  "
                  f"救回={res['n_saved']:,}  "
                  f"救回率={res['saved_ratio']*100:.1f}%")
