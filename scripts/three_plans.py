"""三方案封存评估（mh 运行时自适应，config 只写框架参数）。

用法：python scripts/three_plans.py
输出：三城 × 三方案 × 七指标的完整对比表。
"""
import sys
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")
import pandas as pd
from algo.config import FROZEN_BASELINES
from algo.history import build_labels
from algo.spatial import build_neighbors, compute_spatial_risk
from algo.models import (
    predict_baseline_inventory_unchanged,
    predict_universal,
    fit_universal,
    fit_universal_with_rebalance,
)
from algo.rebalance import simulate_rebalance, gen_fleet, compute_depots

# ── 加载所有数据 ──
df1 = pd.read_parquet(r"data\bicing-velib-2026-10-with-rental-status.parquet")
st1 = pd.read_parquet(r"data\bicing-velib-stations-2026-10.parquet")

df2 = pd.read_parquet(r"data\bicikelj-valenbisi-2026-10-with-rental-status.parquet")
st2 = pd.read_parquet(r"data\bicikelj-valenbisi-stations-2026-10.parquet")

df = pd.concat([df1, df2], ignore_index=True)
stations = pd.concat([st1, st2], ignore_index=True)

neighbors = build_neighbors(stations, 0.5)
depots = compute_depots(stations)

# 要跑的城市（排除 bicikelj）
CITIES = [
    ("bicing",   "巴塞",     df1, st1),
    ("velib",    "巴黎",     df1, st1),
    ("valenbisi", "瓦伦西亚", df2, st2),
]

METRIC_NAMES = [
    ("库存阈值", "mh"),
    ("到站扑空率", "fb"),
    ("有车建议覆盖率", "cov"),
    ("空站检出率", "rec"),
    ("漏报空站数", "fn"),
    ("正确预警数", "tp"),
    ("正确判有数", "tn"),
]

def calc_metrics(pred_empty, label_empty, data_ok, mh_val=None):
    ok = data_ok.fillna(False).astype(bool).reset_index(drop=True)
    yt = label_empty.astype(bool).reset_index(drop=True)
    pe = pred_empty.astype(bool).reset_index(drop=True)
    n_total = int(ok.sum())
    tp = int(((pe) & yt & ok).sum())
    fn = int(((~pe) & yt & ok).sum())
    tn = int(((~pe) & (~yt) & ok).sum())
    n_pred_has = tn + fn
    fb = fn / n_pred_has if n_pred_has > 0 else float("nan")
    cov = n_pred_has / n_total if n_total > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return {"mh": mh_val, "fb": fb, "cov": cov, "rec": rec, "fn": fn, "tp": tp, "tn": tn}

# ── 每个城市：预处理 + 训练/测试切分 ──
city_cache = {}
for net, name, df_part, st_part in CITIES:
    sub = df_part[df_part.network_tag == net].copy()
    st_sub = st_part[st_part.network_tag == net].copy()
    labels = build_labels(sub, forecast_minutes=10)
    sp = compute_spatial_risk(labels, neighbors).sort_values("ts").reset_index(drop=True)
    sp_ok = sp[sp.data_ok.fillna(False)].copy()
    mid = len(sp_ok) // 2
    train = sp_ok.iloc[:mid].reset_index(drop=True)
    test = sp_ok.iloc[mid:].reset_index(drop=True)
    city_cache[net] = {"name": name, "train": train, "test": test, "stations": st_sub}

# ── 按城市 × 方案跑 ──
all_out = {}
for net, name, _, _ in CITIES:
    cache = city_cache[net]
    train = cache["train"]
    test = cache["test"]
    st_sub = cache["stations"]
    all_out[net] = {"name": name, "plans": {}}

    for plan_name, cfg in FROZEN_BASELINES.items():
        mode = cfg["mode"]
        ss = cfg["spatial_strength"]
        uw = cfg["upgrade_window"]
        fsz = cfg["fleet_size"]
        drop = cfg["drop_per_stop"]

        if mode == "baseline":
            mh = 0
            pred = predict_baseline_inventory_unchanged(test).reset_index(drop=True)
            m = calc_metrics(pred, test["label_empty"], test["data_ok"], mh_val=mh)

        elif mode == "planA_adaptive_mh":
            mh = fit_universal(train)
            pred = predict_universal(test, float(mh), spatial_strength=ss, upgrade_window=uw).reset_index(drop=True)
            m = calc_metrics(pred, test["label_empty"], test["data_ok"], mh_val=mh)

        elif mode == "planB_adaptive_mh":
            mh = fit_universal_with_rebalance(
                train, stations=st_sub, fleet_size=fsz, drop_per_stop=drop,
            )
            # fleet_size=None 时 fit_universal_with_rebalance 内部二分搜索了最小车队
            # 存到 _last_fleet_size，这里取出来用于测试集调配
            actual_fsz = fsz
            if actual_fsz is None:
                actual_fsz = getattr(fit_universal_with_rebalance, "_last_fleet_size", 30)
            pred = predict_universal(test, float(mh), spatial_strength=ss, upgrade_window=uw).reset_index(drop=True)
            m = calc_metrics(pred, test["label_empty"], test["data_ok"], mh_val=mh)
            if actual_fsz > 0:
                fleet = gen_fleet(stations, n_per_network={net: actual_fsz}, seed=42)
                city_depots = compute_depots(st_sub)
                res = simulate_rebalance(
                    sp_df=test, stations=st_sub, pred_empty=pred, min_has=mh,
                    fleet=fleet, depots=city_depots, forecast_minutes=10,
                    sample_hours=24, seed=42, drop_per_stop=drop,
                )
                n_saved = res["n_saved"]
                n_fn_before = m["fn"]
                n_pred_has = m["tn"] + n_fn_before
                m["fn"] = max(0, n_fn_before - n_saved)
                m["fb"] = m["fn"] / max(1, n_pred_has)
                m["rec"] = m["tp"] / max(1, m["tp"] + m["fn"])

        all_out[net]["plans"][plan_name] = m

# ── 打印对比表 ──
print(f"\n{'='*80}")
print(f"  共享单车空站预警 — 三方案封存对比（mh 运行时自适应）")
print(f"  数据：bicing/velib/valenbisi 2026-10，后半段测试集，邻站半径 0.5km")
print(f"{'='*80}")

for net, name, _, _ in CITIES:
    info = all_out[net]
    plans = info["plans"]

    print(f"\n{'─'*80}")
    print(f"  {info['name']}")
    print(f"{'─'*80}")

    cols = list(FROZEN_BASELINES.keys())
    col_w = 24
    header = f"{'指标':<14}" + "".join(f"{c:<{col_w}}" for c in cols)
    print(header)
    print("-" * (14 + col_w * len(cols)))

    for zh, key in METRIC_NAMES:
        row = f"{zh:<14}"
        for c in cols:
            v = plans[c][key]
            if key in ("mh", "fn", "tp", "tn"):
                s = f"{int(v):,}"
            else:
                s = f"{v:.4f}" if not pd.isna(v) else "-"
            row += f"{s:<{col_w}}"
        print(row)

print("\n✅ 三方案封存评估完成。")
