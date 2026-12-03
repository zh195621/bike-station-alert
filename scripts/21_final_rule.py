"""统一规则：新 Parquet（含 is_renting）+ 原坐标表。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np
from sklearn.neighbors import BallTree

from algo.history import load_citybikes_parquet, build_labels


def load_stations(parquet_path):
    return pd.read_parquet(parquet_path)


def build_neighbors(stations, radius_km=0.5):
    neighbors = {}
    for net, g in stations.groupby("network_tag"):
        coords = np.radians(g[["latitude", "longitude"]].values)
        tree = BallTree(coords, metric="haversine")
        idx, _ = tree.query_radius(coords, r=radius_km / 6371.0, return_distance=True)
        sid_list = np.array(g["station_id"].tolist())
        nb = {}
        for i, sids_arr in enumerate(idx):
            sids = np.asarray(sids_arr, dtype=int)
            nb[sid_list[i]] = [sid_list[j] for j in sids if j != i]
        neighbors[net] = nb
    return neighbors


def compute_spatial_risk(labels, neighbors):
    results = []
    for net, net_df in labels.groupby("network_tag"):
        nb = neighbors.get(net, {})
        wide = net_df.pivot(index="ts", columns="station_id", values="free_bikes_now")
        station_ids = list(wide.columns)
        fb_matrix = wide.values.astype(float)
        nbr_empty = np.zeros_like(fb_matrix)
        nbr_total = np.zeros_like(fb_matrix)
        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]
            nbr_empty[:, i] = (nbr_fb <= 1).sum(axis=1)
            nbr_total[:, i] = len(nbr_idx)
        df = pd.DataFrame({
            "nbr_empty_count": nbr_empty.flatten(),
            "nbr_total_count": nbr_total.flatten(),
        }, index=pd.MultiIndex.from_product([wide.index, station_ids], names=["ts", "station_id"]))
        results.append(df.reset_index().assign(network_tag=net))
    sp = pd.concat(results, ignore_index=True)
    merged = labels.merge(sp, on=["network_tag", "station_id", "ts"], how="left")
    for c in ["nbr_empty_count", "nbr_total_count"]:
        merged[c] = merged[c].fillna(0)
    return merged


def find_threshold(train_df, target_coverage=0.65):
    best = None
    for min_has in range(1, 20):
        fb = train_df["free_bikes_now"].fillna(0)
        pred_empty = (fb <= min_has)
        y_true = train_df["label_empty"].astype(bool)
        mask = train_df["data_ok"].fillna(False).astype(bool)
        yt, yp = y_true[mask], pred_empty[mask]
        n_pred_has = (~yp).sum()
        n_true_empty = yt.sum()
        coverage = n_pred_has / len(yt)
        if coverage < target_coverage:
            continue
        fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else 999
        recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else 999
        if best is None or fallback < best[2]:
            best = (min_has, fallback, coverage, recall)
    return best


def predict_universal(df, min_has, spatial_strength=0.3):
    fb = df["free_bikes_now"].fillna(0)
    nbr_empty = df["nbr_empty_count"].fillna(0)
    nbr_total = df["nbr_total_count"].fillna(1)
    risk_ratio = nbr_empty / nbr_total.replace(0, 1)
    pred_empty = pd.Series(False, index=df.index)
    pred_empty[fb <= min_has] = True
    pred_empty[(fb > min_has) & (fb <= min_has + 3) & (risk_ratio >= spatial_strength)] = True
    return pred_empty


def evaluate(y_true, pred_empty, data_ok):
    mask = data_ok.fillna(False).astype(bool)
    yt, yp = y_true[mask].astype(bool), pred_empty[mask].astype(bool)
    n_pred_has = (~yp).sum()
    n_true_empty = yt.sum()
    fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else float("nan")
    coverage = n_pred_has / len(yt)
    recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else float("nan")
    return fallback, coverage, recall


# ========= 主 =========
DATA_PARQUET = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-2026-10-with-rental-status.parquet"
STATIONS_PARQUET = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-stations-2026-10(1).parquet"

stations = load_stations(STATIONS_PARQUET)
print(f"坐标表: {len(stations)} stations")
neighbors = build_neighbors(stations, 0.5)

CITIES = [
    ("bicing", "Barcelona"),
    ("velib",  "Paris"),
]

print("\n" + "="*60)
print("  新 Parquet（含 is_renting 过滤）+ 统一规则")
print("="*60)

for net, label in CITIES:
    print(f"\n{'─'*50}\n  {label} ({net})\n{'─'*50}")

    t0 = time.time()
    full_df = load_citybikes_parquet(DATA_PARQUET)
    sub = full_df[full_df["network_tag"] == net].copy()
    print(f"  过滤后 {len(sub):,} 行 ({time.time()-t0:.1f}s)")

    t1 = time.time()
    labels = build_labels(sub)
    print(f"  标签 {len(labels):,} 样本, 空站率={labels.label_empty.mean():.3f} ({time.time()-t1:.1f}s)")

    labels = compute_spatial_risk(labels, neighbors)

    labels = labels.sort_values("ts")
    mid = len(labels) // 2
    train, test = labels.iloc[:mid], labels.iloc[mid:]

    result = find_threshold(train, target_coverage=0.65)
    min_has = result[0] if result else 3
    print(f"\n  自适应 min_has={min_has}")

    y_true = test["label_empty"]
    data_ok = test["data_ok"]

    pred1 = predict_universal(test, min_has, spatial_strength=10.0)
    fb1, cov1, rec1 = evaluate(y_true, pred1, data_ok)
    print(f"  baseline :  fb={fb1:.4f} cov={cov1:.3f} rec={rec1:.3f}")

    pred2 = predict_universal(test, min_has, spatial_strength=0.3)
    fb2, cov2, rec2 = evaluate(y_true, pred2, data_ok)
    print(f"  +spatial :  fb={fb2:.4f} cov={cov2:.3f} rec={rec2:.3f}")

print(f"\n总耗时 {time.time()-t0:.1f}s")
