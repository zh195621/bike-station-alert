"""对比：LR vs GBDT（有/无空间特征）。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np
from sklearn.neighbors import BallTree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from algo.history import load_citybikes_parquet, build_labels
from algo.features import add_time_features, add_trend_features
from algo.config import CITYBIKE_NETWORKS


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


def add_spatial_features(labels, neighbors):
    results = []
    for net, net_df in labels.groupby("network_tag"):
        nb = neighbors.get(net, {})
        wide = net_df.pivot(index="ts", columns="station_id", values="free_bikes_now")
        station_ids = list(wide.columns)
        fb_matrix = wide.values.astype(float)

        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]
            results.append(pd.DataFrame({
                "network_tag": net, "station_id": sid, "ts": wide.index,
                "nbr_fb_mean": nbr_fb.mean(axis=1),
                "nbr_fb_min": nbr_fb.min(axis=1),
                "nbr_fb_max": nbr_fb.max(axis=1),
                "nbr_rich_count": (nbr_fb >= 5).sum(axis=1),
                "nbr_empty_count": (nbr_fb <= 1).sum(axis=1),
                "nbr_total_count": len(nbr_idx),
            }))
    if not results:
        return labels
    sp = pd.concat(results, ignore_index=True)
    merged = labels.merge(sp, on=["network_tag", "station_id", "ts"], how="left")
    for c in sp.columns:
        if c not in ["network_tag", "station_id", "ts"]:
            merged[c] = merged[c].fillna(0)
    return merged


def eval_model(feats, feat_cols, city, model_name, model):
    feats_ok = feats[feats["data_ok"].fillna(False)].copy().sort_values("ts")
    mid = len(feats_ok) // 2
    train_idx = feats_ok.index[:mid]
    test_idx = feats_ok.index[mid:]

    X_tr = feats_ok.loc[train_idx, feat_cols].fillna(0)
    y_tr = feats_ok.loc[train_idx, "label_empty"].astype(int)
    X_te = feats_ok.loc[test_idx, feat_cols].fillna(0)
    y_te = feats_ok.loc[test_idx, "label_empty"].astype(int)

    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_t = time.time() - t0

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_te)[:, 1]
    else:
        proba = model.decision_function(X_te)

    pred = (proba >= 0.5).astype(bool)
    y_true = y_te.astype(bool)

    mask_pred_has = ~pred
    fallback = ((y_true & mask_pred_has).sum() / mask_pred_has.sum()) if mask_pred_has.sum() > 0 else float("nan")
    coverage = mask_pred_has.mean()
    recall = ((pred & y_true).sum() / y_true.sum()) if y_true.sum() > 0 else float("nan")

    print(f"  {model_name}: fallback={fallback:.4f}  coverage={coverage:.4f}  "
          f"recall={recall:.4f}  (train {train_t:.1f}s)")

    # GBDT feature importance
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        top = sorted(zip(feat_cols, imp), key=lambda x: x[1], reverse=True)[:5]
        print(f"    Top 5 重要性: {[(f'{f}', f'{v:.3f}') for f, v in top]}")

    return fallback, coverage, recall


# ========= 主 =========
df = load_citybikes_parquet(r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-2026-10(1).parquet")
stations = pd.read_parquet(r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-stations-2026-10(1).parquet")
print("构建邻站...")
neighbors = build_neighbors(stations, 0.5)

for city, net in CITYBIKE_NETWORKS.items():
    print(f"\n{'='*60}\n  {city} ({net})\n{'='*60}")
    sub = df[df["network_tag"]==net].copy()
    labels = build_labels(sub)

    # 基础特征
    feats = add_time_features(labels)
    feats = add_trend_features(feats)
    feats["free_bikes_now"] = feats["free_bikes_now"].clip(lower=0)

    # 空间特征
    feats_sp = add_spatial_features(feats.copy(), neighbors)

    base_feats = ["free_bikes_now","hour","dayofweek","is_weekend","is_peak",
                  "delta_5min","fb_mean_5min","delta_15min","fb_mean_15min","trend_sign"]
    spatial_feats = base_feats + ["nbr_fb_mean","nbr_fb_min","nbr_fb_max",
                                  "nbr_rich_count","nbr_empty_count","nbr_total_count"]

    print(f"\n--- 无空间特征 ({len(base_feats)} feats) ---")
    eval_model(feats, base_feats, city, "LR",
               make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
    eval_model(feats, base_feats, city, "GBDT-fast",
               GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           subsample=0.8, random_state=42))

    print(f"\n--- +空间特征 ({len(spatial_feats)} feats) ---")
    eval_model(feats_sp, spatial_feats, city, "LR",
               make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
    eval_model(feats_sp, spatial_feats, city, "GBDT-fast",
               GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           subsample=0.8, random_state=42))
