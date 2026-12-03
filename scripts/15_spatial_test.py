"""快速验证：加邻站空间特征 + 重新评估。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np
from sklearn.neighbors import BallTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from algo.history import load_citybikes_parquet, build_labels
from algo.features import add_time_features, add_trend_features
from algo.config import FORECAST_MINUTES, CITYBIKE_NETWORKS


def load_stations(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def build_neighbors(stations: pd.DataFrame, radius_km: float = 0.5) -> dict:
    """返回 {network: {station_id: [neighbor_ids...]}}。"""
    neighbors = {}
    for net, g in stations.groupby("network_tag"):
        coords = np.radians(g[["latitude", "longitude"]].values)
        tree = BallTree(coords, metric="haversine")
        # 找 radius 内的邻居 — BallTree 返回 (indices, distances)
        idx, dists = tree.query_radius(coords, r=radius_km / 6371.0, return_distance=True)
        sid_list = np.array(g["station_id"].tolist())  # 转普通 numpy array
        nb = {}
        for i, sids_arr in enumerate(idx):
            sids = np.asarray(sids_arr, dtype=int)
            nb[sid_list[i]] = [sid_list[j] for j in sids if j != i]
        neighbors[net] = nb
        print(f"  {net}: {len(g)} stations, "
              f"avg neighbors={np.mean([len(v) for v in nb.values()]):.1f}")
    return neighbors


def add_spatial_features(labels: pd.DataFrame, neighbors: dict,
                          radius_desc: str = "500m") -> pd.DataFrame:
    """给每个 (network, ts) 计算邻站统计量。"""
    t0 = time.time()
    results = []

    # 按 network + ts 分组，每次处理一个时间片
    # 先 pivot 成 wide: station_id × free_bikes_now
    for net, net_df in labels.groupby("network_tag"):
        nb = neighbors.get(net, {})
        # pivot: index=ts, columns=station_id, values=free_bikes_now
        wide = net_df.pivot(index="ts", columns="station_id", values="free_bikes_now")

        # 对每个 station 计算邻站统计
        station_ids = list(wide.columns)
        fb_matrix = wide.values.astype(float)  # (n_timestamps, n_stations)

        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            if not nbrs:
                continue
            # 邻居在 wide 中的列索引
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]  # (n_ts, n_nbrs)
            results.append(pd.DataFrame({
                "network_tag": net,
                "station_id": sid,
                "ts": wide.index,
                f"nbr_fb_mean_{radius_desc}": nbr_fb.mean(axis=1),
                f"nbr_fb_min_{radius_desc}": nbr_fb.min(axis=1),
                f"nbr_fb_max_{radius_desc}": nbr_fb.max(axis=1),
                f"nbr_rich_count_{radius_desc}": (nbr_fb >= 5).sum(axis=1),  # 富余站数量
                f"nbr_empty_count_{radius_desc}": (nbr_fb <= 1).sum(axis=1),  # 临近空站数量
                f"nbr_total_count_{radius_desc}": len(nbr_idx),
            }))

    if not results:
        return labels

    sp = pd.concat(results, ignore_index=True)
    # merge 回 labels
    merged = labels.merge(sp, on=["network_tag", "station_id", "ts"], how="left")
    print(f"[spatial] 计算耗时 {time.time()-t0:.1f}s, 新增空间列: "
          f"{[c for c in sp.columns if c not in ['network_tag','station_id','ts']]}")
    # 填充缺失（无邻居的站）
    for c in sp.columns:
        if c not in ["network_tag", "station_id", "ts"]:
            merged[c] = merged[c].fillna(0)
    return merged


def run_lr(feats, label_col="label_empty", city=""):
    """训练 + 评估逻辑回归。"""
    feats_ok = feats[feats["data_ok"].fillna(False)].copy().sort_values("ts")
    mid = len(feats_ok) // 2
    train_idx = feats_ok.index[:mid]
    test_idx = feats_ok.index[mid:]

    # 选特征
    non_feat = {"station_id", "network_tag", "ts", "free_bikes_target",
                "label_empty", "data_ok"}
    feat_cols = [c for c in feats_ok.columns if c not in non_feat]
    print(f"  特征数: {len(feat_cols)} -> {feat_cols}")

    X_tr = feats_ok.loc[train_idx, feat_cols].fillna(0)
    y_tr = feats_ok.loc[train_idx, label_col].astype(int)
    X_te = feats_ok.loc[test_idx, feat_cols].fillna(0)
    y_te = feats_ok.loc[test_idx, label_col].astype(int)

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(bool)

    y_true = y_te.astype(bool)
    mask_pred_has = ~pred
    fallback = ((y_true & mask_pred_has).sum() / mask_pred_has.sum()) if mask_pred_has.sum() > 0 else float("nan")
    coverage = mask_pred_has.mean()
    recall = ((pred & y_true).sum() / y_true.sum()) if y_true.sum() > 0 else float("nan")

    coef = pipe.named_steps["logisticregression"].coef_[0]
    top = sorted(zip(feat_cols, coef), key=lambda x: abs(x[1]), reverse=True)[:5]

    print(f"\n  === {city} LR (test) ===")
    print(f"  fallback={fallback:.4f}, coverage={coverage:.4f}, recall={recall:.4f}")
    print(f"  Top 5 特征: {[(f'{f}', f'{c:+.3f}') for f, c in top]}")
    return fallback, coverage, recall


# ========= 主流程 =========
print("加载数据...")
df = load_citybikes_parquet("data/bicing-velib-2024-11(1).parquet")
stations = load_stations("data/bicing-velib-stations-2024-11.parquet")

print("\n构建邻站关系（500m 半径）...")
neighbors = build_neighbors(stations, radius_km=0.5)

for city, net in CITYBIKE_NETWORKS.items():
    print(f"\n{'='*60}")
    print(f"  {city} ({net})")
    print(f"{'='*60}")
    sub = df[df["network_tag"]==net].copy()
    labels = build_labels(sub)

    # 基础特征
    feats = add_time_features(labels)
    feats = add_trend_features(feats)
    feats["free_bikes_now"] = feats["free_bikes_now"].clip(lower=0)

    # 空间特征
    feats = add_spatial_features(feats, neighbors, radius_desc="500m")

    # 跑 LR
    run_lr(feats, city=city)
