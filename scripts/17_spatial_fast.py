"""空间修正阈值规则（零训练，极轻量）。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np
from sklearn.neighbors import BallTree

from algo.history import load_citybikes_parquet, build_labels, load_real_bikes_db, load_stations_from_db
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


def compute_spatial_risk(labels, neighbors, rich_thresh=5, empty_thresh=1):
    """返回 DataFrame: network_tag, station_id, ts, nbr_fb_now, nbr_empty_now, nbr_rich_now。"""
    results = []
    for net, net_df in labels.groupby("network_tag"):
        nb = neighbors.get(net, {})
        wide = net_df.pivot(index="ts", columns="station_id", values="free_bikes_now")
        station_ids = list(wide.columns)
        fb_matrix = wide.values.astype(float)

        nbr_fb_arr = np.full_like(fb_matrix, np.nan)
        nbr_empty_arr = np.zeros_like(fb_matrix)
        nbr_rich_arr = np.zeros_like(fb_matrix)
        nbr_total_arr = np.zeros_like(fb_matrix)

        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]
            nbr_fb_arr[:, i] = nbr_fb.mean(axis=1)
            nbr_empty_arr[:, i] = (nbr_fb <= empty_thresh).sum(axis=1)
            nbr_rich_arr[:, i] = (nbr_fb >= rich_thresh).sum(axis=1)
            nbr_total_arr[:, i] = len(nbr_idx)

        df = pd.DataFrame({
            "nbr_fb_mean": nbr_fb_arr.flatten(),
            "nbr_empty_count": nbr_empty_arr.flatten(),
            "nbr_rich_count": nbr_rich_arr.flatten(),
            "nbr_total_count": nbr_total_arr.flatten(),
        }, index=pd.MultiIndex.from_product([wide.index, station_ids], names=["ts", "station_id"]))
        df = df.reset_index()
        df["network_tag"] = net
        results.append(df)

    sp = pd.concat(results, ignore_index=True)
    merged = labels.merge(sp, on=["network_tag", "station_id", "ts"], how="left")
    for c in ["nbr_fb_mean", "nbr_empty_count", "nbr_rich_count", "nbr_total_count"]:
        merged[c] = merged[c].fillna(0)
    return merged


def eval_threshold(df, city, min_has, trend_thresh, use_spatial=False):
    """基础阈值 + 可选空间修正。"""
    fb = df["free_bikes_now"].fillna(0)
    nbr_empty = df["nbr_empty_count"].fillna(0)
    nbr_rich = df["nbr_rich_count"].fillna(0)
    nbr_total = df["nbr_total_count"].fillna(1)

    # 基础规则
    pred_empty = pd.Series(False, index=df.index)
    pred_empty[fb <= 0] = True
    pred_empty[(fb >= 1) & (fb <= min_has)] = True  # 边缘区默认预警

    if use_spatial:
        # 空间修正：
        # 1) fb 在边缘 + 片区也空 → 更确定（本来就预警，不变）
        # 2) fb 在边缘 + 周围有富余站 → 降级（用户会分流，取消预警）
        risk_ratio = nbr_empty / nbr_total.replace(0, 1)
        # 降级：边缘区 + 周围空站比例低 + 至少2个富余邻居
        downgrade_mask = (fb >= 1) & (fb <= min_has) & (risk_ratio < 0.2) & (nbr_rich >= 2)
        pred_empty[downgrade_mask] = False

    y_true = df["label_empty"].astype(bool)
    mask = df["data_ok"].fillna(False).astype(bool)
    yt = y_true[mask]
    yp = pred_empty[mask]

    n_pred_has = (~yp).sum()
    n_true_empty = yt.sum()
    fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else float("nan")
    coverage = n_pred_has / len(yt)
    recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else float("nan")

    tag = " +spatial" if use_spatial else " baseline"
    print(f"  {city}{tag} (min_has={min_has}): "
          f"fallback={fallback:.4f}  coverage={coverage:.4f}  recall={recall:.4f}")
    return fallback, coverage, recall


# ========= 主 =========
DB = r"c:\Users\zh\Desktop\黑客松\data\real_bikes.db"
print("加载 DB 数据...")
t0 = time.time()
df = load_real_bikes_db(DB, networks=["bicing", "velib"])
stations = load_stations_from_db(DB)
print(f"  加载 {time.time()-t0:.1f}s")

print("构建邻站...")
neighbors = build_neighbors(stations, 0.5)

for city, net in CITYBIKE_NETWORKS.items():
    print(f"\n{'='*60}\n  {city} ({net})\n{'='*60}")
    sub = df[df["network_tag"]==net].copy()

    t1 = time.time()
    labels = build_labels(sub)
    print(f"  标签构造 {time.time()-t1:.1f}s, {len(labels):,} 样本")

    t2 = time.time()
    labels = compute_spatial_risk(labels, neighbors)
    print(f"  空间特征 {time.time()-t2:.1f}s")

    # 时间切分后只跑后半段（测试集）
    labels = labels.sort_values("ts")
    mid = len(labels) // 2
    test = labels.iloc[mid:]

    print(f"\n测试集 ({len(test):,} samples):")
    eval_threshold(test, city, min_has=6, trend_thresh=0, use_spatial=False)
    eval_threshold(test, city, min_has=6, trend_thresh=0, use_spatial=True)

print(f"\n总耗时 {time.time()-t0:.1f}s")
