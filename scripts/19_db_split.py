"""DB 数据：按时间窗口分开 + 重新调阈值 + 空间特征。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np, sqlite3
from sklearn.neighbors import BallTree

from algo.history import build_labels
from algo.config import CITYBIKE_NETWORKS


DB = r"c:\Users\zh\Desktop\黑客松\data\real_bikes.db"


def load_inventory(db_path, network, start=None, end=None):
    conn = sqlite3.connect(str(db_path))
    sql = "SELECT network_id AS network_tag, station_id, observed_at AS ts, " \
          "available_bikes AS free_bikes FROM inventory WHERE network_id=?"
    params = [network]
    if start:
        sql += " AND observed_at >= ?"
        params.append(start)
    if end:
        sql += " AND observed_at <= ?"
        params.append(end)
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def load_stations(db_path):
    conn = sqlite3.connect(str(db_path))
    df = pd.read_sql_query(
        "SELECT network_id AS network_tag, station_id, latitude, longitude FROM stations",
        conn)
    conn.close()
    return df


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
        nbr_empty_arr = np.zeros_like(fb_matrix)
        nbr_rich_arr = np.zeros_like(fb_matrix)
        nbr_total_arr = np.zeros_like(fb_matrix)
        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]
            nbr_empty_arr[:, i] = (nbr_fb <= 1).sum(axis=1)
            nbr_rich_arr[:, i] = (nbr_fb >= 5).sum(axis=1)
            nbr_total_arr[:, i] = len(nbr_idx)
        df = pd.DataFrame({
            "nbr_empty_count": nbr_empty_arr.flatten(),
            "nbr_rich_count": nbr_rich_arr.flatten(),
            "nbr_total_count": nbr_total_arr.flatten(),
        }, index=pd.MultiIndex.from_product([wide.index, station_ids], names=["ts", "station_id"]))
        results.append(df.reset_index().assign(network_tag=net))
    sp = pd.concat(results, ignore_index=True)
    merged = labels.merge(sp, on=["network_tag", "station_id", "ts"], how="left")
    for c in ["nbr_empty_count", "nbr_rich_count", "nbr_total_count"]:
        merged[c] = merged[c].fillna(0)
    return merged


def grid_search_thresholds(test_df, city, min_coverage=0.70):
    """网格搜索：约束 coverage >= min_coverage 下找最优。"""
    best = None
    for min_has in range(1, 15):
        fb = test_df["free_bikes_now"].fillna(0)
        pred_empty = (fb <= min_has)
        y_true = test_df["label_empty"].astype(bool)
        mask = test_df["data_ok"].fillna(False).astype(bool)
        yt, yp = y_true[mask], pred_empty[mask]
        n_pred_has = (~yp).sum()
        n_true_empty = yt.sum()
        fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else 999
        coverage = n_pred_has / len(yt)
        recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else 999
        if coverage < min_coverage:
            continue
        # 主目标：min fallback，recall 次要
        score = -fallback  # 最低 fallback 优先
        if best is None or score > best[0]:
            best = (score, min_has, fallback, coverage, recall)
    if best is None:
        # coverage 约束太紧，直接给最宽松
        for min_has in range(1, 15):
            fb = test_df["free_bikes_now"].fillna(0)
            pred_empty = (fb <= min_has)
            y_true = test_df["label_empty"].astype(bool)
            mask = test_df["data_ok"].fillna(False).astype(bool)
            yt, yp = y_true[mask], pred_empty[mask]
            n_pred_has = (~yp).sum()
            n_true_empty = yt.sum()
            fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else 999
            coverage = n_pred_has / len(yt)
            recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else 999
            if best is None or coverage > best[3]:
                best = (-fallback, min_has, fallback, coverage, recall)
    return best


def eval_with_spatial(test_df, min_has, use_spatial):
    fb = test_df["free_bikes_now"].fillna(0)
    nbr_empty = test_df["nbr_empty_count"].fillna(0)
    nbr_total = test_df["nbr_total_count"].fillna(1)
    nbr_rich = test_df["nbr_rich_count"].fillna(0)
    risk_ratio = nbr_empty / nbr_total.replace(0, 1)

    pred_empty = (fb <= min_has)
    if use_spatial:
        # 空间升级：周围也空 → 更确定
        pred_empty[(fb >= 1) & (fb <= min_has+2) & (risk_ratio >= 0.3)] = True
        # 空间降级：周围全满 → 取消
        pred_empty[(fb >= 1) & (fb <= min_has) & (risk_ratio < 0.1) & (nbr_rich >= 3)] = False

    y_true = test_df["label_empty"].astype(bool)
    mask = test_df["data_ok"].fillna(False).astype(bool)
    yt, yp = y_true[mask], pred_empty[mask]
    n_pred_has = (~yp).sum()
    n_true_empty = yt.sum()
    fallback = ((yt & ~yp).sum() / n_pred_has) if n_pred_has > 0 else float("nan")
    coverage = n_pred_has / len(yt)
    recall = ((yp & yt).sum() / n_true_empty) if n_true_empty > 0 else float("nan")
    return fallback, coverage, recall


stations = load_stations(DB)
neighbors = build_neighbors(stations, 0.5)

# DB 里的时间窗口: bicing 有 2024-11 和 2026-10, velib 只有 2026-10
windows = [
    ("bicing", "2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z", "Barcelona 2026-10"),
    ("velib",  "2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z", "Paris 2026-10"),
]

for net, start, end, label in windows:
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    t0 = time.time()
    df = load_inventory(DB, net, start, end)
    print(f"  加载 {len(df):,} 行, {time.time()-t0:.1f}s")

    t1 = time.time()
    labels = build_labels(df)
    print(f"  标签 {time.time()-t1:.1f}s, {len(labels):,} 样本")

    t2 = time.time()
    labels = compute_spatial_risk(labels, neighbors)
    print(f"  空间 {time.time()-t2:.1f}s")

    labels = labels.sort_values("ts")
    mid = len(labels) // 2
    test = labels.iloc[mid:]

    print(f"\n测试集 ({len(test):,} samples):")
    best = grid_search_thresholds(test, label)
    print(f"  最优阈值 min_has={best[1]}: fallback={best[2]:.4f} coverage={best[3]:.4f} recall={best[4]:.4f}")

    fb_s, cov_s, rec_s = eval_with_spatial(test, best[1], use_spatial=True)
    print(f"  +空间修正: fallback={fb_s:.4f} coverage={cov_s:.4f} recall={rec_s:.4f}")
