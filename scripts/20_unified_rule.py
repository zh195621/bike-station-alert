"""统一规则验证：两个城市同一套参数，自适应阈值。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")

import pandas as pd, numpy as np, sqlite3
from sklearn.neighbors import BallTree

from algo.history import build_labels

DB = r"c:\Users\zh\Desktop\黑客松\data\real_bikes.db"


def load_inventory(db_path, network, start, end):
    conn = sqlite3.connect(str(db_path))
    sql = "SELECT network_id AS network_tag, station_id, observed_at AS ts, " \
          "available_bikes AS free_bikes FROM inventory " \
          "WHERE network_id=? AND observed_at >= ? AND observed_at <= ?"
    df = pd.read_sql_query(sql, conn, params=[network, start, end])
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


def find_threshold(train_df, target_coverage=0.75):
    """自适应阈值：给定训练集 + 目标覆盖率，自动选 min_has。"""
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
    return best  # (min_has, fallback, coverage, recall)


def predict_universal(df, min_has, spatial_strength=0.3):
    """统一预测函数。

    规则：
    1. fb <= min_has → 预测空站
    2. fb > min_has + 2 → 预测有车
    3. 中间带：看空间 —— 周围空站比例 >= spatial_strength → 升级预警
    """
    fb = df["free_bikes_now"].fillna(0)
    nbr_empty = df["nbr_empty_count"].fillna(0)
    nbr_total = df["nbr_total_count"].fillna(1)
    risk_ratio = nbr_empty / nbr_total.replace(0, 1)

    pred_empty = pd.Series(False, index=df.index)
    pred_empty[fb <= min_has] = True
    # 升级：中间带 + 片区风险高 → 更保守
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


# ========= 统一流程 =========
stations = load_stations(DB)
neighbors = build_neighbors(stations, 0.5)

CITIES = [
    ("bicing", "2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z", "Barcelona 2026-10"),
    ("velib",  "2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z", "Paris 2026-10"),
]

print("\n" + "="*60)
print("  统一规则验证：两个城市同一套参数")
print("  训练集前半段自适应找阈值 + 测试集后半段评估")
print("="*60)

for net, start, end, label in CITIES:
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")

    t0 = time.time()
    df = load_inventory(DB, net, start, end)
    print(f"  加载 {len(df):,} 行 ({time.time()-t0:.1f}s)")

    t1 = time.time()
    labels = build_labels(df)
    print(f"  标签 {len(labels):,} 样本, 空站率={labels.label_empty.mean():.3f} ({time.time()-t1:.1f}s)")

    labels = compute_spatial_risk(labels, neighbors)

    # 时间切分：前半训练阈值，后半测试
    labels = labels.sort_values("ts")
    mid = len(labels) // 2
    train = labels.iloc[:mid]
    test = labels.iloc[mid:]

    # 自适应找阈值（训练集上）
    min_has, fb_tr, cov_tr, rec_tr = find_threshold(train, target_coverage=0.65)
    if min_has is None:
        min_has = 3  # fallback
    print(f"\n  训练集自适应 min_has={min_has} (fallback={fb_tr:.4f} cov={cov_tr:.3f} rec={rec_tr:.3f})")

    # 统一参数：min_has 自适应 + spatial_strength=0.3 固定
    y_true = test["label_empty"]
    data_ok = test["data_ok"]

    # Baseline（不看空间）
    pred1 = predict_universal(test, min_has, spatial_strength=10.0)  # strength=10 → 永不升级
    fb1, cov1, rec1 = evaluate(y_true, pred1, data_ok)
    print(f"  测试 baseline:  fb={fb1:.4f} cov={cov1:.3f} rec={rec1:.3f}")

    # + 空间（统一 strength=0.3）
    pred2 = predict_universal(test, min_has, spatial_strength=0.3)
    fb2, cov2, rec2 = evaluate(y_true, pred2, data_ok)
    print(f"  测试 +spatial :  fb={fb2:.4f} cov={cov2:.3f} rec={rec2:.3f}")

print(f"\n{'='*60}")
print("  统一规则总结")
print("  - 阈值：训练集自适应（coverage≥75% 下最低 fallback）")
print("  - 空间修正：spatial_strength=0.3 固定")
print("  - 规则：fb<=min_has → 预警, 中间带+片区空站≥30% → 升级")
print("="*60)
