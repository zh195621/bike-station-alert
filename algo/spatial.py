"""空间特征 —— 基于站点坐标计算邻站风险特征。

依赖：scikit-learn BallTree（haversine 距离）、pivot 实现向量化计算。
所有数值比较使用误差判断（+EPS）替代精确相等。
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree

EPS = 1e-9


def build_neighbors(stations: pd.DataFrame,
                    radius_km: float = 0.5) -> dict[str, dict[object, list[object]]]:
    """按 network_tag 分组，为每个站点构建 radius_km 范围内的邻居列表。

    station_id 保持原始类型（可能是 int 也可能是 str —— 巴黎用 md5 字符串作 station_id）。

    Parameters
    ----------
    stations : pd.DataFrame
        必须包含列 station_id, network_tag, latitude, longitude
    radius_km : float
        邻接半径，单位公里。默认 0.5km

    Returns
    -------
    dict[network_tag, dict[station_id, list[neighbor_station_id]]]
    """
    neighbors: dict[str, dict[object, list[object]]] = {}
    earth_radius_km = 6371.0
    radius_rad = radius_km / earth_radius_km

    for net, g in stations.groupby("network_tag"):
        if len(g) < 2:
            neighbors[net] = {}
            continue
        coords = np.radians(g[["latitude", "longitude"]].values)
        tree = BallTree(coords, metric="haversine")
        idx_arr, _ = tree.query_radius(coords, r=radius_rad, return_distance=True)
        sid_list = list(g["station_id"].tolist())   # 保留原始类型 (int 或 str)
        nb: dict[object, list[object]] = {}
        for i, sids_arr in enumerate(idx_arr):
            own_sid = sid_list[i]
            neighbors_idx = [j for j in sids_arr if j != i]
            nb[own_sid] = [sid_list[j] for j in neighbors_idx]
        neighbors[net] = nb
    return neighbors


def compute_spatial_risk(labels: pd.DataFrame,
                         neighbors: dict[str, dict[object, list[object]]]) -> pd.DataFrame:
    """在标签表上追加邻站风险特征：nbr_empty_count / nbr_total_count。

    向量化实现 —— 按 network_tag pivot 成 (ts × station_id) 宽矩阵后一次性计算。

    邻站库存 <= 1 视为空站风险（使用 fb <= 1 + EPS）。
    station_id 全部转 str 统一匹配，避免 int/str/np.str_ 类型不一致。
    """
    results: list[pd.DataFrame] = []

    for net, net_df in labels.groupby("network_tag"):
        nb_raw = neighbors.get(net, {})
        # 统一把 neighbors key/value 都转成 str 做匹配
        nb: dict[str, list[str]] = {
            str(k): [str(v) for v in val] for k, val in nb_raw.items()
        }

        wide = net_df.pivot(index="ts", columns="station_id", values="free_bikes_now")
        station_ids_raw = list(wide.columns)
        station_ids = [str(s) for s in station_ids_raw]   # 统一成 str
        fb_matrix = wide.values.astype(float)
        n_stations, n_ts = len(station_ids), len(wide.index)

        nbr_empty = np.zeros((n_ts, n_stations), dtype=np.float64)
        nbr_total = np.zeros((n_ts, n_stations), dtype=np.float64)

        for i, sid in enumerate(station_ids):
            nbrs = nb.get(sid, [])
            nbr_idx = [station_ids.index(n) for n in nbrs if n in station_ids]
            if not nbr_idx:
                continue
            nbr_fb = fb_matrix[:, nbr_idx]
            # 误差判断：fb <= 1 视为空
            nbr_empty[:, i] = (nbr_fb <= 1.0 + EPS).sum(axis=1)
            nbr_total[:, i] = float(len(nbr_idx))

        sp = pd.DataFrame({
            "nbr_empty_count": nbr_empty.flatten(),
            "nbr_total_count": nbr_total.flatten(),
        }, index=pd.MultiIndex.from_product(
            [wide.index, station_ids_raw], names=["ts", "station_id"]
        ))
        results.append(sp.reset_index().assign(network_tag=net))

    sp_all = pd.concat(results, ignore_index=True)
    merged = labels.merge(
        sp_all, on=["network_tag", "station_id", "ts"], how="left"
    )
    for c in ("nbr_empty_count", "nbr_total_count"):
        merged[c] = merged[c].fillna(0).astype(float)
    return merged
