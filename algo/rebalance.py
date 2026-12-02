"""调配规划 —— 虚拟车队反事实模拟，评估"如果派调度车"能救回多少空站。

没有真实车辆/路网数据，全部工程估计：
- haversine 直线距离（BallTree 已在 spatial 模块实现）
- 时段平均速度（按小时分档：早高峰/平峰/晚高峰/夜间）
- 装车/卸车时间（每辆平均 30s，固定容量 20 辆）
- 车队规模（按站点数估，巴塞罗那 8 辆 / 巴黎 15 辆）

统一规则输出的 pred_empty=True 作为"调配目标"，找最近的富余点取车 → 送到空点。
"""
from __future__ import annotations

import dataclasses
import random

import pandas as pd
import numpy as np

from .config import FORECAST_MINUTES

EPS = 1e-9


# ============================================================
# 物理模型：速度 / 距离 / 服务时间
# ============================================================

# 时段速度（km/h）—— 无真实路网数据，工程估计
_HOUR_SPEED_KMH = {
    0: 30, 1: 30, 2: 30, 3: 30, 4: 30, 5: 28,
    6: 22, 7: 18,
    8: 15, 9: 15,
    10: 25, 11: 25, 12: 22, 13: 25, 14: 25, 15: 25, 16: 22,
    17: 18, 18: 18,
    19: 22, 20: 22, 21: 22,
    22: 28, 23: 30,
}

# 服务参数（装车/卸车）
BIKE_LOAD_TIME_SEC = 30.0
VEHICLE_CAPACITY = 20
VEHICLE_MIN_LOAD = 15


def speed_kmh_at(hour: int) -> float:
    h = max(0, min(23, int(hour)))
    return float(_HOUR_SPEED_KMH[h])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """两点 haversine 距离（km）。"""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(r * c)


def haversine_vec_km(lat1: np.ndarray, lon1: np.ndarray,
                     lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """向量化 haversine，支持广播。"""
    lat1, lon1, lat2, lon2 = (np.asarray(a, dtype=float) for a in (lat1, lon1, lat2, lon2))
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return r * c


def travel_minutes(dist_km: float, hour: int, rng: random.Random) -> float:
    v = speed_kmh_at(hour)
    jitter = 1.0 + rng.uniform(-0.1, 0.1)
    return dist_km / v * 60.0 * jitter


def service_minutes(n_bikes: int) -> float:
    return max(0.0, n_bikes) * BIKE_LOAD_TIME_SEC / 60.0


# ============================================================
# 车辆 dataclass
# ============================================================

@dataclasses.dataclass
class Vehicle:
    vid: int
    network_tag: str
    lat: float
    lon: float
    load: int = 0
    capacity: int = VEHICLE_CAPACITY
    busy_until_min: float = 0.0
    last_station: object | None = None


def gen_fleet(stations: pd.DataFrame, n_per_network: dict[str, int] | None = None,
              seed: int = 42) -> list[Vehicle]:
    rng = random.Random(seed)
    fleet: list[Vehicle] = []
    if n_per_network is None:
        n_per_network = {
            net: (8 if len(g) < 600 else 15 if len(g) < 1500 else 25)
            for net, g in stations.groupby("network_tag")
        }
    vid = 0
    for net, g in stations.groupby("network_tag"):
        net_stations = g[["latitude", "longitude"]].values
        sid_list = list(g["station_id"].tolist())
        n = n_per_network.get(net, 10)
        for _ in range(n):
            idx = rng.randrange(len(g))
            base_lat, base_lon = net_stations[idx]
            lat = base_lat + rng.uniform(-0.0015, 0.0015)
            lon = base_lon + rng.uniform(-0.0015, 0.0015)
            load = rng.randrange(VEHICLE_MIN_LOAD, VEHICLE_CAPACITY + 1)
            fleet.append(Vehicle(
                vid=vid, network_tag=net, lat=lat, lon=lon, load=load,
                last_station=sid_list[idx],
            ))
            vid += 1
    return fleet


# ============================================================
# 贪心调度（完全向量化，避免 iterrows）
# ============================================================

def _greedy_assign(demand_pts: pd.DataFrame, supply_pts: pd.DataFrame,
                   fleet: list[Vehicle], hour: int,
                   supply_threshold: int, forecast_minutes: int,
                   max_routes: int, rng: random.Random) -> tuple[list[int], list[int]]:
    """向量化贪心：每辆车最多派一个任务，返回 (已救回的 demand 点 index 列表, 已完成派车列表)。

    demand_pts : 漏报点 DataFrame（含 lat, lon, network_tag, demand_idx）
    supply_pts : 富余点 DataFrame（含 lat, lon, network_tag, station_id, free_bikes_now）
    """
    saved_indices: list[int] = []
    dispatched_count = 0

    if len(demand_pts) == 0 or len(supply_pts) == 0:
        return saved_indices, [dispatched_count]

    for v in fleet:
        if dispatched_count >= max_routes:
            break
        # 同网络且当前空载够（有车可派）
        v_candidates = demand_pts[demand_pts["network_tag"] == v.network_tag].copy()
        if len(v_candidates) == 0:
            continue

        # 1. 车 → 每个需求点的直线距离
        d_to_demand = haversine_vec_km(
            np.full(len(v_candidates), v.lat), np.full(len(v_candidates), v.lon),
            v_candidates["latitude"].values, v_candidates["longitude"].values,
        )

        # 2. 对每个需求点，找最近的富余点（同网络）
        supply_net = supply_pts[supply_pts["network_tag"] == v.network_tag]
        if len(supply_net) == 0:
            continue

        saved_this_vehicle = False
        # 按距离升序试前几个（避免全部派最远的）
        order = np.argsort(d_to_demand)
        for idx_pos in order[:10]:  # 每辆车最多试前 10 个需求点
            if dispatched_count >= max_routes or saved_this_vehicle:
                break
            i = v_candidates.index[idx_pos] if hasattr(idx_pos, '__array__') else idx_pos
            row = v_candidates.iloc[idx_pos]
            d1 = d_to_demand[idx_pos]

            # 车先到一个富余点取车，再到需求点
            d_to_supply = haversine_vec_km(
                np.full(len(supply_net), v.lat), np.full(len(supply_net), v.lon),
                supply_net["latitude"].values, supply_net["longitude"].values,
            )
            min_supply_idx = int(np.argmin(d_to_supply))
            d_to_supply_best = d_to_supply[min_supply_idx]
            supply_row = supply_net.iloc[min_supply_idx]
            d_supply_to_demand = haversine_km(
                supply_row["latitude"], supply_row["longitude"],
                row["latitude"], row["longitude"],
            )

            load = min(v.capacity, int(supply_row["free_bikes_now"] - supply_threshold) + 1)
            load = max(5, load)
            total_t = (travel_minutes(d_to_supply_best, hour, rng)
                      + service_minutes(load)
                      + travel_minutes(d_supply_to_demand, hour, rng)
                      + service_minutes(load))

            if total_t <= forecast_minutes + EPS:
                saved_indices.append(int(row["demand_idx"]))
                v.busy_until_min = total_t
                v.lat = row["latitude"]
                v.lon = row["longitude"]
                v.load -= load
                dispatched_count += 1
                saved_this_vehicle = True

    return saved_indices, [dispatched_count]


# ============================================================
# 反事实模拟主循环（向量化版本）
# ============================================================

def simulate_rebalance(sp_df: pd.DataFrame, stations: pd.DataFrame,
                       pred_empty: pd.Series,
                       min_has: float | None = None,
                       fleet: list[Vehicle] | None = None,
                       supply_threshold: int = 15,
                       max_routes_per_cycle: int = 20,
                       forecast_minutes: int = FORECAST_MINUTES,
                       seed: int = 42,
                       time_subsample_hours: int = 24) -> dict:
    """反事实模拟：如果派车，能救回多少本来会 fallback 的样本。

    Parameters
    ----------
    sp_df : 带 label + 坐标的 DataFrame
        列: ts, station_id, network_tag, free_bikes_now, label_empty, data_ok, latitude, longitude
    stations : 站点坐标表
    pred_empty : predict_universal 输出
    fleet : 车队（None 则自动生成）
    supply_threshold : 富余点 free_bikes_now 最低阈值
    max_routes_per_cycle : 每个时间片最多派路线
    time_subsample_hours : 抽多少小时来模拟（默认 24 = 全跑）
    """
    rng = random.Random(seed)
    stations_min = stations[["network_tag", "station_id", "latitude", "longitude"]].copy()
    sp_with_coord = sp_df.merge(
        stations_min, on=["network_tag", "station_id"], how="left", suffixes=("", "_s")
    )
    # merge 后可能出现重复纬度列，清理
    for col in ("latitude_s", "longitude_s"):
        if col in sp_with_coord.columns:
            sp_with_coord = sp_with_coord.drop(columns=[col])

    if "latitude" not in sp_with_coord.columns:
        print("⚠️ sp_with_coord 缺 latitude，检查 stations 表")
        return {"n_orig_fallback": 0, "n_saved": 0, "n_orig_empty": 0,
                "saved_ratio": float("nan")}

    if fleet is None:
        fleet = gen_fleet(stations, seed=seed)

    ok = sp_with_coord["data_ok"].fillna(False).astype(bool)
    pred_has = ~pred_empty.reindex(sp_with_coord.index).fillna(False).astype(bool)
    is_empty = sp_with_coord["label_empty"].astype(bool)
    orig_fallback_mask = ok & pred_has & is_empty

    n_orig_fallback = int(orig_fallback_mask.sum())
    n_orig_empty = int(is_empty[ok].sum())
    if n_orig_fallback == 0:
        return {"n_orig_fallback": 0, "n_saved": 0, "n_orig_empty": n_orig_empty,
                "saved_ratio": float("nan"), "n_fleet": len(fleet)}

    # 时间下采样：均匀抽 N 小时
    all_ts = sp_with_coord.loc[orig_fallback_mask, "ts"].dropna()
    if len(all_ts) == 0:
        return {"n_orig_fallback": n_orig_fallback, "n_saved": 0,
                "saved_ratio": 0.0}
    unique_hours = sorted(set([t.hour for t in all_ts]))
    if len(unique_hours) > time_subsample_hours:
        step = max(1, len(unique_hours) // time_subsample_hours)
        picked_hours = set(unique_hours[::step])
    else:
        picked_hours = set(unique_hours)

    saved_demand_indices: set[int] = set()

    # 逐时间片推进 —— 但只跑 picked_hours 里的时段
    fallback_df = sp_with_coord[orig_fallback_mask].copy()
    fallback_df["_orig_index"] = fallback_df.index

    # 富余点：free_bikes_now >= supply_threshold
    fb_col = "free_bikes_now" if "free_bikes_now" in sp_with_coord.columns else "free_bikes"
    supply_all = sp_with_coord[sp_with_coord[fb_col].astype(float) >= supply_threshold].copy()

    for ts, group in fallback_df.groupby("ts", sort=True):
        if ts.hour not in picked_hours:
            continue
        hour = int(ts.hour)

        # 该时刻的富余点（同时间片，全量快照）
        supply_at_ts = supply_all[supply_all["ts"] == ts].copy()
        if len(supply_at_ts) < 10:
            continue

        demand_pts = group.rename(columns={"_orig_index": "demand_idx"})
        saved_idx, _ = _greedy_assign(
            demand_pts=demand_pts[["latitude", "longitude", "network_tag", "demand_idx"]],
            supply_pts=supply_at_ts[["latitude", "longitude", "network_tag",
                                     "station_id", fb_col]],
            fleet=fleet, hour=hour,
            supply_threshold=supply_threshold,
            forecast_minutes=forecast_minutes,
            max_routes=max_routes_per_cycle,
            rng=rng,
        )
        saved_demand_indices.update(saved_idx)

    n_saved = sum(1 for idx in saved_demand_indices if orig_fallback_mask.get(idx, False))
    return {
        "n_orig_fallback": n_orig_fallback,
        "n_saved": n_saved,
        "n_orig_empty": n_orig_empty,
        "saved_ratio": n_saved / n_orig_fallback if n_orig_fallback > 0 else float("nan"),
        "n_fleet": len(fleet),
        "supply_threshold": supply_threshold,
        "forecast_minutes": forecast_minutes,
        "sampled_hours": len(picked_hours),
    }
