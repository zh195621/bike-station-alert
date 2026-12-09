"""调配规划。

S1 ✅ 物理模型：距离 / 时段速度 / 行驶时间 / 装卸车时间
S2 ✅ 车队 dataclass：Vehicle + gen_fleet 在站点坐标上散布车
S3 ✅ 贪心派车：一辆车顺路救多站
S4 ✅ 与统一规则对接反事实模拟
S5 ✅ 车队持续运作 + 补车策略（仓库 / 富余站并行）
"""
from __future__ import annotations

import dataclasses
import random

import numpy as np
import pandas as pd


# ============================================================
# 基础参数（工程估计，无真实数据，后续可替换）
# ============================================================

# 时段平均车速（km/h）—— 按小时分档
_HOUR_SPEED_KMH: dict[int, float] = {
    0: 30,  1: 30,  2: 30,  3: 30,  4: 30,  5: 28,
    6: 22,  7: 18,
    8: 15,  9: 15,
    10: 25, 11: 25, 12: 22, 13: 25, 14: 25, 15: 25, 16: 22,
    17: 18, 18: 18,
    19: 22, 20: 22, 21: 22,
    22: 28, 23: 30,
}

# 装/卸车服务参数
BIKE_LOAD_TIME_SEC = 30.0     # 1 辆自行车平均装/卸耗时
VEHICLE_CAPACITY = 20         # 每辆车最大载量（辆）

# 调配参数
DROP_PER_STOP = 3             # 每站卸车数量（三城扫描一致最优）
MIN_LOAD_TO_RESCUE = 5        # 最低载重才能派车
REFUEL_FROM_RICH = 5          # 从富余站取车数量
RICH_STATION_FB_OFFSET = 3    # 富余站判定：free_bikes_now >= min_has + 3


# ============================================================
# 距离
# ============================================================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """两点直线距离（km）。"""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(r * c)


# ============================================================
# 速度 / 时间
# ============================================================

def speed_kmh_at(hour: int) -> float:
    h = max(0, min(23, int(hour)))
    return float(_HOUR_SPEED_KMH[h])


def travel_minutes(dist_km: float, hour: int,
                   rng: random.Random | None = None) -> float:
    rng = rng or random.Random(0)
    v = speed_kmh_at(hour)
    jitter = 1.0 + rng.uniform(-0.1, 0.1)
    return dist_km / v * 60.0 * jitter


def service_minutes(n_bikes: int) -> float:
    """装/卸 n_bikes 辆耗时（分钟）。"""
    return max(0.0, n_bikes) * BIKE_LOAD_TIME_SEC / 60.0


# ============================================================
# S2 · 车队 dataclass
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


def gen_fleet(stations: pd.DataFrame,
              n_per_network: dict[str, int] | None = None,
              seed: int = 42) -> list[Vehicle]:
    """按城市在站点坐标表上散布初始车队。
    每辆车：随机放在一个站点附近（±200m 抖动），初始载重 15~20 辆。
    """
    rng = random.Random(seed)
    fleet: list[Vehicle] = []

    if n_per_network is None:
        n_per_network = {
            net: (8 if len(g) < 600 else 15 if len(g) < 1500 else 25)
            for net, g in stations.groupby("network_tag")
        }

    vid = 0
    for net, g in stations.groupby("network_tag"):
        coords = g[["latitude", "longitude"]].values
        n = n_per_network.get(net, 10)
        for _ in range(n):
            idx = rng.randrange(len(g))
            base_lat, base_lon = coords[idx]
            lat = base_lat + rng.uniform(-0.0015, 0.0015)
            lon = base_lon + rng.uniform(-0.0015, 0.0015)
            load = rng.randrange(15, VEHICLE_CAPACITY + 1)
            fleet.append(Vehicle(vid=vid, network_tag=net,
                                 lat=lat, lon=lon, load=load))
            vid += 1
    return fleet


def compute_depots(stations: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """每个城市的仓库位置（站点坐标几何中心附近）。
    """
    depots = {}
    for net, g in stations.groupby("network_tag"):
        depots[net] = (float(g["latitude"].mean()), float(g["longitude"].mean()))
    return depots


# ============================================================
# S5 · 补车策略（仓库 / 富余站并行）
# ============================================================

def refuel_vehicle(v: Vehicle,
                   rich_pts: pd.DataFrame | None,
                   depot_lat: float, depot_lon: float,
                   hour: int,
                   rng: random.Random | None = None) -> float:
    """让载重不够的车去补车。

    补车方式二选一（取时间最短的）：
      A. 回仓库：去仓库 → 装满 capacity 辆
      B. 去富余站：去最近富余站 → 取 REFUEL_FROM_RICH 辆

    更新 v.lat, v.lon, v.load, v.busy_until_min。
    返回补车耗时（分钟）。
    """
    rng = rng or random.Random(0)
    needed = VEHICLE_CAPACITY - v.load   # 理想状态：补满

    # 方案 A：回仓库
    d_depot = haversine_km(v.lat, v.lon, depot_lat, depot_lon)
    t_a = travel_minutes(d_depot, hour, rng) + service_minutes(needed)

    # 方案 B：去富余站取车
    best_t_b = float("inf")
    best_rich_pos = None
    if rich_pts is not None and len(rich_pts) > 0:
        dists = np.array([
            haversine_km(v.lat, v.lon, row.latitude, row.longitude)
            for _, row in rich_pts.iterrows()
        ])
        nearest = int(np.argmin(dists))
        d_b = dists[nearest]
        t_b = travel_minutes(d_b, hour, rng) + service_minutes(REFUEL_FROM_RICH)
        if t_b < t_a:
            best_t_b = t_b
            best_rich_pos = nearest

    if best_rich_pos is not None:
        # 方案 B 更快
        row = rich_pts.iloc[best_rich_pos]
        v.lat = row["latitude"]
        v.lon = row["longitude"]
        v.load = min(v.load + REFUEL_FROM_RICH, VEHICLE_CAPACITY)
        v.busy_until_min = best_t_b
        return best_t_b
    else:
        # 方案 A 更快（或没有富余站）
        v.lat = depot_lat
        v.lon = depot_lon
        v.load = VEHICLE_CAPACITY
        v.busy_until_min = t_a
        return t_a


# ============================================================
# S3 · 贪心派车逻辑（载重够直接派，不够先补）
# ============================================================

def greedy_dispatch(demand_pts: pd.DataFrame,
                    supply_pts: pd.DataFrame,
                    fleet: list[Vehicle],
                    depots: dict[str, tuple[float, float]] | None = None,
                    hour: int = 10,
                    forecast_minutes: int = 10,
                    rng: random.Random | None = None,
                    drop_per_stop: int = DROP_PER_STOP,
                    allow_multi_stop: bool = True) -> list[tuple[int, int, float]]:
    """贪心批量派车。

    三个改进：
    1. 载重 < drop_per_stop → 必须补车（仓库/富余站比时间）
    2. 先取后送：出车前或路线中，载重 ≤ 一半且附近有富余站 → 顺路取 5 辆再送空站
    3. 多站配送：一辆车顺路救多个空站（同原逻辑）
    """
    rng = rng or random.Random(0)
    dispatched: list[tuple[int, int, float]] = []

    remaining = demand_pts.reset_index(drop=True).copy()

    # 预处理富余站坐标（这个时间片里可以被顺路取的）
    has_rich = supply_pts is not None and len(supply_pts) > 0
    if has_rich:
        rich_coords = supply_pts[["latitude", "longitude"]].values

    PREEMPTIVE_THRESHOLD = VEHICLE_CAPACITY // 2   # 载重 ≤ 10 就考虑顺路补
    EXTRA_TOLERANCE_MIN = 2.0                       # 先取后送最多比直接去空站多花 2min

    for v in fleet:
        if len(remaining) == 0:
            break
        if v.busy_until_min > 0 + 1e-9:
            continue
        if len(remaining) == 0:
            break

        # ── 必须补车（载重不够一次配送）──
        if v.load < drop_per_stop:
            if depots is None:
                continue
            depot_lat, depot_lon = depots[v.network_tag]
            refuel_vehicle(v, supply_pts, depot_lat, depot_lon, hour, rng)
            if v.load < drop_per_stop:
                continue

        cur_lat, cur_lon = v.lat, v.lon
        cur_load = v.load
        time_used = 0.0
        route_points: list[int] = []

        while cur_load >= drop_per_stop and len(remaining) > 0:
            dists = np.array([
                haversine_km(cur_lat, cur_lon, row.latitude, row.longitude)
                for _, row in remaining.iterrows()
            ])
            nearest_pos = int(np.argmin(dists))
            nearest_row = remaining.iloc[nearest_pos]
            d_demand = dists[nearest_pos]

            # ── 先取后送 / 预防性补车判断 ──
            do_preemptive = False
            preemptive_info = None  # (rich_lat, rich_lon, d_rich, d_rich_to_demand)

            if has_rich and cur_load <= PREEMPTIVE_THRESHOLD:
                dists_rich = np.array([
                    haversine_km(cur_lat, cur_lon, rich_coords[i, 0], rich_coords[i, 1])
                    for i in range(len(rich_coords))
                ])
                rich_pos = int(np.argmin(dists_rich))
                d_rich = dists_rich[rich_pos]
                rich_lat, rich_lon = rich_coords[rich_pos]

                t_direct = travel_minutes(d_demand, hour, rng) + service_minutes(drop_per_stop)
                t_rich = travel_minutes(d_rich, hour, rng) + service_minutes(REFUEL_FROM_RICH)
                d_rich_to_demand = haversine_km(rich_lat, rich_lon,
                                                nearest_row["latitude"], nearest_row["longitude"])
                t_rich_to_demand = travel_minutes(d_rich_to_demand, hour, rng) + service_minutes(drop_per_stop)
                t_total_with_refuel = t_rich + t_rich_to_demand

                # 条件：先取后送总时间 ≤ 直接去空站时间 + 容忍度，且不超窗口
                if (time_used + t_total_with_refuel <= forecast_minutes + 1e-9
                        and t_total_with_refuel <= t_direct + EXTRA_TOLERANCE_MIN):
                    do_preemptive = True
                    preemptive_info = (rich_lat, rich_lon, d_rich, d_rich_to_demand)

            if do_preemptive and preemptive_info is not None:
                # 先去富余站取车
                rich_lat, rich_lon, d_rich, d_rich_to_demand = preemptive_info
                cur_lat, cur_lon = rich_lat, rich_lon
                time_used += travel_minutes(d_rich, hour, rng) + service_minutes(REFUEL_FROM_RICH)
                cur_load = min(cur_load + REFUEL_FROM_RICH, VEHICLE_CAPACITY)
                # 再去空站
                cur_lat = nearest_row["latitude"]
                cur_lon = nearest_row["longitude"]
                time_used += travel_minutes(d_rich_to_demand, hour, rng) + service_minutes(drop_per_stop)
            else:
                # 直接去空站
                t_travel = travel_minutes(d_demand, hour, rng)
                t_service = service_minutes(drop_per_stop)
                if time_used + t_travel + t_service > forecast_minutes + 1e-9:
                    break
                time_used += t_travel + t_service
                cur_lat = nearest_row["latitude"]
                cur_lon = nearest_row["longitude"]

            cur_load -= drop_per_stop
            route_points.append(int(nearest_row["orig_index"]))

            if not allow_multi_stop:
                break

            remaining = remaining.drop(remaining.index[nearest_pos]).reset_index(drop=True)

        if route_points:
            v.busy_until_min = time_used
            v.lat = cur_lat
            v.lon = cur_lon
            v.load = cur_load
            for oi in route_points:
                dispatched.append((oi, v.vid, time_used))

    return dispatched


# ============================================================
# S4 · 反事实模拟主循环（车队持续运作）
# ============================================================

def simulate_rebalance(sp_df: pd.DataFrame,
                       stations: pd.DataFrame,
                       pred_empty: pd.Series,
                       min_has: float | dict[str, float] | None = None,
                       fleet: list[Vehicle] | None = None,
                       depots: dict[str, tuple[float, float]] | None = None,
                       forecast_minutes: int = 10,
                       sample_hours: int = 6,
                       drop_per_stop: int = DROP_PER_STOP,
                       rich_fb_offset: int = RICH_STATION_FB_OFFSET,
                       seed: int = 42) -> dict:
    """车队持续运作 + 补车策略 + 多站配送。

    Parameters
    ----------
    min_has : float 或 {network_tag: min_has}
        库存阈值，用于判定富余站：pred_has 且 free_bikes_now >= min_has + rich_fb_offset
        传 float 则所有城市统一；传 dict 则每个城市单独；传 None 则默认 3
    rich_fb_offset : int
        富余站阈值偏移，默认 3（即 free_bikes_now >= mh + 3 才算富余）
    """
    rng = random.Random(seed)

    if min_has is None:
        min_has = 3.0
    if isinstance(min_has, (int, float)):
        _mh_val = float(min_has)
        min_has_per_net: dict[str, float] | None = None
    else:
        min_has_per_net = {k: float(v) for k, v in min_has.items()}
        _mh_val = 3.0  # 仅用于 fallback，下面按 network 单独取

    # 富余站绝对下限：调度车取 5 辆后该站至少还剩 5 辆
    RICH_ABSOLUTE_MIN = REFUEL_FROM_RICH + REFUEL_FROM_RICH  # 10

    sp_df = sp_df.reset_index(drop=True)
    pred_empty = pred_empty.reset_index(drop=True)

    stations_min = stations[["network_tag", "station_id", "latitude", "longitude"]].copy()
    sp = sp_df.merge(stations_min, on=["network_tag", "station_id"], how="left")

    ok = sp["data_ok"].fillna(False).astype(bool)
    pred_has = ~pred_empty.reindex(sp.index).fillna(False).astype(bool)
    is_empty = sp["label_empty"].astype(bool)
    fallback_mask = ok & pred_has & is_empty

    n_orig_fallback = int(fallback_mask.sum())
    n_orig_empty = int(is_empty[ok].sum())
    if n_orig_fallback == 0:
        return {"n_orig_fallback": 0, "n_saved": 0, "saved_ratio": float("nan"),
                "n_orig_empty": n_orig_empty, "n_fleet": len(fleet or [])}

    if fleet is None:
        fleet = gen_fleet(stations, seed=seed)
    if depots is None:
        depots = compute_depots(stations)

    fallback_df = sp[fallback_mask].copy()
    fallback_df["_orig_idx"] = fallback_df.index
    unique_hours = sorted(set(t.hour for t in fallback_df["ts"].dropna()))
    if len(unique_hours) > sample_hours:
        step = max(1, len(unique_hours) // sample_hours)
        picked_hours = set(unique_hours[::step])
    else:
        picked_hours = set(unique_hours)

    saved_indices: set[int] = set()
    busy_count = 0
    refuel_count = 0
    refuel_rich_count = 0
    refuel_depot_count = 0

    # 车队状态跨时间片持续，不再重置

    for ts, grp in fallback_df.groupby("ts", sort=True):
        if ts.hour not in picked_hours:
            continue
        hour = int(ts.hour)

        # ---- 富余站识别：free_bikes_now >= max(mh + offset, 绝对下限10) ----
        ts_all = sp[sp["ts"] == ts].copy()
        if len(ts_all) == 0:
            continue

        rich_list = []
        for net, g_ts in ts_all.groupby("network_tag"):
            mh_net = (min_has_per_net or {}).get(net, _mh_val)
            rich_thresh = max(mh_net + rich_fb_offset, RICH_ABSOLUTE_MIN)
            rich_list.append(g_ts[g_ts["free_bikes_now"].fillna(0) >= rich_thresh])
        rich_pts = pd.concat(rich_list)[
            ["latitude", "longitude", "network_tag"]
        ].copy() if rich_list else pd.DataFrame(columns=["latitude", "longitude", "network_tag"])

        # ---- 处理车队 busy 状态：时间过了 busy_until_min → 变空闲 ----
        # 这里简化：每个时间片把 busy_until_min 递减 5min（时间片间隔）
        for v in fleet:
            if v.busy_until_min > 0:
                v.busy_until_min = max(0.0, v.busy_until_min - 5.0)

        # 按紧急度排序
        grp = grp.sort_values("free_bikes_now", ascending=True)

        demand_pts = grp.rename(columns={"_orig_idx": "orig_index"})[
            ["latitude", "longitude", "network_tag", "orig_index"]
        ].copy()

        dispatched = greedy_dispatch(
            demand_pts=demand_pts,
            supply_pts=rich_pts,
            fleet=fleet,
            depots=depots,
            hour=hour,
            forecast_minutes=forecast_minutes,
            rng=rng,
            drop_per_stop=drop_per_stop,
        )

        for orig_idx, _vid, _t in dispatched:
            saved_indices.add(int(orig_idx))
            busy_count += 1

        # 统计补车
        for v in fleet:
            if v.load < drop_per_stop:
                refuel_count += 1

    n_saved = sum(1 for idx in saved_indices if fallback_mask.get(idx, False))

    return {
        "n_orig_fallback": n_orig_fallback,
        "n_saved": n_saved,
        "n_orig_empty": n_orig_empty,
        "saved_ratio": n_saved / n_orig_fallback if n_orig_fallback > 0 else float("nan"),
        "n_fleet": len(fleet),
        "total_dispatches": busy_count,
        "sampled_hours": len(picked_hours),
        "forecast_minutes": forecast_minutes,
        "refuel_count_at_end": refuel_count,
    }


# ============================================================
# S6 · 二分搜索最小车队（给定 mh + pred，找救回率达标最小车队）
# ============================================================

def find_min_fleet(sp_df: pd.DataFrame,
                   stations: pd.DataFrame,
                   pred_empty: pd.Series,
                   min_has: float,
                   depots: dict[str, tuple[float, float]],
                   net_tag: str,
                   target_saved_ratio: float = 0.95,
                   drop_per_stop: int = DROP_PER_STOP,
                   sample_hours: int = 24,
                   seed: int = 42,
                   max_iter: int = 20,
                   hi: int | None = None) -> int:
    """二分搜索最小车队规模，使救回率 ≥ target_saved_ratio。

    用法：pred_empty 必须是对应 sp_df 已经算好的预测（含空间特征）。
    hi: 可选，已知的上限（比如 mh=0 搜出来的车队），跳过翻倍试探。
    """
    n_stations = len(stations)
    EPS = 1e-9

    def _saved_ratio(fsz: int) -> float:
        fleet = gen_fleet(stations, n_per_network={net_tag: fsz}, seed=seed)
        res = simulate_rebalance(
            sp_df=sp_df, stations=stations, pred_empty=pred_empty, min_has=min_has,
            fleet=fleet, depots=depots, sample_hours=sample_hours,
            seed=seed, drop_per_stop=drop_per_stop,
        )
        return res.get("saved_ratio", 0.0)

    # 1. 估上限：调用者传了 hi 就直接用，否则自己估
    lo = 1
    if hi is not None:
        # 已知上限，直接二分（不验证上限够不够，调用者保证）
        pass
    else:
        hi = max(round(n_stations / 25), 5)  # 粗估上限
        hi_ratio = _saved_ratio(hi)
        for _ in range(max_iter):
            if hi_ratio >= target_saved_ratio - EPS:
                break
            hi *= 2
            hi_ratio = _saved_ratio(hi)
            if hi > n_stations:  # 安全上限
                break

    # 2. 二分
    best = hi
    while lo < hi:
        mid = (lo + hi) // 2
        r = _saved_ratio(mid)
        if r >= target_saved_ratio - EPS:
            best = mid
            hi = mid
        else:
            lo = mid + 1

    # 3. 验证 best
    final_ratio = _saved_ratio(best)
    print(f"[find_min_fleet] 目标救回≥{target_saved_ratio:.0%}  "
          f"最小车队={best}  实际救回={final_ratio:.1%}  "
          f"(站点数={n_stations})")
    return best
