"""调配规划。

S1 ✅ 物理模型：距离 / 时段速度 / 行驶时间 / 装卸车时间
S2 ✅ 车队 dataclass：Vehicle + gen_fleet 在站点坐标上散布车
S3 待做 贪心派车逻辑
S4 待做 与统一规则对接跑反事实模拟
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
# 0-6 深夜 / 6-8 早高峰前 / 8-10 早高峰 / 10-17 平峰 / 17-19 晚高峰 / 19-22 下班 / 22-24 深夜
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
    """某小时的平均车速（km/h）。"""
    h = max(0, min(23, int(hour)))
    return float(_HOUR_SPEED_KMH[h])


def travel_minutes(dist_km: float, hour: int,
                   rng: random.Random | None = None) -> float:
    """从距离 + 出发时段 → 行驶时间（分钟），含 ±10% 随机波动。"""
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
    """一辆调度车。

    vid           : 唯一 ID
    network_tag   : 所属城市网络（bicing / velib）
    lat / lon     : 当前位置（度）
    load          : 当前载量（辆）
    capacity      : 最大载量
    busy_until_min: 忙到模拟时钟的第几分钟（0.0 = 现在空闲）
    """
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

    每辆车：随机放在一个站点附近（±200m 抖动），初始载重 15~20 辆（满载率 ~85%）。

    Parameters
    ----------
    stations : pd.DataFrame
        列: station_id, network_tag, latitude, longitude
    n_per_network : dict[network_tag, 车数]
        默认规则：站点 <600 → 8 辆，<1500 → 15 辆，≥1500 → 25 辆
    seed : 随机种子（可复现）

    Returns
    -------
    list[Vehicle]，按 network_tag 自然分组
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
            lat = base_lat + rng.uniform(-0.0015, 0.0015)   # ~200m 抖动
            lon = base_lon + rng.uniform(-0.0015, 0.0015)
            load = rng.randrange(15, VEHICLE_CAPACITY + 1)  # 初始载重充足
            fleet.append(Vehicle(vid=vid, network_tag=net,
                                 lat=lat, lon=lon, load=load))
            vid += 1
    return fleet


# ============================================================
# S3 · 贪心派车逻辑
# ============================================================

MIN_LOAD_TO_RESCUE = 5   # 少于此载重的车视为"无货"，救不了


def trip_time(vehicle: Vehicle,
              demand_lat: float, demand_lon: float,
              hour: int,
              rng: random.Random) -> float:
    """有货车 → 空站的完整行程时间（分钟）。

    只有一段：车直接从当前位置去空站 → 卸车。
    """
    d = haversine_km(vehicle.lat, vehicle.lon, demand_lat, demand_lon)
    n_drop = min(vehicle.load, MIN_LOAD_TO_RESCUE)  # 至少卸 5 辆
    return travel_minutes(d, hour, rng) + service_minutes(n_drop)


def can_rescue(vehicle: Vehicle,
               demand_lat: float, demand_lon: float,
               hour: int,
               forecast_minutes: int,
               rng: random.Random | None = None) -> tuple[bool, float]:
    """判断一辆车能不能在 forecast_minutes 内救这个空站。

    返回 (能不能救, 总耗时分钟)。
    """
    rng = rng or random.Random(0)
    if vehicle.load < MIN_LOAD_TO_RESCUE:
        # 没货 —— S1 已证明先取再送 >10min，直接放弃
        return False, float("inf")
    t = trip_time(vehicle, demand_lat, demand_lon, hour, rng)
    return t <= forecast_minutes + 1e-9, t


def greedy_dispatch(demand_pts: pd.DataFrame,
                    supply_pts: pd.DataFrame,
                    fleet: list[Vehicle],
                    hour: int,
                    forecast_minutes: int,
                    rng: random.Random | None = None) -> list[tuple[int, int, float]]:
    """贪心批量派车：给一堆空站分配空闲车。

    Parameters
    ----------
    demand_pts : DataFrame[latitude, longitude, network_tag, orig_index]
        按紧急度已排好序的空站
    supply_pts : DataFrame[latitude, longitude, network_tag]
        富余点坐标（暂没直接用，但接口预留）
    fleet : 当前车队（会修改 busy_until_min / load / lat / lon）
    hour : 当前小时
    forecast_minutes : 预测窗口
    rng : 随机种子

    Returns
    -------
    list[(demand_orig_index, vehicle_vid, trip_minutes)]
        成功派到车的空站列表
    """
    rng = rng or random.Random(0)
    dispatched: list[tuple[int, int, float]] = []

    for _, d_row in demand_pts.iterrows():
        net = d_row["network_tag"]
        lat, lon = d_row["latitude"], d_row["longitude"]
        orig_idx = int(d_row["orig_index"]) if "orig_index" in d_row else int(d_row.name)

        # 找所有同网络、空闲、有货的车
        candidates = [v for v in fleet
                      if v.network_tag == net
                      and v.load >= MIN_LOAD_TO_RESCUE
                      and v.busy_until_min <= 0 + 1e-9]   # 现在空闲

        if not candidates:
            continue

        # 挑最近的那辆
        dists = np.array([
            haversine_km(v.lat, v.lon, lat, lon) for v in candidates
        ])
        order = np.argsort(dists)

        for idx_pos in order:
            v = candidates[int(idx_pos)]
            ok, t = can_rescue(v, lat, lon, hour, forecast_minutes, rng)
            if ok:
                # 派出去，更新状态
                v.busy_until_min = t
                v.lat = lat
                v.lon = lon
                v.load -= min(v.load, MIN_LOAD_TO_RESCUE)
                dispatched.append((orig_idx, v.vid, t))
                break   # 一个空站只派一辆车

    return dispatched


# ============================================================
# S4 · 反事实模拟主循环（与统一规则对接）
# ============================================================

def simulate_rebalance(sp_df: pd.DataFrame,
                       stations: pd.DataFrame,
                       pred_empty: pd.Series,
                       fleet: list[Vehicle] | None = None,
                       forecast_minutes: int = 10,
                       max_routes_per_cycle: int = 20,
                       sample_hours: int = 6,
                       seed: int = 42) -> dict:
    """反事实模拟：如果派车，能救回多少本来会 fallback 的样本。

    流程：
    1. 统一规则漏报点（pred_has=True & actual_empty=True）作为调配目标
    2. 按时间片逐批派车（车队状态会随时间片推进更新）
    3. 返回原始漏报 vs 救回

    Parameters
    ----------
    sp_df : pd.DataFrame
        带 label 的完整 DataFrame，需列: ts, station_id, network_tag,
        free_bikes_now, label_empty, data_ok
    stations : pd.DataFrame
        站点坐标：network_tag, station_id, latitude, longitude
    pred_empty : pd.Series[bool]，与 sp_df 同 index
        predict_universal 输出
    fleet : 车队（None 则 gen_fleet 自动生成，默认 Barcelona 8 / Paris 25）
    forecast_minutes : 预测窗口
    max_routes_per_cycle : 每个时间片最多派路线（限制复杂度）
    sample_hours : 抽多少小时跑（默认 6，跑全量给 24）
    seed : 随机种子
    """
    rng = random.Random(seed)

    # ---- 关键修复：先把 index 对齐成 RangeIndex，再 merge ----
    # merge 会重置 index，所以在 merge 前就把 sp_df 和 pred_empty 都 reset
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

    # ---- 2. 时间下采样 ----
    fallback_df = sp[fallback_mask].copy()
    fallback_df["_orig_idx"] = fallback_df.index
    unique_hours = sorted(set(t.hour for t in fallback_df["ts"].dropna()))
    if len(unique_hours) > sample_hours:
        step = max(1, len(unique_hours) // sample_hours)
        picked_hours = set(unique_hours[::step])
    else:
        picked_hours = set(unique_hours)

    # ---- 3. 按时间片派车 ----
    saved_indices: set[int] = set()
    busy_fleet_count = 0   # 累计被派出去的车次数

    for ts, grp in fallback_df.groupby("ts", sort=True):
        if ts.hour not in picked_hours:
            continue
        hour = int(ts.hour)

        # 关键：每个时间片开始时把车队"重置"为全部空闲
        # （简化假设：前一个时间片派出去的车在 5min 间隔内能回来）
        for v in fleet:
            v.busy_until_min = 0.0

        # 按紧急度排序（free_bikes_now 越小越该先救）
        grp = grp.sort_values("free_bikes_now", ascending=True)

        # 组装 demand_pts
        demand_pts = grp.rename(columns={"_orig_idx": "orig_index"})[
            ["latitude", "longitude", "network_tag", "orig_index"]
        ].copy()

        dispatched = greedy_dispatch(
            demand_pts=demand_pts,
            supply_pts=pd.DataFrame(),   # 暂不用
            fleet=fleet,
            hour=hour,
            forecast_minutes=forecast_minutes,
            rng=rng,
        )

        for orig_idx, _vid, _t in dispatched:
            saved_indices.add(int(orig_idx))
            busy_fleet_count += 1

    n_saved = sum(1 for idx in saved_indices if fallback_mask.get(idx, False))

    return {
        "n_orig_fallback": n_orig_fallback,
        "n_saved": n_saved,
        "n_orig_empty": n_orig_empty,
        "saved_ratio": n_saved / n_orig_fallback if n_orig_fallback > 0 else float("nan"),
        "n_fleet": len(fleet),
        "total_dispatches": busy_fleet_count,
        "sampled_hours": len(picked_hours),
        "forecast_minutes": forecast_minutes,
    }
