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
