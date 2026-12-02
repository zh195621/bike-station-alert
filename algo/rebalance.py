"""调配规划 · 物理模型层（S1）。

纯工具函数：距离 / 时段速度 / 行驶时间 / 装卸车时间。
不涉及车队、调度、任务分配 —— 那些是 S2/S3 的事。
"""
from __future__ import annotations

import random

import numpy as np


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
