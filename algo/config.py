"""常量配置：城市、路径、统一规则超参。"""
from pathlib import Path
import math

# CityBikes network ID（v2 API）
CITYBIKE_NETWORKS = {
    "barcelona":  "bicing",
    "paris":      "velib",
    "valencia":   "valenbisi",
}

# 比赛目标：预测多少分钟后
FORECAST_MINUTES = 10

# ---------- 统一规则（当前主推荐方案） ----------
# 库存阈值由训练集自适应（TARGET_COVERAGE 约束下最低扑空率）
# 含义：库存 ≤ 这个数 → 直接判空站
# 巴塞罗那空站率 11% → 自适应库存阈值 = 1（原 2，调配兜底后可降）
# 巴黎空站率 5% → 自适应库存阈值 = 3（原 4，调配兜底后可降）

# 有车建议覆盖率下限（纯预测自适应的约束）
# 覆盖率太低 = 系统不敢说"有车"，用户不敢用
TARGET_COVERAGE = 0.65

# 空间风险触发阈值（邻站空站比例 ≥ 这个数 → 也判空）
# 固定 0.3 通用所有城市：500m 内 30% 站已空 = 这片正在被扫货
SPATIAL_STRENGTH = 0.3

# 升级预警窗口：[库存阈值+1, 库存阈值+3] 区间 → 加空间修正也判空
# 抓"库存看起来还够但周围已经在空"的边缘站
SPATIAL_UPGRADE_WINDOW = 3

# 邻站半径（公里）：500m 骑行距离 2-3 分钟，区域内库存相关
SPATIAL_RADIUS_KM = 0.5

# ---------- 调配兜底（统一规则的扩展） ----------
# 假设调配能救回的漏报空站比例（多站策略 + 载重重置下约 75-85%）
RESCUE_RATIO = 0.75

# 调配目标库存偏移：在预测"有车"的站里，库存 ≤ 库存阈值 + 这个偏移就派车去补
# 真实场景：提前救火，不等它真的空
DISPATCH_FB_OFFSET = 2

# ---------- 车队规模自适应公式（95% 救回率目标） ----------
# 三城扫描结论：卸=3 固定 + 车队按站点数自适应
# 瓦伦西亚 314站 → 15辆，巴塞 1000站 → 30辆，巴黎 1600站 → ~46辆
# 统一公式：车队 = max(round(站点数/35), 15)
FLEET_PER_STATIONS = 35        # 每 35 站一辆调度车
FLEET_MIN = 15                 # 小城下限（瓦伦西亚 314/35=9→取 15）
DROP_PER_STOP = 3              # 固定：每站卸 3 辆（三城一致最优）


def compute_fleet_size(n_stations: int) -> int:
    """根据站点数自适应计算调度车队规模。

    目标：卸=3 时救回率 ≥ 95%。
    公式：max(round(n_stations / 35), 15)
    三城验证：瓦伦西亚 314→15(97%)，巴塞 1000→29(95%)，巴黎 1600→46(≥95%)
    """
    return max(round(n_stations / FLEET_PER_STATIONS), FLEET_MIN)


# ---------- 三个封存参照方案（后续所有新方案必须跟这三个比） ----------
# mh 由各城训练集自适应得出（方案A: fit_universal, 方案B: fit_universal_with_rebalance）
# 此配置只写算法框架参数，不硬编码任何城市专属数值

FROZEN_BASELINES = {
    # 基线：库存不变预测（free_bikes_now == 0 → 判空）
    "基线(库存不变)": {
        "mode":            "baseline",
        "spatial_strength": None,
        "upgrade_window":   None,
        "fleet_size":       0,
        "drop_per_stop":    None,
    },
    # 方案A：纯预测自适应（统一规则，无调配）
    # mh 由 fit_universal(train) 自适应得出（coverage≥0.65 下 fb 最低）
    "方案A(纯预测自适应)": {
        "mode":             "planA_adaptive_mh",
        "spatial_strength": 0.3,
        "upgrade_window":   3,
        "fleet_size":       0,
        "drop_per_stop":    None,
    },
    # 方案B：低 mh + 调配兜底（当前最优）
    # mh 由 fit_universal_with_rebalance(train) 自适应得出（真实调配模拟）
    # drop_per_stop 固定 3（三城扫描一致最优）
    # fleet_size=None → 运行时按站点数自适应 compute_fleet_size
    "方案B(调配兜底)": {
        "mode":             "planB_adaptive_mh",
        "spatial_strength": 0.3,
        "upgrade_window":   3,
        "fleet_size":       None,     # 自适应：compute_fleet_size(len(stations))
        "drop_per_stop":    3,        # 固定：每站卸 3 辆
    },
}

# 路径
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR  = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)
