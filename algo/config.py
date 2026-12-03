"""常量配置：城市、路径、统一规则超参。"""
from pathlib import Path

# CityBikes network ID（v2 API）
CITYBIKE_NETWORKS = {
    "barcelona": "bicing",
    "paris":     "velib",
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

# 路径
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR  = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)
