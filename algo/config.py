"""常量配置：城市、阈值、路径。"""
from pathlib import Path

# CityBikes network ID（v2 API）
CITYBIKE_NETWORKS = {
    "barcelona": "bicing",
    "paris":     "velib",
}

# 比赛目标：预测 10 分钟后
FORECAST_MINUTES = 10

# 三个输出状态
STATE_HAS_BIKES    = "has_bikes"       # 预计有车
STATE_EMPTY_RISK   = "empty_risk"      # 空站风险高
STATE_INSUFFICIENT = "insufficient"    # 数据不足

# ---------- 旧版按城市硬编码阈值（deprecated，保留供 predict_threshold_rule 对比用） ----------
THRESHOLDS = {
    "barcelona": {"min_has": 8,  "trend_thresh": 0},   # 空站率 7.4%
    "paris":     {"min_has": 6,  "trend_thresh": 0},   # 空站率 3.5%
}
DEFAULT_MIN_HAS = 6
DEFAULT_TREND_THRESH = 0

# ---------- 统一规则（当前主推荐方案） ----------
# min_has 由训练集自适应（TARGET_COVERAGE 下最低 fallback）
TARGET_COVERAGE = 0.65
# 空间强度固定（邻站风险修正强度）
SPATIAL_STRENGTH = 0.3
# 升级预警窗口：[min_has+1, min_has+3] 区间 + 空间修正 → 也判空
SPATIAL_UPGRADE_WINDOW = 3
# 邻站半径（公里）
SPATIAL_RADIUS_KM = 0.5

# 路径
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR  = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)
