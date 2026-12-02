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

# 阈值规则（网格搜索优化后）
# 通用规则：fb<=0 必空；fb<=min_has 且 trend<trend_thresh → 判空；否则有车
THRESHOLDS = {
    "barcelona": {"min_has": 8,  "trend_thresh": 0},   # 空站率 7.4%
    "paris":     {"min_has": 6,  "trend_thresh": 0},   # 空站率 3.5%
}
# 跨城市通用回退
DEFAULT_MIN_HAS = 6
DEFAULT_TREND_THRESH = 0

# 路径
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR  = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)
