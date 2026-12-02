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

# 阈值规则初版（跑基线后调）
MIN_BIKES_EMPTY_RISK = 0          # 当前 free_bikes <= 此值直接判空
MIN_BIKES_HAS        = 3          # 当前 free_bikes >= 此值判有车
# 中间区间 + 趋势再分

# 路径
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR  = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)
