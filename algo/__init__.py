"""algo — 跨城市共享单车空站预警算法侧。

主入口：
  fit_universal_with_rebalance（训练 + 调配兜底，推荐主方案）
  fit_universal             （纯预测自适应阈值，无调配）
  predict_universal          （统一规则推理）
  select_dispatch_targets    （调配目标选择）
"""
from .config import CITYBIKE_NETWORKS, DATA_DIR
from .spatial import build_neighbors, compute_spatial_risk
from .models import (
    predict_baseline_inventory_unchanged,
    fit_universal, fit_universal_with_rebalance,
    predict_universal, select_dispatch_targets,
)

__all__ = [
    "CITYBIKE_NETWORKS", "DATA_DIR",
    "build_neighbors", "compute_spatial_risk",
    "predict_baseline_inventory_unchanged",
    "fit_universal", "fit_universal_with_rebalance",
    "predict_universal", "select_dispatch_targets",
]
