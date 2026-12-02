"""algo — 跨城市共享单车空站预警算法侧。

主入口：fit_universal（训练自适应阈值）+ predict_universal（统一规则推理）。
"""
from .config import CITYBIKE_NETWORKS, DATA_DIR
from .spatial import build_neighbors, compute_spatial_risk
from .models import (
    predict_baseline_inventory_unchanged,
    fit_universal, predict_universal,
)

__all__ = [
    "CITYBIKE_NETWORKS", "DATA_DIR",
    "build_neighbors", "compute_spatial_risk",
    "predict_baseline_inventory_unchanged",
    "fit_universal", "predict_universal",
]
