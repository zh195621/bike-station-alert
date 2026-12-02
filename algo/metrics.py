"""评估指标 —— 按计划书的三个核心指标。

到站扑空率 (fallback_rate)
    在所有"预测有车"的样本中，实际空站的比例。

有车建议覆盖率 (coverage)
    预测"有车"的样本占有效样本的比例。

空站预警召回率 (recall)
    在所有实际空站样本中，被正确预警的比例。

每个城市各算一遍，汇报样本数。
"""
from __future__ import annotations

import pandas as pd


def evaluate(y_true: pd.Series, y_pred_empty: pd.Series,
             y_data_ok: pd.Series | None = None,
             city: str = "all") -> dict:
    """
    y_true        : bool, 10min 后实际空站
    y_pred_empty  : bool, 预测会空站（模型输出）
    y_data_ok     : bool, 该样本 label 是否可靠
    city          : 仅用于打印
    """
    y_true = y_true.astype(bool)
    y_pred_empty = y_pred_empty.astype(bool)
    if y_data_ok is not None:
        mask = y_data_ok.fillna(False).astype(bool)
    else:
        mask = pd.Series(True, index=y_true.index)

    valid = y_true[mask]
    pred_v = y_pred_empty[mask]

    total = len(valid)
    n_true_empty = valid.sum()
    n_true_has = (~valid).sum()
    n_pred_empty = pred_v.sum()
    n_pred_has = (~pred_v).sum()

    # 到站扑空率 = 预测有车 ∩ 实际空站 / 预测有车
    mask_pred_has = ~pred_v
    pred_has_total = mask_pred_has.sum()
    if pred_has_total > 0:
        fallback = (valid[mask_pred_has]).sum() / pred_has_total
    else:
        fallback = float("nan")

    # 有车建议覆盖率
    coverage = pred_has_total / total if total else float("nan")

    # 空站预警召回率
    if n_true_empty > 0:
        recall = (pred_v & valid).sum() / n_true_empty
    else:
        recall = float("nan")

    report = {
        "city": city,
        "total_samples": total,
        "n_true_empty": int(n_true_empty),
        "n_true_has": int(n_true_has),
        "fallback_rate": fallback,
        "coverage": coverage,
        "recall": recall,
    }
    print(f"\n=== {city} (n={total:,}) ===")
    print(f"  实际空站: {n_true_empty:,}  实际有车: {n_true_has:,}")
    print(f"  预测空站: {n_pred_empty:,}  预测有车: {n_pred_has:,}")
    print(f"  到站扑空率: {fallback:.3f}")
    print(f"  有车建议覆盖率: {coverage:.3f}")
    print(f"  空站预警召回率: {recall:.3f}")
    return report
