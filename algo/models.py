"""基线 + 统一规则（自适应阈值 + 空间修正 + 调配兜底）。

指标名词对照：
  到站扑空率 = fallback / fb  — 系统说"有车"但实际空了的比例
  有车建议覆盖率 = coverage / cov — 系统给"有车"建议的站占比
  空站检出率 = recall / rec — 真空站里被正确预警到的比例
  库存阈值 = min_has / mh — 库存 ≤ 这个数判空站（自适应）
  漏报空站数 = fn — 系统判"有车"但实际空了的站数

已废弃：旧版硬编码阈值规则、逻辑回归（共线性导致效果退化为基线）。
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from .config import (
    TARGET_COVERAGE, SPATIAL_STRENGTH, SPATIAL_UPGRADE_WINDOW,
    RESCUE_RATIO, DISPATCH_FB_OFFSET,
)

EPS = 1e-9


# ---------- 基线 ----------
def predict_baseline_inventory_unchanged(df: pd.DataFrame) -> pd.Series:
    """库存不变基线：10min 后库存 = 当前库存。

    输出 label 维度的预测：True = 预测会空站。
    """
    pred_empty = df["free_bikes_now"].astype(float) <= (0 + EPS)
    return pred_empty


# ---------- 统一规则（自适应阈值 + 空间修正）----------
def fit_universal(train_df: pd.DataFrame,
                  target_coverage: float = TARGET_COVERAGE,
                  max_min_has: int = 20) -> float:
    """纯预测自适应搜索库存阈值 —— 有车建议覆盖率 ≥ 约束下到站扑空率最低。

    Parameters
    ----------
    train_df : pd.DataFrame
        必须包含列 free_bikes_now, label_empty, data_ok
    target_coverage : float
        有车建议覆盖率下限，默认 0.65
    max_min_has : int
        搜索上限，默认 20

    Returns
    -------
    float
        自适应库存阈值（整数型 float）
    """
    fb = train_df["free_bikes_now"].fillna(0)
    y_true = train_df["label_empty"].astype(bool)
    mask = train_df["data_ok"].fillna(False).astype(bool)
    yt_mask = y_true[mask]
    n_total = len(yt_mask)
    n_true_empty = yt_mask.sum()

    best: tuple[float, float, float, float] | None = None  # (库存阈值, 到站扑空率, 覆盖率, 检出率)

    for mh in range(1, max_min_has + 1):
        pred_empty = fb <= (mh + EPS)
        pred_mask = pred_empty[mask]
        n_pred_has = (~pred_mask).sum()
        coverage = n_pred_has / n_total if n_total > 0 else 0.0
        if coverage < (target_coverage - EPS):
            continue
        fb_rate = ((yt_mask & ~pred_mask).sum() / n_pred_has) if n_pred_has > 0 else 999.0
        recall = ((pred_mask & yt_mask).sum() / n_true_empty) if n_true_empty > 0 else 999.0
        if best is None or fb_rate < best[1] - EPS:
            best = (float(mh), fb_rate, coverage, recall)

    if best is None:
        print(f"[fit_universal] 未找到满足 覆盖率≥{target_coverage} 的库存阈值, "
              f"回退到 max_min_has={max_min_has}")
        return float(max_min_has)

    mh, fb_rate, cov, rec = best
    print(f"[fit_universal] 库存阈值={mh:g}  到站扑空率={fb_rate:.4f}  "
          f"有车建议覆盖率={cov:.3f}  空站检出率={rec:.3f}")
    return mh


# ---------- 统一规则 + 调配兜底（推荐主方案）----------
def fit_universal_with_rebalance(train_df: pd.DataFrame,
                                  rescue_ratio: float = RESCUE_RATIO,
                                  target_coverage: float = TARGET_COVERAGE,
                                  max_min_has: int = 20) -> tuple[float, str]:
    """自适应搜索库存阈值，考虑调配兜底后指标不劣于纯预测自适应。

    逻辑：
    1. 先跑纯预测自适应拿到 baseline 库存阈值 + baseline 指标
    2. 枚举更激进的库存阈值（比 baseline 更小）
    3. 对每个阈值，假设调配能救回 rescue_ratio 比例的漏报空站
    4. 约束：调配后 到站扑空率 ≤ baseline 且 空站检出率 ≥ baseline
    5. 从满足约束的阈值里选 有车建议覆盖率 最高的

    Parameters
    ----------
    train_df : pd.DataFrame
        必须包含列 free_bikes_now, label_empty, data_ok,
        nbr_empty_count, nbr_total_count
    rescue_ratio : float
        假设调配能救回的漏报空站比例，默认 0.75
    target_coverage : float
        纯预测自适应的覆盖率下限，默认 0.65
    max_min_has : int
        搜索上限，默认 20

    Returns
    -------
    (float, str)
        第一个是推荐库存阈值，第二个是说明字符串
    """
    fb_col = train_df["free_bikes_now"].fillna(0).astype(float)
    y_true = train_df["label_empty"].astype(bool)
    mask = train_df["data_ok"].fillna(False).astype(bool)
    yt_ok = y_true[mask].reset_index(drop=True)
    n_total = len(yt_ok)
    n_true_empty = int(yt_ok.sum())

    # Step 1: 纯预测自适应 baseline
    mh_baseline = int(fit_universal(train_df, target_coverage, max_min_has))

    # 算 baseline 指标
    def _metrics(mh_val: float) -> tuple[float, float, float, int, int, int, int]:
        pred_empty = predict_universal(train_df, mh_val).reset_index(drop=True)
        pred_ok = pred_empty[mask].reset_index(drop=True)
        tp = int(((pred_ok) & (yt_ok)).sum())         # 正确预警数
        fn = int(((~pred_ok) & (yt_ok)).sum())        # 漏报空站数
        tn = int(((~pred_ok) & (~yt_ok)).sum())       # 正确判有数
        n_pred_has = tn + fn
        fb_rate = fn / n_pred_has if n_pred_has > 0 else 0.0
        cov = n_pred_has / n_total if n_total > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return fb_rate, cov, rec, tp, fn, tn, n_pred_has

    fb_base, cov_base, rec_base, tp_base, fn_base, tn_base, n_has_base = _metrics(mh_baseline)

    # Step 2: 枚举更激进的库存阈值
    best: tuple[float, float, float, float, int] | None = None

    for mh in range(1, mh_baseline + 1):
        fb_orig, cov_orig, rec_orig, tp, fn, tn, n_has = _metrics(float(mh))

        # 假设调配救回 rescue_ratio 比例的漏报空站
        fn_after = int(fn * (1.0 - rescue_ratio))
        fb_after = fn_after / n_has if n_has > 0 else 0.0
        rec_after = tp / (tp + fn_after) if (tp + fn_after) > 0 else 0.0

        # 严格约束：调配后不比 baseline 差
        if fb_after <= fb_base + EPS and rec_after >= rec_base - EPS:
            if best is None or cov_orig > best[2] + EPS:
                best = (float(mh), fb_after, cov_orig, rec_after, fn_after)

    if best is None:
        print(f"[fit_universal_with_rebalance] 未找到满足约束的更激进库存阈值, "
              f"回退到纯预测自适应 库存阈值={mh_baseline}")
        return float(mh_baseline), "pure_fallback"

    mh_rec, fb_rec, cov_rec, rec_rec, _ = best
    print(f"[fit_universal_with_rebalance] 推荐库存阈值={mh_rec:g}  "
          f"(纯预测自适应={mh_baseline})  "
          f"到站扑空率={fb_rec:.4f} 有车建议覆盖率={cov_rec:.3f} 空站检出率={rec_rec:.3f}  "
          f"Δ覆盖率={cov_rec - cov_base:+.3f}  Δ扑空率={fb_rec - fb_base:+.4f}  Δ检出率={rec_rec - rec_base:+.3f}")
    return mh_rec, "with_rebalance"


def predict_universal(df: pd.DataFrame,
                      min_has: float,
                      spatial_strength: float = SPATIAL_STRENGTH,
                      upgrade_window: int = SPATIAL_UPGRADE_WINDOW) -> pd.Series:
    """统一规则推理：库存阈值 + 邻站空间风险修正。

    三段式判断（全部用误差判断替代精确相等）：
    1. 库存 ≤ 库存阈值 → 直接判空站
    2. 库存在 (库存阈值, 库存阈值 + 升级预警窗口] 区间 → 若邻站空站比例 ≥ 空间风险触发阈值 也判空
    3. 库存 > 库存阈值 + 升级预警窗口 → 判有车

    Parameters
    ----------
    df : pd.DataFrame
        必须包含列 free_bikes_now, nbr_empty_count, nbr_total_count
    min_has : float
        训练得到的自适应库存阈值
    spatial_strength : float
        空间风险触发阈值，默认 0.3
    upgrade_window : int
        升级预警窗口上限差，默认 3

    Returns
    -------
    pd.Series[bool]
        True = 预测空站
    """
    fb = df["free_bikes_now"].fillna(0).astype(float)
    nbr_empty = df["nbr_empty_count"].fillna(0).astype(float)
    nbr_total = df["nbr_total_count"].fillna(0).astype(float).replace(0.0, 1.0)
    risk_ratio = nbr_empty / nbr_total

    threshold = float(min_has)
    upper = threshold + float(upgrade_window)

    pred_empty = pd.Series(False, index=df.index, dtype=bool)

    # 段 1：低库存直接判空
    pred_empty[fb <= (threshold + EPS)] = True

    # 段 2：中库存 + 邻站风险 → 也判空
    mid_mask = (fb > (threshold + EPS)) & (fb <= (upper + EPS))
    risk_mask = risk_ratio >= (spatial_strength - EPS)
    pred_empty[mid_mask & risk_mask] = True

    return pred_empty


# ---------- 调配目标选择（真实场景，无事后标签）----------
def select_dispatch_targets(df: pd.DataFrame,
                             pred_empty: pd.Series,
                             min_has: float,
                             fb_offset: int = DISPATCH_FB_OFFSET) -> pd.Series:
    """在预测输出的"有车"站点里，挑出需要调度车去补的。

    真实场景：只有 pred_empty（事前预测），没有 label（事后结果）。
    挑 预测"有车" 且 当前库存 ≤ 库存阈值 + 偏移 的站 → 提前派车补。

    Parameters
    ----------
    df : pd.DataFrame
        必须包含列 free_bikes_now
    pred_empty : pd.Series[bool]
        predict_universal 的输出
    min_has : float
        训练得到的自适应库存阈值
    fb_offset : int
        库存偏移量，默认 2

    Returns
    -------
    pd.Series[bool]
        True = 这个站需要派调度车去补
    """
    fb = df["free_bikes_now"].fillna(0).astype(float)
    threshold = float(min_has) + float(fb_offset)
    dispatch = (~pred_empty.reset_index(drop=True)) & (fb <= (threshold + EPS))
    return dispatch
