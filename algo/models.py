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
                                  stations: pd.DataFrame,
                                  fleet_size: int | None = None,
                                  drop_per_stop: int = 3,
                                  target_coverage: float = TARGET_COVERAGE,
                                  max_min_has: int = 20,
                                  seed: int = 42) -> float:
    """自适应搜索库存阈值，每个候选都跑真实调配模拟。

    逻辑：
    1. 先跑纯预测自适应拿到 baseline 库存阈值 + baseline 指标
    2. 枚举 mh=0 ~ baseline，每个都跑 simulate_rebalance 真实调配
    3. 约束：调配后 fb ≤ baseline_fb × 2 且 rec ≥ baseline_rec - 0.01
    4. 满足约束里选 coverage 最高的 mh

    Parameters
    ----------
    train_df : pd.DataFrame
        训练集（时间序前半段的 sp_ok）
    stations : pd.DataFrame
        站点坐标（含 network_tag, station_id, lat, lon）
    fleet_size : int | None
        每城车队规模，None 时按站点数自适应 compute_fleet_size
    drop_per_stop : int
        每站卸车量，默认 3（三城扫描一致最优）
    target_coverage : float
        纯预测自适应的覆盖率下限，默认 0.65
    max_min_has : int
        纯预测自适应搜索上限，默认 20
    seed : int
        随机种子

    Returns
    -------
    float
        推荐库存阈值
    """
    from algo.config import FORECAST_MINUTES, SPATIAL_RADIUS_KM, TARGET_SAVED_RATIO
    from algo.spatial import build_neighbors
    from algo.rebalance import simulate_rebalance, gen_fleet, compute_depots, find_min_fleet

    mask = train_df["data_ok"].fillna(False).astype(bool)
    yt_ok = train_df["label_empty"].astype(bool)[mask].reset_index(drop=True)
    n_total = len(yt_ok)

    # 先确定当前城市
    net_in_train = train_df["network_tag"].iloc[0] if "network_tag" in train_df.columns else None
    st_net = stations[stations["network_tag"] == net_in_train].copy() if net_in_train else stations

    # Step 1: 纯预测自适应 baseline
    mh_baseline = int(fit_universal(train_df, target_coverage, max_min_has))
    pred_bl = predict_universal(train_df, mh_baseline).reset_index(drop=True)
    pred_bl_ok = pred_bl[mask].reset_index(drop=True)
    tp_base = int(((pred_bl_ok) & (yt_ok)).sum())
    fn_base = int(((~pred_bl_ok) & (yt_ok)).sum())
    tn_base = int(((~pred_bl_ok) & (~yt_ok)).sum())
    n_has_base = tn_base + fn_base
    fb_base = fn_base / n_has_base if n_has_base > 0 else 0.0
    rec_base = tp_base / (tp_base + fn_base) if (tp_base + fn_base) > 0 else 0.0
    cov_base = n_has_base / n_total if n_total > 0 else 0.0

    print(f"[fit_universal_with_rebalance] baseline mh={mh_baseline}  "
          f"fb={fb_base:.4f}  cov={cov_base:.3f}  rec={rec_base:.3f}")

    # Step 2: 准备调配基础设施
    neighbors = build_neighbors(st_net, SPATIAL_RADIUS_KM)
    depots = compute_depots(stations)

    # 车队规模：None → 二分搜 mh=0 的最小达标车队（mh=0 覆盖最宽，车队需求最大）
    if fleet_size is None:
        pred_0 = predict_universal(train_df, 0.0).reset_index(drop=True)
        fleet_size = find_min_fleet(
            sp_df=train_df, stations=st_net, pred_empty=pred_0,
            min_has=0.0, depots=depots, net_tag=net_in_train,
            target_saved_ratio=TARGET_SAVED_RATIO,
            drop_per_stop=drop_per_stop, seed=seed,
        )
    fleet = gen_fleet(stations, n_per_network={net_in_train: fleet_size}, seed=seed)

    # Step 3: 枚举 mh，跑真实调配
    fb_ceil = fb_base * 2.0 + 1e-9      # fb ≤ baseline × 2
    rec_floor = rec_base - 0.01 + 1e-9  # rec ≥ baseline - 0.01
    best = None  # (mh, cov, fb_after, rec_after, n_saved)

    for mh in range(0, mh_baseline + 1):
        pred = predict_universal(train_df, float(mh)).reset_index(drop=True)
        pred_ok = pred[mask].reset_index(drop=True)
        tp = int(((pred_ok) & (yt_ok)).sum())
        fn = int(((~pred_ok) & (yt_ok)).sum())
        tn = int(((~pred_ok) & (~yt_ok)).sum())
        n_has = tn + fn
        cov_orig = n_has / n_total if n_total > 0 else 0.0

        # 跑真实调配
        res = simulate_rebalance(
            sp_df=train_df, stations=stations, pred_empty=pred, min_has=mh,
            fleet=fleet, depots=depots, forecast_minutes=FORECAST_MINUTES,
            sample_hours=24, seed=seed, drop_per_stop=drop_per_stop,
        )
        n_saved = res["n_saved"]
        fn_after = max(0, fn - n_saved)
        fb_after = fn_after / max(1, n_has)
        rec_after = tp / max(1, tp + fn_after)
        rescue_rate = n_saved / max(1, fn)

        ok = fb_after <= fb_ceil and rec_after >= rec_floor
        flag = "✅" if ok else "❌"
        print(f"  mh={mh}: cov={cov_orig:.3f}  调后fb={fb_after:.4f}(≤{fb_ceil:.4f})  "
              f"调后rec={rec_after:.3f}(≥{rec_floor:.3f})  救回={rescue_rate:.0%}  {flag}")

        if ok:
            if best is None or cov_orig > best[1] + EPS:
                best = (float(mh), cov_orig, fb_after, rec_after, n_saved)

    if best is None:
        print(f"[fit_universal_with_rebalance] 未找到满足约束的 mh, "
              f"回退到纯预测自适应 mh={mh_baseline}")
        return float(mh_baseline)

    mh_rec, cov_rec, fb_rec, rec_rec, _ = best

    fit_universal_with_rebalance._last_fleet_size = fleet_size
    print(f"[fit_universal_with_rebalance] 推荐 mh={mh_rec:g}  "
          f"(baseline mh={mh_baseline})  车队={fleet_size}  "
          f"cov={cov_rec:.3f}  调后fb={fb_rec:.4f}  调后rec={rec_rec:.3f}  "
          f"Δcov={cov_rec - cov_base:+.3f}  Δfb={fb_rec - fb_base:+.4f}  Δrec={rec_rec - rec_base:+.3f}")
    return mh_rec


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
