"""共享单车三方案实时演示后端。

启动：python web/server.py  (从项目根目录)
访问：http://127.0.0.1:8000

依赖：
  citybikes-live-integration/backend/live_snapshot.py 先跑一次（或 --watch）
  data/web_params.json 预训练参数
  data/bicing-velib-stations-2026-10.parquet 站点坐标
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from algo.config import SPATIAL_RADIUS_KM
from algo.spatial import build_neighbors
from algo.models import predict_universal
from algo.rebalance import (
    Vehicle, gen_fleet, compute_depots, greedy_dispatch,
    haversine_km, speed_kmh_at, travel_minutes, service_minutes,
    DROP_PER_STOP, VEHICLE_CAPACITY, MIN_LOAD_TO_RESCUE,
    RICH_STATION_FB_OFFSET, REFUEL_FROM_RICH,
)

# ──────────────────────────── 常量 ────────────────────────────
LIVE_DIR = ROOT / "citybikes-live-integration" / "backend" / "data" / "live"
STATIONS_PARQUET = ROOT / "data" / "bicing-velib-stations-2026-10.parquet"
PARAMS_JSON = ROOT / "data" / "web_params.json"
FORECAST_MIN = 10
REFRESH_SEC = 120              # 实时快照刷新间隔
DISPATCH_WINDOW_MIN = 10       # 派车计划覆盖未来 10 分钟

# ──────────────────────────── 全局状态 ────────────────────────────
app = FastAPI(title="Bike Rebalance Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 预加载的数据
G_STATIONS: dict[str, pd.DataFrame] = {}        # network_tag → stations DF
G_NEIGHBORS: dict[str, dict[str, list[str]]] = {}  # network_tag → sid → nbr sids
G_PARAMS: dict = {}                             # network_tag → {mh_planA, mh_planB, fleet_size_planB}
G_DEPOTS: dict[str, tuple[float, float]] = {}   # network_tag → (lat, lon)

# 车队状态（持续运作，跨请求）
G_FLEETS: dict[str, list[Vehicle]] = {}

# JSON 新鲜度监测：network_tag → {"mtime": float, "same_count": int, "path": str}
# 如果连续 3 次请求 mtime 不变，说明 watcher 挂了，在接口里返回警告让前端提示
G_JSON_HEALTH: dict[str, dict] = {}

# 上次调度的车辆轨迹（前端用来画路径）
# network_tag → [ {vid, path: [{lat, lon, station_id?, type:"depot|station|rich"}], progress: 0~1} ]
G_VEHICLE_ROUTES: dict[str, list[dict]] = {}

# 上次处理时间戳
G_LAST_TS: dict[str, float] = {}

# 滑动窗口历史缓存：network_tag → [ {"ts": float, "pred": dict station_id → {plan_base, plan_a, plan_b, free_bikes_now}} ]
# 只保留最近 ~30 分钟（约 15 条，按 2 分钟间隔）
G_HISTORY: dict[str, list[dict]] = {}


def load_all():
    """启动时加载所有静态数据 + 初始化车队。"""
    global G_STATIONS, G_NEIGHBORS, G_PARAMS, G_DEPOTS, G_FLEETS

    # 站点坐标
    all_st = pd.read_parquet(STATIONS_PARQUET)
    for net in ("bicing", "velib"):
        sub = all_st[all_st.network_tag == net].copy()
        # 统一 station_id 为 str 避免 int/str 混乱
        sub["station_id"] = sub["station_id"].astype(str)
        G_STATIONS[net] = sub

    # 邻站
    neighbors_raw = build_neighbors(all_st[all_st.network_tag.isin(["bicing", "velib"])], SPATIAL_RADIUS_KM)
    for net in ("bicing", "velib"):
        nb = neighbors_raw.get(net, {})
        G_NEIGHBORS[net] = {str(k): [str(v) for v in vs] for k, vs in nb.items()}

    # 参数
    with open(PARAMS_JSON, "r", encoding="utf-8") as f:
        G_PARAMS = json.load(f)

    # 仓库
    G_DEPOTS = compute_depots(all_st[all_st.network_tag.isin(["bicing", "velib"])])

    # 初始化车队
    for net in ("bicing", "velib"):
        st = G_STATIONS[net]
        fsz = int(G_PARAMS[net]["fleet_size_planB"])
        G_FLEETS[net] = gen_fleet(st, n_per_network={net: fsz}, seed=42)
        G_VEHICLE_ROUTES[net] = []
        G_LAST_TS[net] = time.time()
        G_HISTORY[net] = []

    print(f"[server] 加载完成:")
    for net in ("bicing", "velib"):
        print(f"  {net}: {len(G_STATIONS[net])} 站, 车队 {len(G_FLEETS[net])} 辆, "
              f"mhA={G_PARAMS[net]['mh_planA']}, mhB={G_PARAMS[net]['mh_planB']}")


def read_live_snapshot(network: str) -> tuple[list[dict] | None, str | None]:
    """读最新实时快照 JSON。返回 (rows, warning)。

    warning 可能是：
    - None: 正常
    - "Watcher 挂了！快照 JSON 已 N 分钟未更新，请重新启动 live_snapshot.py --watch"
    - 其他错误提示
    """
    path = LIVE_DIR / f"{network}.json"
    if not path.exists():
        return None, f"快照文件不存在: {path}"

    mtime = path.stat().st_mtime
    now = time.time()

    # 新鲜度监测
    health = G_JSON_HEALTH.get(network)
    if health and abs(health["mtime"] - mtime) < 1:
        health["same_count"] += 1
    else:
        health = {"mtime": mtime, "same_count": 0, "path": str(path)}
        G_JSON_HEALTH[network] = health

    # 连续 3 次请求都没变化 → watcher 挂了
    warning = None
    if health["same_count"] >= 3:
        stale_min = round((now - mtime) / 60, 1)
        warning = f"⚠️ 快照已 {stale_min} 分钟未更新，watcher 可能挂了。请运行: python citybikes-live-integration/backend/live_snapshot.py all --watch"

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f), warning


def compute_spatial_for_live(live_rows: list[dict], network: str) -> pd.DataFrame:
    """对实时快照计算邻站空间特征。

    返回 DF 含: station_id, network_tag, latitude, longitude, free_bikes,
                available_bikes, is_renting, status, nbr_empty_count, nbr_total_count
    """
    nb = G_NEIGHBORS.get(network, {})
    st = G_STATIONS[network]

    rows = []
    for r in live_rows:
        sid = str(r["station_id"])
        fb = r.get("available_bikes") if r.get("available_bikes") is not None else r.get("free_bikes", 0)
        if fb is None:
            fb = 0
        rows.append({
            "station_id": sid,
            "network_tag": network,
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "free_bikes_now": int(fb),
            "is_renting": r.get("is_renting"),
            "status": r.get("status", "unknown"),
        })

    df = pd.DataFrame(rows)
    # 排除 is_renting=0 的关门站（关门不计入统计）
    open_mask = df["is_renting"].fillna(1) != 0

    sid_list = list(df["station_id"])
    fb_arr = df["free_bikes_now"].values.astype(float)
    n = len(sid_list)

    nbr_empty = np.zeros(n, dtype=int)
    nbr_total = np.zeros(n, dtype=int)

    for i, sid in enumerate(sid_list):
        nbrs = nb.get(sid, [])
        if not nbrs:
            continue
        # 找邻居在 df 里的位置
        nb_idx = [sid_list.index(n) for n in nbrs if n in sid_list]
        if not nb_idx:
            continue
        # 只统计开门邻居
        for j in nb_idx:
            if not open_mask.iloc[j]:
                continue
            if fb_arr[j] <= 1.0 + 1e-9:
                nbr_empty[i] += 1
        nbr_total[i] = sum(1 for j in nb_idx if open_mask.iloc[j])

    df["nbr_empty_count"] = nbr_empty
    df["nbr_total_count"] = nbr_total
    return df


def run_three_plans(sp_df: pd.DataFrame, network: str) -> list[dict]:
    """跑三方案推理，返回每个站的预测结果。"""
    rows = []
    params = G_PARAMS[network]
    mh_a = float(params["mh_planA"])
    mh_b = float(params["mh_planB"])

    for _, r in sp_df.iterrows():
        fb = r["free_bikes_now"]
        nbr_e = r["nbr_empty_count"]
        nbr_t = max(int(r["nbr_total_count"]), 1)

        # 基线：库存为 0 判空
        base_empty = fb <= 0 + 1e-9

        # 方案A：纯预测自适应阈值 + 空间修正
        df_tmp = pd.DataFrame([r])
        pred_a = predict_universal(df_tmp, mh_a).iloc[0]

        # 方案B：调配兜底（先用较低阈值预测，调度在别处处理）
        pred_b = predict_universal(df_tmp, mh_b).iloc[0]

        rows.append({
            "station_id": str(r["station_id"]),
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "free_bikes": int(fb),
            "is_renting": int(r["is_renting"]) if r["is_renting"] is not None else 1,
            "status_now": r["status"],
            "plan_base": "empty" if base_empty else "has",
            "plan_a": "empty" if pred_a else "has",
            "plan_b": "empty" if pred_b else "has",
        })
    return rows


def build_dispatch_plan(sp_df: pd.DataFrame, network: str) -> dict:
    """为方案B生成调度计划：挑要补的站 + 贪心派车 + 返回车辆轨迹。"""
    params = G_PARAMS[network]
    mh_b = float(params["mh_planB"])
    fleet = G_FLEETS[network]
    depots = G_DEPOTS[network]

    now = time.time()
    dt_min = (now - G_LAST_TS[network]) / 60.0
    G_LAST_TS[network] = now

    # ── Step 1: 重置车队状态（每次请求 = 新一轮调度规划）──
    # 演示场景：每次 API 请求都从"所有车辆刚回来待命"开始，
    # 这样用户能稳定看到派车路径，不受 HTTP 请求频率影响
    for v in fleet:
        v.busy_until_min = 0.0

    # ── Step 2: 跑三方案先拿到 pred_b ──
    df_tmp = sp_df.copy()
    pred_b = predict_universal(df_tmp, mh_b)
    pred_b = pred_b.reset_index(drop=True)

    # ── Step 3: 找调度目标 ──
    # 需求 = 边缘有车站（预测有车 & 库存 ≤ mh_b + offset） + 已经空的站（free_bikes ≤ mh_b + 1）
    from algo.models import DISPATCH_FB_OFFSET
    fb_all = df_tmp["free_bikes_now"].fillna(0).astype(float).values
    thresh = mh_b + DISPATCH_FB_OFFSET
    is_margin = (~pred_b.values) & (fb_all <= thresh + 1e-9)          # 边缘 has 站
    is_empty_now = pred_b.values                                       # 方案B预测为空的站
    is_dispatch = is_margin | is_empty_now                             # 两者都派车

    # 富余站：free_bikes_now >= max(mh_b + RICH_STATION_FB_OFFSET, REFUEL_FROM_RICH*2)
    rich_thresh = max(mh_b + RICH_STATION_FB_OFFSET, REFUEL_FROM_RICH * 2)

    # ── Step 4: 贪心派车 ──
    demand_rows = []
    rich_rows = []
    for i, (_, r) in enumerate(df_tmp.iterrows()):
        if is_dispatch[i]:
            demand_rows.append({
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "station_id": str(r["station_id"]),
                "orig_index": i,
            })
        if fb_all[i] >= rich_thresh and r["is_renting"] != 0:
            rich_rows.append({
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "station_id": str(r["station_id"]),
            })

    demand_pts = pd.DataFrame(demand_rows) if demand_rows else pd.DataFrame(columns=["latitude", "longitude", "station_id", "orig_index"])
    rich_pts = pd.DataFrame(rich_rows) if rich_rows else pd.DataFrame(columns=["latitude", "longitude", "station_id"])

    hour = int(time.gmtime().tm_hour)  # UTC 小时（简化处理）

    # 确保每辆车的 network_tag 匹配
    net_fleet = [v for v in fleet if v.network_tag == network]

    dispatched = greedy_dispatch(
        demand_pts=demand_pts,
        supply_pts=rich_pts,
        fleet=net_fleet,
        depots={network: depots},
        hour=hour,
        forecast_minutes=DISPATCH_WINDOW_MIN,
        drop_per_stop=DROP_PER_STOP,
    )

    # ── Step 5: 构造车辆轨迹（供前端画路径） ──
    vid_to_route: dict[int, list[dict]] = {}
    for oi, vid, t_used in dispatched:
        # oi 是 demand_pts 里的 orig_index，也就是 sp_df 的行号
        sid = demand_pts.iloc[demand_pts["orig_index"] == oi]["station_id"].values[0]
        lat = demand_pts.iloc[demand_pts["orig_index"] == oi]["latitude"].values[0]
        lon = demand_pts.iloc[demand_pts["orig_index"] == oi]["longitude"].values[0]
        vid_to_route.setdefault(int(vid), []).append({
            "station_id": str(sid),
            "latitude": float(lat),
            "longitude": float(lon),
            "type": "target",
        })

    routes = []
    for v in fleet:
        if v.network_tag != network:
            continue
        route_points = vid_to_route.get(v.vid, [])
        if route_points:
            # 起点 + 所有目标
            full_path = [{"latitude": v.lat, "longitude": v.lon, "type": "current"}] + route_points
            routes.append({
                "vid": v.vid,
                "latitude": v.lat,
                "longitude": v.lon,
                "load": v.load,
                "capacity": v.capacity,
                "busy_until_min": round(v.busy_until_min, 1),
                "path": full_path,
                "n_targets": len(route_points),
            })
        else:
            # 空闲车：只显示当前位置
            routes.append({
                "vid": v.vid,
                "latitude": v.lat,
                "longitude": v.lon,
                "load": v.load,
                "capacity": v.capacity,
                "busy_until_min": 0,
                "path": [],
                "n_targets": 0,
            })

    G_VEHICLE_ROUTES[network] = routes

    return {
        "n_dispatch_targets": int(is_dispatch.sum()),
        "n_vehicles_active": sum(1 for r in routes if r["n_targets"] > 0),
        "routes": routes,
    }


def cache_predictions(network: str, stations_out: list[dict],
                      plan_b_covered_sids: set[str] | None = None):
    """把当前快照的三方案预测 + free_bikes 存入历史缓存。

    额外存 plan_b 调度覆盖到的 station_id，用于对比时算"救回"。
    """
    G_HISTORY.setdefault(network, []).append({
        "ts": time.time(),
        "pred": {
            s["station_id"]: {
                "plan_base": s["plan_base"],
                "plan_a": s["plan_a"],
                "plan_b": s["plan_b"],
                "free_bikes_now": s["free_bikes"],
                "is_renting": s["is_renting"],
            }
            for s in stations_out
        },
        "plan_b_covered": set(plan_b_covered_sids) if plan_b_covered_sids else set(),
    })
    # 只保留最近 30 分钟（~15 条）
    now = time.time()
    G_HISTORY[network] = [h for h in G_HISTORY[network] if now - h["ts"] <= 1800]


def compare_past_vs_now(network: str, now_stations: list[dict]) -> dict:
    """精确对齐 10 分钟前的历史快照做对比。

    刷新间隔 2 分钟，理论上 10 分钟窗口内能精确命中一条。
    找 10min ±1min 范围内最接近的一条；找不到就返回 need_more_history=True 让前端提示等待。
    """
    now_ts = time.time()
    target_ts = now_ts - FORECAST_MIN * 60  # 精确 10 分钟前
    TOL_MIN = 1.0                          # 允许 ±1 分钟的对齐误差

    history = G_HISTORY.get(network, [])
    if not history:
        return {"ready": False, "reason": "no_history", "need_min": FORECAST_MIN}

    # 只挑 10min ± TOL 窗口内的历史快照
    candidates = [h for h in history
                  if abs(h["ts"] - target_ts) <= TOL_MIN * 60]
    if not candidates:
        # 估算还得等多久：当前最老的 history 的 ts + FORECAST_MIN - now_ts
        oldest_ts = min(h["ts"] for h in history)
        wait_sec = max(0, (oldest_ts + FORECAST_MIN * 60) - now_ts)
        return {"ready": False, "reason": "not_yet",
                "need_sec": int(wait_sec),
                "oldest_ts_ago_min": round((now_ts - oldest_ts) / 60, 1)}

    # 在候选里挑最准的一条
    best = min(candidates, key=lambda h: abs(h["ts"] - target_ts))
    actual_ts_ago_min = round((now_ts - best["ts"]) / 60.0, 1)

    past_pred = best["pred"]
    now_fb = {s["station_id"]: s["free_bikes"] for s in now_stations}
    now_rent = {s["station_id"]: s["is_renting"] for s in now_stations}

    common_sids = list(set(past_pred.keys()) & set(now_fb.keys()))
    open_sids = [s for s in common_sids
                 if past_pred[s]["is_renting"] != 0 and now_rent.get(s, 1) != 0]
    if len(open_sids) < 50:
        return {"ready": False, "reason": "low_overlap"}

    E = 1e-9
    past_covered: set[str] = best.get("plan_b_covered", set()) or set()

    def _calc_plan(plan_key: str, rescued_sids: set[str] | None = None) -> dict:
        tp = fn = tn = fp = 0
        rescued = 0
        for sid in open_sids:
            pred_empty = (past_pred[sid][plan_key] == "empty")
            actual_empty = now_fb[sid] <= 0 + E
            if pred_empty and actual_empty:
                tp += 1
            elif (not pred_empty) and actual_empty:
                if rescued_sids and sid in rescued_sids:
                    # 调度车覆盖到了 → 救回，不算扑空
                    tp += 1
                    rescued += 1
                else:
                    fn += 1
            elif (not pred_empty) and (not actual_empty):
                tn += 1
            elif pred_empty and (not actual_empty):
                fp += 1
        n_has = tn + fn
        fb_rate = fn / n_has if n_has > 0 else float("nan")
        coverage = n_has / len(open_sids)
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        out = {
            "n_total": len(open_sids),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "到站扑空率": round(fb_rate, 4) if not np.isnan(fb_rate) else None,
            "空站检出率": round(recall, 4) if not np.isnan(recall) else None,
            "有车建议覆盖率": round(coverage, 4),
            "漏报空站数": fn,
            "正确预警数": tp,
            "正确判有数": tn,
        }
        if rescued_sids is not None:
            out["调度救回数"] = rescued
        return out

    return {
        "ready": True,
        "predict_ts_ago_min": actual_ts_ago_min,
        "n_compared_stations": len(open_sids),
        "base": _calc_plan("plan_base"),
        "plan_a": _calc_plan("plan_a"),
        "plan_b": _calc_plan("plan_b", past_covered),
    }


# ──────────────────────────── API ────────────────────────────

@app.get("/")
def root():
    return RedirectResponse(url="/static/index.html")


@app.get("/api/cities")
def get_cities():
    return {
        "cities": [
            {"network_tag": "bicing", "cn": G_PARAMS.get("bicing", {}).get("city_cn", "巴塞"),
             "mh_planA": G_PARAMS.get("bicing", {}).get("mh_planA"),
             "mh_planB": G_PARAMS.get("bicing", {}).get("mh_planB"),
             "fleet_size": G_PARAMS.get("bicing", {}).get("fleet_size_planB"),
             "n_stations": G_PARAMS.get("bicing", {}).get("n_stations")},
            {"network_tag": "velib", "cn": G_PARAMS.get("velib", {}).get("city_cn", "巴黎"),
             "mh_planA": G_PARAMS.get("velib", {}).get("mh_planA"),
             "mh_planB": G_PARAMS.get("velib", {}).get("mh_planB"),
             "fleet_size": G_PARAMS.get("velib", {}).get("fleet_size_planB"),
             "n_stations": G_PARAMS.get("velib", {}).get("n_stations")},
        ]
    }


@app.get("/api/snapshot/{network}")
def get_snapshot(network: str):
    if network not in ("bicing", "velib"):
        return {"error": f"unsupported network: {network}"}

    live = read_live_snapshot(network)
    if live is None:
        return {"error": f"live snapshot not found for {network}. "
                         f"Run: python citybikes-live-integration/backend/live_snapshot.py all"}

    # 构建空间特征
    sp_df = compute_spatial_for_live(live, network)

    # 三方案推理
    stations_out = run_three_plans(sp_df, network)

    # 方案B：生成调度计划（车辆轨迹）
    dispatch = build_dispatch_plan(sp_df, network)

    # 统计
    n_total = len(stations_out)
    n_base_empty = sum(1 for s in stations_out if s["plan_base"] == "empty")
    n_a_empty = sum(1 for s in stations_out if s["plan_a"] == "empty")
    n_b_empty = sum(1 for s in stations_out if s["plan_b"] == "empty")

    # 调配后：被调度车覆盖到的站里，原本被预测为空的那些 → 调配后变成"有车"
    covered_sids: set[str] = set()
    for r in dispatch["routes"]:
        for pt in r["path"]:
            if pt.get("type") == "target":
                covered_sids.add(str(pt["station_id"]))
    n_b_empty_after = sum(
        1 for s in stations_out
        if s["plan_b"] == "empty" and str(s["station_id"]) not in covered_sids
    )
    n_b_rescued = n_b_empty - n_b_empty_after

    # ── 预测 vs 实际 对比 ──
    # 1) 缓存当前预测 + 方案B 调度覆盖
    cache_predictions(network, stations_out, covered_sids)
    # 2) 找 10min 前的预测 vs 现在实际
    comparison = compare_past_vs_now(network, stations_out)

    return {
        "network_tag": network,
        "generated_at": int(time.time()),
        "stations": stations_out,
        "stats": {
            "total": n_total,
            "base_empty": n_base_empty,
            "base_has": n_total - n_base_empty,
            "plan_a_empty": n_a_empty,
            "plan_a_has": n_total - n_a_empty,
            "plan_b_empty_before": n_b_empty,
            "plan_b_has_before": n_total - n_b_empty,
            "plan_b_empty_after": n_b_empty_after,
            "plan_b_has_after": n_total - n_b_empty_after,
            "plan_b_rescued": n_b_rescued,
            "plan_b_dispatch_targets": dispatch["n_dispatch_targets"],
            "plan_b_vehicles_active": dispatch["n_vehicles_active"],
        },
        "comparison_vs_10min_ago": comparison,
        "vehicles": dispatch["routes"],
        "depot": {
            "latitude": G_DEPOTS[network][0],
            "longitude": G_DEPOTS[network][1],
        },
    }


@app.get("/api/debug/history/{network}")
def debug_history(network: str):
    """返回 history 里的库存变化分布 — 用来诊断 fn=0 之类的问题。"""
    if network not in G_HISTORY:
        return {"error": f"no history for {network}"}

    history = G_HISTORY[network]
    now_ts = time.time()

    # 先调用一次最新快照（复用现有逻辑）
    live = read_live_snapshot(network)
    if live is None:
        return {"error": "no live snapshot", "n_history": len(history)}
    live_df = compute_spatial_for_live(live, network)
    now_fb = {s["station_id"]: s["free_bikes_now"] for _, s in live_df.iterrows()}

    # 对 history 每条，算 past_free_bikes vs now_free_bikes 的差
    records = []
    for h in history:
        past = h["pred"]
        past_fb = {sid: p["free_bikes_now"] for sid, p in past.items()}
        common = list(set(past_fb.keys()) & set(now_fb.keys()))
        common = [s for s in common
                  if past[s]["is_renting"] != 0
                  and str(live_df[live_df["station_id"] == s]["is_renting"].values[0] if len(live_df[live_df["station_id"] == s]) else 1) != "0"]

        deltas = [now_fb[s] - past_fb[s] for s in common]
        became_empty = sum(1 for s in common if past_fb[s] > 0 and now_fb[s] <= 0)
        became_has = sum(1 for s in common if past_fb[s] <= 0 and now_fb[s] > 0)

        records.append({
            "ts_ago_min": round((now_ts - h["ts"]) / 60.0, 1),
            "n_stations": len(common),
            "past_fb_mean": round(np.mean([past_fb[s] for s in common]), 1) if common else 0,
            "now_fb_mean": round(np.mean([now_fb[s] for s in common]), 1) if common else 0,
            "delta_mean": round(np.mean(deltas), 2) if deltas else 0,
            "delta_min": min(deltas) if deltas else 0,
            "delta_max": max(deltas) if deltas else 0,
            "became_empty": became_empty,
            "became_has": became_has,
        })

    return {
        "network": network,
        "n_history": len(history),
        "records": sorted(records, key=lambda r: r["ts_ago_min"]),
    }


@app.get("/api/refresh/{network}")
def refresh_snapshot(network: str):
    """手动触发重新读取实时快照并重算。"""
    import subprocess
    backend_dir = ROOT / "citybikes-live-integration" / "backend"
    try:
        result = subprocess.run(
            [sys.executable, str(backend_dir / "live_snapshot.py"), network],
            capture_output=True, text=True, timeout=30,
        )
        return {"ok": result.returncode == 0, "stdout": result.stdout, "stderr": result.stderr}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def main():
    load_all()
    # 挂载静态文件（前端页面如果在 web/static 里）
    static_dir = ROOT / "web" / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    import uvicorn
    main()
