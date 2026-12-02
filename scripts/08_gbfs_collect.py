"""GBFS 实时站点状态采集器 —— 两城并行，每 interval 秒存一份快照。

用法：
    python scripts/08_gbfs_collect.py          # 跑默认 60 分钟
    python scripts/08_gbfs_collect.py --hours 4 # 跑 4 小时
    python scripts/08_gbfs_collect.py --once    # 只采一次，用于测试

输出：data/gbfs/{city}/{YYYYMMDD_HHMMSS}.json  每城一份快照
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# GBFS 端点（从 CityBikes v2 API 查到的 gbfs_href）
GBFS_FEEDS = {
    "barcelona": None,   # Bicing 没 gbfs_href，但可用 CityBikes v2 实时
    "paris": "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole/gbfs.json",
}

# 巴塞罗那 Bicing：用 CityBikes v2 实时接口（免费，直接有 free_bikes）
CITYBIKES_V2 = {
    "barcelona": "https://api.citybik.es/v2/networks/bicing",
    "paris":     "https://api.citybik.es/v2/networks/velib",
}

OUT = Path(r"c:\Users\zh\Desktop\黑客松\data\gbfs")


def fetch_citybikes(city: str, url: str, ctx: ssl.SSLContext) -> list[dict]:
    """从 CityBikes v2 拉当前站点状态，转为标准格式。"""
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "Trae-GBFS-Collector/1.0")
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        payload = json.loads(r.read())
    network = payload["network"]
    ts_now = datetime.now(timezone.utc).isoformat()
    stations = []
    for s in network.get("stations", []):
        extra = s.get("extra", {}) or {}
        stations.append({
            "station_id":    s.get("id"),
            "name":          s.get("name", ""),
            "lat":           s.get("latitude"),
            "lon":           s.get("longitude"),
            "free_bikes":    int(s.get("free_bikes", 0) or 0),
            "empty_slots":   int(s.get("empty_slots", 0) or 0),
            "timestamp":     ts_now,
            "online":        extra.get("online", True),
        })
    return stations


def collect_once(ctx: ssl.SSLContext) -> dict[str, int]:
    """采一轮，返回 {city: 站点数}。"""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    result = {}
    for city, url in CITYBIKES_V2.items():
        try:
            stations = fetch_citybikes(city, url, ctx)
            out_dir = OUT / city
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{stamp}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(stations, f, ensure_ascii=False)
            result[city] = len(stations)
        except Exception as e:
            result[city] = -1
            print(f"  ⚠️ {city} 采集失败: {e}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=int, default=30, help="采样间隔（秒）")
    p.add_argument("--hours",    type=float, default=1.0, help="总时长（小时）")
    p.add_argument("--once",     action="store_true", help="只采一次")
    args = p.parse_args()

    ctx = ssl.create_default_context()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.once:
        r = collect_once(ctx)
        print(f"一次性采集完成: {r}")
        return

    total = int(args.hours * 3600 / args.interval)
    print(f"开始采集: {args.interval}s/次 × {total} 次 = {args.hours}h")
    print(f"输出目录: {OUT}")
    print("Ctrl+C 停止\n")

    ok = 0
    fail = 0
    try:
        for i in range(1, total + 1):
            t0 = time.time()
            r = collect_once(ctx)
            cities_ok = [f"{c}={n}" for c, n in r.items() if n > 0]
            cities_er = [c for c, n in r.items() if n <= 0]
            if cities_er:
                fail += 1
            else:
                ok += 1
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(f"[{ts}] #{i}/{total}  OK {ok}  FAIL {fail}  |  {' '.join(cities_ok)}")

            elapsed = time.time() - t0
            sleep_for = max(0, args.interval - elapsed)
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        print(f"\n停止. 成功 {ok} 次, 失败 {fail} 次")


if __name__ == "__main__":
    main()
