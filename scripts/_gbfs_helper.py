"""helper: 暴露 load_gbfs_snapshots 给 pipeline 脚本 import 用。"""
import json
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "gbfs"


def load_gbfs_snapshots(data_dir=DATA):
    rows = []
    for city_dir in data_dir.iterdir():
        if not city_dir.is_dir():
            continue
        net_tag = {"barcelona": "bicing", "paris": "velib"}.get(city_dir.name, city_dir.name)
        for snap in sorted(city_dir.glob("*.json")):
            with open(snap, "r", encoding="utf-8") as f:
                stations = json.load(f)
            for s in stations:
                rows.append({
                    "station_id": s["station_id"],
                    "network_tag": net_tag,
                    "ts": s["timestamp"],
                    "free_bikes": s["free_bikes"],
                })
    df = pd.DataFrame(rows)
    if len(df):
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        print(f"[gbfs] {len(df):,} 行, {df.station_id.nunique()} 站, "
              f"{df.ts.min()} ~ {df.ts.max()}")
    return df
