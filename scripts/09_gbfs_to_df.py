"""把 GBFS JSON 快照拼成 pandas DataFrame，直接喂给 algo 流水线。

用法：
    python scripts/09_gbfs_to_df.py                  # 自动扫描 data/gbfs/ 下所有文件
    python -c "import algo.run; algo.run.main()"     # 然后直接跑算法

核心：CityBikes v2 返回的字段和 algo.history.build_labels 要求的字段几乎对上，
    只需要补一下 ts 列就行。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"c:\Users\zh\Desktop\黑客松")
DATA = ROOT / "data" / "gbfs"


def load_gbfs_snapshots(data_dir: Path = DATA) -> pd.DataFrame:
    """读 data/gbfs/{city}/*.json，拼成 long-format DataFrame。

    输出列（和 algo.history 对齐）：
        station_id | network_tag | ts | free_bikes
    """
    rows = []
    for city_dir in data_dir.iterdir():
        if not city_dir.is_dir():
            continue
        # city → network_tag 映射
        net_map = {"barcelona": "bicing", "paris": "velib"}
        net_tag = net_map.get(city_dir.name, city_dir.name)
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
        print(f"[gbfs_to_df] {len(df):,} 行, {df.station_id.nunique()} 站, "
              f"时间范围: {df.ts.min()} ~ {df.ts.max()}")
        print(f"  network_tag 分布:\n{df.network_tag.value_counts()}")
    return df


if __name__ == "__main__":
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

    df = load_gbfs_snapshots()
    if len(df) == 0:
        print("没有快照，先跑 08_gbfs_collect.py")
        exit(1)

    # 测试：直接构造标签
    from algo.history import build_labels
    labels = build_labels(df, forecast_minutes=10, grid_minutes=1, max_gap_minutes=20)
    if len(labels) > 0:
        print(f"\n标签样本数: {len(labels):,}")
        print(labels.head())
    else:
        print("\n⚠️ 标签为空（时间不够，继续采）")
