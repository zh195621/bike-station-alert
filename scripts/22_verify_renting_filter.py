"""验证：邻站计算是否排除了 is_renting=0 的站。"""
import sys, time
sys.path.insert(0, r"c:\Users\zh\Desktop\黑客松")
import pandas as pd, numpy as np
from sklearn.neighbors import BallTree
from algo.history import load_citybikes_parquet, build_labels

DATA = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-2026-10-with-rental-status.parquet"
STATIONS = r"c:\Users\zh\Desktop\黑客松\data\bicing-velib-stations-2026-10(1).parquet"

# 1) 原始数据里找"free_bikes > 0 但 is_renting=0"的站
raw = pd.read_parquet(DATA)
weird = raw[(raw.free_bikes > 0) & (raw.is_renting == 0)]
print(f"原始 is_renting=0 且 free_bikes>0: {len(weird):,} 条")
weird_stations = weird["station_id"].unique().tolist()
print(f"涉及站点数: {len(weird_stations)}")

# 2) 加载（过滤 is_renting=0）
df = load_citybikes_parquet(DATA)
stations = pd.read_parquet(STATIONS)

# 3) 构建邻站
neighbors = {}
for net, g in stations.groupby("network_tag"):
    coords = np.radians(g[["latitude", "longitude"]].values)
    tree = BallTree(coords, metric="haversine")
    idx, _ = tree.query_radius(coords, r=0.5/6371.0, return_distance=True)
    sid_list = g["station_id"].tolist()
    nb = {}
    for i, sids_arr in enumerate(idx):
        nb[sid_list[i]] = [sid_list[j] for j in sids_arr if j != i]
    neighbors[net] = nb

# 4) 看这些 weird_stations 有没有在 df 里
in_df = df[df["station_id"].isin(weird_stations)]
print(f"\nweird_stations 在过滤后 df 里: {len(in_df):,} 行（全是 is_renting=1 的时刻）")

# 5) 这些站作为邻居出现时，我们的 pivot 里有没有排除
labels = build_labels(df[df.network_tag == "velib"])
nb_velib = neighbors["velib"]

# 找一个有 weird 邻居的 velib 站
for sid in list(nb_velib.keys())[:100]:
    nbrs = nb_velib[sid]
    weird_nbrs = [n for n in nbrs if n in weird_stations]
    if weird_nbrs:
        print(f"\n示例站 {sid} 的邻居含 weird 站: {weird_nbrs}")
        sub = labels[labels.station_id == sid].sort_values("ts")
        print(f"  该站 free_bikes_now 范围: {sub.free_bikes_now.min()} ~ {sub.free_bikes_now.max()}")
        print(f"  标签数: {len(sub):,}")
        
        # pivot 检查：weird 站在 wide 里是不是全 NaN
        wide = labels.pivot(index="ts", columns="station_id", values="free_bikes_now")
        for wn in weird_nbrs:
            if wn in wide.columns:
                nan_count = wide[wn].isna().sum()
                total = len(wide)
                print(f"  weird 邻居 {wn}: pivot 后 NaN={nan_count}/{total} ({nan_count/total:.1%})")
        break
