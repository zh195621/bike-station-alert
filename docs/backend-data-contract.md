# 算法侧 ← 后端 数据接口约定

> 给后端队友看的：算法要啥数据、啥格式、最少字段。

## 我要什么

**两城完整历史时间序列**：巴塞罗那 (bicing) + 巴黎 (velib)，每城至少一周。

## 给我什么格式（按优先顺序）

1. **Parquet 文件**（最优，省空间、读得快）
2. **CSV**（也行）
3. DuckDB/SQLite 数据库文件（我自己写 SQL 查）
4. **FastAPI 接口**（我最后才用，慢）

## 最少需要哪些列

| 列名 | 类型 | 说明 |
|---|---|---|
| `station_id` | string | 站点唯一 ID（和 CityBikes 一致） |
| `network_tag` | string | `"bicing"` 或 `"velib"` |
| `ts` | datetime | UTC 时间戳，带时区 |
| `free_bikes` | int | 当前可借数量 |

**可选但有用**：`empty_slots`, `total_slots`, `online/renting/returning` 状态位。

## 时间粒度

- **原始快照直接给我就行**（CityBikes v2 每 30s 一次，不用重采样）
- 如果你已经洗成了 1min/5min 网格，也可以
- **不要只给某一个时刻的快照**，我要连续时间序列

## 文件名建议

```
bicing_history.parquet          # 或 csv
velib_history.parquet
```

或者合并成一个：
```
bike_stations_history.parquet   # 带 network_tag 列区分两城
```

## 给我之后我怎么用

算法代码里已经写好了 `load_citybikes_parquet()`：

```python
from algo.history import load_citybikes_parquet, build_labels

df = load_citybikes_parquet("bike_stations_history.parquet")
# 然后直接 build_labels → 跑模型 → 评估
```

你文件放到 `data/` 目录下，我一条命令就能跑全流程：
```bash
python -m algo.run --parquet data/bike_stations_history.parquet
```

## 字段对齐（重要！）

如果 CityBikes 历史 Parquet 用的是旧列名（比如 `entity_id` 而不是 `station_id`），**告诉我**——我在 `load_citybikes_parquet()` 里有自动重命名逻辑，但遇到新列名要加一条映射。

## 不要给我

- ❌ 经过聚合的汇总表（按站点汇总成平均库存啥的——我要原始快照）
- ❌ 不带时间戳的站点静态信息（名字、坐标、容量——除非你能和 station_id 连起来）
- ❌ 超过一个月的（200MB 以内就行，太大我自己过滤）
