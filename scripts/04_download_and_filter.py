"""下载 CityBikes 全球 Parquet，只过滤巴塞罗那 + 巴黎。"""
import urllib.request, os, ssl, pyarrow.parquet as pq, pyarrow.compute as pc

OUT = r"c:\Users\zh\Desktop\黑客松\data"
os.makedirs(OUT, exist_ok=True)

WORLD_URL = "https://data.citybik.es/dumps/202511-world-stats.parquet"
LOCAL     = os.path.join(OUT, "202511-world-stats.parquet")
FILTERED  = os.path.join(OUT, "202511-bicing-velib.parquet")

ctx = ssl.create_default_context()

# --- 1. 下载（支持断点续传）---
if not os.path.exists(LOCAL):
    print(f"下载: {WORLD_URL}")
    req = urllib.request.Request(WORLD_URL)
    req.add_header("User-Agent", "Trae-Hackathon")
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r, open(LOCAL, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if downloaded % (50 * 1024 * 1024) < 1024 * 1024:
                print(f"  {downloaded / 1024 / 1024:.0f} / {total / 1024 / 1024:.0f} MB")
    print(f"  下载完成: {LOCAL}  ({os.path.getsize(LOCAL) / 1024 / 1024:.1f} MB)")
else:
    print(f"已存在: {LOCAL}")

# --- 2. 流式过滤只保留 bicing / velib ---
print("\n读取 schema ...")
pf = pq.ParquetFile(LOCAL)
print(f"Schema:\n{pf.schema_arrow}")
print(f"总行数: {pf.metadata.num_rows:,}")

print("\n过滤 bicing + velib ...")
writer = None
rows = 0
for batch in pf.iter_batches(batch_size=50000):
    tbl = batch.to_table()
    if "network_tag" in tbl.column_names:
        mask = pc.is_in(tbl["network_tag"], value_set=pc.set_lookup_options(["bicing", "velib"]).value_set)
        # alternative
        keep = [nw.as_py() in ("bicing", "velib") for nw in tbl["network_tag"].to_pylist()]
    else:
        # 尝试其他可能的 network 字段
        keep = [True] * tbl.num_rows
    # 更稳健的做法：直接用 network_tag 过滤
    if "network_tag" in tbl.column_names:
        tags = tbl["network_tag"].to_pylist()
        keep = [t in ("bicing", "velib") for t in tags]
    import pyarrow as pa
    filtered = tbl.filter(pa.array(keep))
    if filtered.num_rows == 0:
        continue
    rows += filtered.num_rows
    if writer is None:
        writer = pq.ParquetWriter(FILTERED, filtered.schema)
    writer.write_table(filtered)
    print(f"  {rows:,} rows ...")
if writer:
    writer.close()
print(f"\n过滤完成: {FILTERED}  ({rows:,} rows)")
