"""探测 CityBikes 单城 Parquet URL —— 更宽松版本。"""
import urllib.request, ssl

ctx = ssl.create_default_context()

BASE = "https://data.citybik.es"
NETS = ["bicing", "velib"]
MONTHS = ["202511", "202510", "202512"]

patterns = []
for m in MONTHS:
    for n in NETS:
        # by-network 平铺
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{m}-{n}.parquet")
        patterns.append(f"{BASE}/by-network/{m}_{n}_stats.parquet")
        # by-network 子目录
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}.parquet")
        # dumps 下也可能
        patterns.append(f"{BASE}/dumps/by-network/{n}/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/dumps/by-network/{m}-{n}-stats.parquet")
        # 直接在根
        patterns.append(f"{BASE}/{m}-{n}-stats.parquet")

# velib 可能叫别的名
for m in MONTHS:
    for n in ["velib-metropole", "velib_metropole", "velibmetro", "velib-metropole-opendata"]:
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}-stats.parquet")

# bicing 别名
for m in MONTHS:
    for n in ["barcelona", "barcelona-bicing"]:
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}-stats.parquet")

print(f"试 {len(patterns)} 个 URL ...\n")

# 统计
found = []
status_counts = {}

for url in patterns:
    # 先用 HEAD
    req = urllib.request.Request(url, method="HEAD")
    req.add_header("User-Agent", "Mozilla/5.0 (Trae-Probe)")
    req.add_header("Accept", "*/*")
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
            size = r.headers.get("Content-Length", "?")
            print(f"✅ {r.status}  {url}  ({size} bytes)")
            found.append(url)
    except urllib.error.HTTPError as e:
        s = e.code
        status_counts[s] = status_counts.get(s, 0) + 1
        if s != 404:
            print(f"{'🔒' if s==403 else '❓'} {s}  {url}")
    except Exception as e:
        status_counts["ERR"] = status_counts.get("ERR", 0) + 1
        print(f"❌   ERR  {url}: {type(e).__name__}")

print(f"\n=== 结果 ===")
print(f"总 URL:   {len(patterns)}")
print(f"命中:     {len(found)}")
for s, c in sorted(status_counts.items()):
    print(f"  {s}: {c}")
if found:
    print(f"\n命中的 URL:")
    for f in found:
        print(f"  {f}")
