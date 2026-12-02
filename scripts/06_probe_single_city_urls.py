"""用多种模式探测 CityBikes 单城历史 Parquet 的真实 URL。"""
import urllib.request, ssl

ctx = ssl.create_default_context()

# 从 data.citybik.es/ 首页看到的：global dumps 在 dumps/ 下，文件是
#   {YYYYMM}-world-stats.parquet
# 同时首页列出 by-network/ 子目录，说明单城文件在 by-network/ 下
# 但 nginx 没给目录列表，只能暴力枚举

BASE = "https://data.citybik.es"
NETS = ["bicing", "velib"]
MONTHS = ["202511", "202510"]

# 从首页文件名推断：{year}{month}-{network}-stats.{format}
# 但不确定 network 用的是什么（bicing? velib?）
patterns = []

# 模式 1: by-network 直接平铺，文件名含 network
for m in MONTHS:
    for n in NETS:
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{m}-{n}.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}.parquet")

# 模式 2: dumps 下也可能有单城
for m in MONTHS:
    for n in NETS:
        patterns.append(f"{BASE}/dumps/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/dumps/{m}-{n}.parquet")
        patterns.append(f"{BASE}/dumps/by-network/{m}-{n}-stats.parquet")

# 模式 3: 把 velib 换成 velib-metropole（Vélib' Métropole 全称）
for m in MONTHS:
    for n in ["velib-metropole", "velib_metropole", "velibmetro"]:
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/by-network/{n}/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/dumps/{m}-{n}-stats.parquet")

# 模式 4: 把 bicing 换成其他可能名
for m in MONTHS:
    for n in ["barcelona-bicing", "barcelona", "bicing-barcelona"]:
        patterns.append(f"{BASE}/by-network/{m}-{n}-stats.parquet")
        patterns.append(f"{BASE}/dumps/{m}-{n}-stats.parquet")

print(f"总共要试 {len(patterns)} 个 URL...\n")

for i, url in enumerate(patterns, 1):
    req = urllib.request.Request(url, method="HEAD")
    req.add_header("User-Agent", "Trae-Probe")
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as r:
            size = r.headers.get("Content-Length", "?")
            print(f"✅ [{i:02d}] {url}")
            print(f"       size={size} bytes  status={r.status}")
    except urllib.error.HTTPError as e:
        if e.code == 403:
            print(f"🔒 [{i:02d}] 403 {url}")
        # 404 太多，只打印 200/403/其他非404
        elif e.code != 404:
            print(f"❓ [{i:02d}] {e.code} {url}")
    except Exception as e:
        print(f"❌ [{i:02d}] ERR {url}: {e}")
