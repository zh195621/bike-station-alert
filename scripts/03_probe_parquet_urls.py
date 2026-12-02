"""探测 CityBikes 单城历史数据的精确 URL 模式。"""
import urllib.request, ssl

ctx = ssl.create_default_context()

candidates = [
    "https://data.citybik.es/by-network/202511-bicing-stats.parquet",
    "https://data.citybik.es/by-network/bicing/202511-bicing-stats.parquet",
    "https://data.citybik.es/202511-bicing-stats.parquet",
    "https://data.citybik.es/dumps/by-network/202511-bicing-stats.parquet",
]

for url in candidates:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
            size = r.headers.get("Content-Length", "?")
            print(f"OK   {url}  ({size} bytes)")
    except urllib.error.HTTPError as e:
        print(f"{e.code} {url}")
    except Exception as e:
        print(f"ERR  {url}: {e}")
