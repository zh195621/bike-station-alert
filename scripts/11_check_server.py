"""用 aria2c / curl -C - 多线程下载 CityBikes Parquet，对比纯 Python 速度。"""
import urllib.request, ssl

ctx = ssl.create_default_context()
url = "https://data.citybik.es/dumps/202511-world-stats.parquet"

# 1) 先测服务器对 HEAD 的响应，看文件大小和 Accept-Ranges
req = urllib.request.Request(url, method="HEAD")
req.add_header("User-Agent", "Trae")
with urllib.request.urlopen(req, context=ctx, timeout=15) as r:
    print(f"status: {r.status}")
    print(f"content-length: {r.headers.get('Content-Length')}")
    print(f"accept-ranges: {r.headers.get('Accept-Ranges')}")
    print(f"content-type: {r.headers.get('Content-Type')}")
    for h in r.headers.items():
        if 'encod' in h[0].lower() or 'range' in h[0].lower() or 'chunk' in h[0].lower():
            print(f"  header: {h[0]}: {h[1]}")
