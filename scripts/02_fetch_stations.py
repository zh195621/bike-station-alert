"""Step 2: 拉两城站点快照，看字段结构并各存一份样例。"""
import urllib.request, json, ssl, os, datetime

ctx = ssl.create_default_context()
OUT = r"c:\Users\zh\Desktop\黑客松\data"
os.makedirs(OUT, exist_ok=True)

NETWORKS = [
    ("bicing",     "barcelona"),
    ("velib",      "paris"),
]

for net_id, city in NETWORKS:
    url = f"https://api.citybik.es/v2/networks/{net_id}"
    print(f"\n=== 拉取 {city} ({net_id}) ===")
    with urllib.request.urlopen(url, context=ctx, timeout=120) as r:
        payload = json.loads(r.read())

    network = payload["network"]
    stations = network.get("stations", [])
    print(f"  站点数: {len(stations)}")

    # 存原始 JSON
    ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    fname = os.path.join(OUT, f"{city}_{ts}.json")
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"  已存: {fname}")

    if not stations:
        print("  ⚠️ 没站点，跳过字段检查")
        continue

    # 打印前 3 个站点的字段结构
    print(f"\n  字段结构 (前 3 个站点):")
    for s in stations[:3]:
        print("  ---")
        for k, v in s.items():
            if isinstance(v, (list, dict)):
                print(f"    {k}: {json.dumps(v, ensure_ascii=False)}")
            else:
                print(f"    {k}: {v}")

    # 快速可用性统计
    has_bikes = sum(1 for s in stations if s.get("free_bikes", 0) > 0)
    print(f"\n  有车站点: {has_bikes}/{len(stations)} ({has_bikes/len(stations)*100:.1f}%)")
