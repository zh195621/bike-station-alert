"""找所有在 Paris 或 Île-de-France 的 network。"""
import urllib.request, json, ssl

ctx = ssl.create_default_context()
with urllib.request.urlopen("https://api.citybik.es/v2/networks", context=ctx, timeout=60) as r:
    data = json.loads(r.read())

for nw in data["networks"]:
    loc = nw.get("location", {})
    city = loc.get("city", "")
    country = loc.get("country", "")
    name = nw.get("name", "")
    if country != "FR":
        continue
    blob = f"{city} {name} {nw.get('id', '')}".lower()
    if "paris" in blob or "velib" in blob or "metropole" in blob:
        print(f"id={nw['id']:30s} name={name:40s} city={city:25s} gbfs={nw.get('gbfs_href')}")
