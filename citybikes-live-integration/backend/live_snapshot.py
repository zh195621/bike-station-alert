import argparse
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

from import_citybikes import rental_status
from inventory_at import inventory_status, utc_timestamp


NETWORKS = ("bicing", "velib", "valenbisi", "bicikelj")
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "live"
REFRESH_SECONDS = 120
MAX_OBSERVATION_AGE = timedelta(minutes=5)


def observation_time(value):
    if not isinstance(value, str):
        return None
    # CityBikes v2 can attach both the UTC offset and a trailing Z.
    if value.endswith("+00:00Z"):
        value = value[:-1]
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return timestamp if timestamp.utcoffset() is not None else None


def normalize_station(station, network, fetched_at):
    observed_at = observation_time(station.get("timestamp"))
    extra = station.get("extra") or {}
    renting = rental_status(extra)
    reported_bikes = station.get("free_bikes")
    if type(reported_bikes) is not int or reported_bikes < 0:
        reported_bikes = None
    returning = extra.get("returning", extra.get("is_returning"))
    fresh = observed_at is not None and timedelta(0) <= fetched_at - observed_at <= MAX_OBSERVATION_AGE
    available_bikes = reported_bikes if fresh and renting is True else None
    status = inventory_status(available_bikes, renting) if fresh else "unknown"
    return {
        "station_id": station["id"],
        "network_tag": network,
        "latitude": station["latitude"],
        "longitude": station["longitude"],
        "ts": utc_timestamp(fetched_at),
        "observed_at": utc_timestamp(observed_at) if observed_at else None,
        "operator_timestamp_raw": extra.get("last_updated"),
        "free_bikes": reported_bikes,
        "available_bikes": available_bikes,
        "is_renting": None if renting is None else int(renting),
        "is_returning": int(returning) if returning in (0, 1) else None,
        "status": status,
    }


def fetch_snapshot(network):
    request = Request(
        f"https://api.citybik.es/v2/networks/{network}",
        headers={"User-Agent": "WFEO-bike-dispatch-demo/1.0", "Accept": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        payload = json.load(response)["network"]
    stations = payload["stations"]
    if payload["id"] != network or not stations:
        raise ValueError("CityBikes returned an empty or mismatched network")
    fetched_at = datetime.now(timezone.utc)
    return [normalize_station(station, network, fetched_at) for station in stations]


def save_snapshot(network, rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{network}.json"
    file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=OUTPUT_DIR, suffix=".tmp", delete=False
    )
    temporary = Path(file.name)
    try:
        with file:
            json.dump(rows, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def refresh(networks):
    succeeded = True
    for network in networks:
        try:
            rows = fetch_snapshot(network)
            path = save_snapshot(network, rows)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{network}: refresh failed: {error}", file=sys.stderr, flush=True)
            succeeded = False
        else:
            usable = sum(row["status"] in ("available", "empty") for row in rows)
            print(f"{network}: {len(rows)} stations, {usable} with usable inventory, {path}", flush=True)
    return succeeded


def main():
    parser = argparse.ArgumentParser(description="Fetch current CityBikes station snapshots")
    parser.add_argument("network", choices=("all", *NETWORKS), nargs="?", default="all")
    parser.add_argument("--watch", action="store_true", help="Refresh every two minutes until stopped")
    args = parser.parse_args()
    networks = NETWORKS if args.network == "all" else (args.network,)
    if not args.watch:
        return 0 if refresh(networks) else 1
    try:
        while True:
            refresh(networks)
            sleep(REFRESH_SECONDS)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
