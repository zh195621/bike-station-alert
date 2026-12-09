import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from init_db import initialize_schema
from inventory_at import utc_timestamp


DEFAULT_REAL_DB = Path(__file__).resolve().parent / "data" / "real_bikes.db"
REQUIRED_COLUMNS = {"tag", "id", "name", "latitude", "longitude", "bikes", "timestamp"}
BATCH_SIZE = 5000
NETWORK_GAP_THRESHOLD = timedelta(minutes=15)


def rental_status(extra):
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except json.JSONDecodeError:
            extra = None
    if not isinstance(extra, dict):
        return None
    flags = {flag: str(extra.get(flag)).lower() for flag in ("online", "is_installed", "is_renting", "renting")}
    if any(value in ("0", "false") for value in flags.values()):
        return False
    if any(flags[flag] in ("1", "true") for flag in ("is_renting", "renting", "online")):
        return True
    return None


def read_archive(source, archive, network):
    path = str(archive.resolve())
    columns = {
        row[0] for row in source.execute("DESCRIBE SELECT * FROM read_parquet(?)", (path,)).fetchall()
    }
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise ValueError(f"Missing archive columns: {', '.join(sorted(missing))}")
    extra = "extra" if "extra" in columns else "NULL"
    return source.execute(
        f"""
        SELECT CAST(id AS VARCHAR), CAST(name AS VARCHAR),
               TRY_CAST(latitude AS DOUBLE), TRY_CAST(longitude AS DOUBLE),
               bikes, timestamp, {extra}
        FROM read_parquet(?)
        WHERE tag = ?
        """,
        (path, network),
    )


def import_archive(db, rows, args):
    existing_city = db.execute(
        "SELECT timezone FROM cities WHERE city_id = ?", (args.city_id,)
    ).fetchone()
    if existing_city and existing_city[0] != args.timezone:
        raise ValueError("This city ID already has a different time zone.")
    if db.execute(
        "SELECT 1 FROM stations WHERE network_id = ? AND city_id <> ? LIMIT 1",
        (args.network, args.city_id),
    ).fetchone():
        raise ValueError("This network is already linked to another city.")

    db.execute(
        """
        INSERT INTO cities (city_id, name, timezone) VALUES (?, ?, ?)
        ON CONFLICT (city_id) DO NOTHING
        """,
        (args.city_id, args.city_name, args.timezone),
    )
    stations_seen = set()
    observation_times = set()
    inserted = valid = skipped = 0
    while batch := rows.fetchmany(BATCH_SIZE):
        observations = []
        for station_id, name, lat, lon, bikes, timestamp, extra in batch:
            if (
                not station_id or lat is None or lon is None
                or not -90 <= lat <= 90 or not -180 <= lon <= 180
                or not isinstance(timestamp, datetime)
            ):
                skipped += 1
                continue

            # CityBikes exports its UTC observations as a timezone-naive TIMESTAMP.
            observed_at = utc_timestamp(
                timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)
            )
            if station_id not in stations_seen:
                db.execute(
                    """
                    INSERT INTO stations (network_id, station_id, city_id, name, latitude, longitude)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (network_id, station_id) DO NOTHING
                    """,
                    (args.network, station_id, args.city_id, name or station_id, lat, lon),
                )
                stations_seen.add(station_id)
            reported = bikes if type(bikes) is int and bikes >= 0 else None
            is_renting = rental_status(extra)
            available = None if is_renting is False else reported
            observations.append((args.network, station_id, observed_at, available, reported, is_renting))
            observation_times.add(observed_at)

        inserted += db.executemany(
            """
            INSERT INTO inventory (network_id, station_id, observed_at, available_bikes, reported_bikes, is_renting)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (network_id, station_id, observed_at) DO UPDATE SET
                available_bikes = excluded.available_bikes,
                reported_bikes = excluded.reported_bikes,
                is_renting = excluded.is_renting
            WHERE inventory.available_bikes IS NOT excluded.available_bikes
                OR inventory.reported_bikes IS NOT excluded.reported_bikes
                OR inventory.is_renting IS NOT excluded.is_renting
            """,
            observations,
        ).rowcount
        valid += len(observations)

    if not valid:
        raise ValueError(f"No valid observations found for network {args.network!r}.")
    times = sorted(observation_times)
    start_at, end_at = times[0], times[-1]
    archive_key = (args.network, args.archive.name, start_at, end_at)
    db.execute(
        """
        INSERT INTO archive_windows (network_id, source_file, start_at, end_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT DO NOTHING
        """,
        archive_key,
    )
    db.execute(
        """
        DELETE FROM archive_gaps
        WHERE network_id = ? AND source_file = ? AND archive_start_at = ? AND archive_end_at = ?
        """,
        archive_key,
    )
    gaps = [
        (*archive_key, previous_at, next_at)
        for previous_at, next_at in zip(times, times[1:])
        if datetime.fromisoformat(next_at) - datetime.fromisoformat(previous_at) > NETWORK_GAP_THRESHOLD
    ]
    db.executemany(
        """
        INSERT INTO archive_gaps (network_id, source_file, archive_start_at, archive_end_at, previous_at, next_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        gaps,
    )
    return len(stations_seen), inserted, valid - inserted, skipped, start_at, end_at, len(gaps)


def main():
    parser = argparse.ArgumentParser(description="Import a CityBikes Parquet archive into SQLite.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--network", required=True, help="CityBikes network tag, e.g. bicing")
    parser.add_argument("--city-id", required=True, help="City key, e.g. barcelona")
    parser.add_argument("--city-name", required=True)
    parser.add_argument("--timezone", required=True, help="City time zone, e.g. Europe/Madrid")
    parser.add_argument("--db", type=Path, default=DEFAULT_REAL_DB, help="Destination SQLite database")
    args = parser.parse_args()

    if not args.archive.is_file():
        parser.error(f"Archive file not found: {args.archive}")
    if args.archive.resolve() == args.db.resolve():
        parser.error("The archive and destination database must be different files.")

    try:
        import duckdb
    except ImportError:
        parser.exit(1, "Install the import dependency from backend/requirements.txt first.\n")

    try:
        with duckdb.connect() as source:
            rows = read_archive(source, args.archive, args.network)
            args.db.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(args.db)) as db:
                db.execute("PRAGMA foreign_keys = ON")
                with db:
                    initialize_schema(db)
                    stations, changed, unchanged, skipped, start_at, end_at, gaps = import_archive(db, rows, args)
    except (OSError, ValueError, sqlite3.Error, duckdb.Error) as error:
        parser.exit(1, f"Import failed: {error}\n")

    print(f"Database: {args.db.resolve()}")
    print(f"Network: {args.network} | stations: {stations:,} | inserted or updated observations: {changed:,}")
    print(f"Unchanged observations: {unchanged:,} | invalid rows skipped: {skipped:,}")
    print(f"Archive observed range: {start_at} to {end_at} | network gaps over 15 minutes: {gaps:,}")


if __name__ == "__main__":
    main()
