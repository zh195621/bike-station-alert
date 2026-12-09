import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


from init_db import DEFAULT_DB

INVENTORY_AT = """
SELECT
    s.city_id, s.network_id, s.station_id, s.name, s.latitude, s.longitude,
    i.observed_at, i.available_bikes, {reported_bikes} AS reported_bikes, {is_renting} AS is_renting
FROM stations AS s
LEFT JOIN inventory AS i
    ON i.network_id = s.network_id
    AND i.station_id = s.station_id
    AND i.observed_at = (
        SELECT MAX(r.observed_at)
        FROM inventory AS r
        WHERE r.network_id = s.network_id
            AND r.station_id = s.station_id
            AND r.observed_at <= :at
            AND (:window_start IS NULL OR r.observed_at >= :window_start)
    )
WHERE s.network_id = :network_id
"""


def utc_timestamp(timestamp):
    utc = timestamp.astimezone(timezone.utc)
    return utc.isoformat(timespec="microseconds").removesuffix("+00:00") + "Z"


def query_time(value):
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.utcoffset() is None:
            raise ValueError("time zone required")
        return utc_timestamp(timestamp)
    except (ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError(
            "Use a timestamp with a time zone, e.g. 2024-11-01T08:10:00+01:00"
        ) from error


def inventory_query(db, network_id, at):
    window_start = None
    tables = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('archive_windows', 'archive_gaps')"
    )}
    if "archive_gaps" in tables:
        window_count, window_start = db.execute(
            """
            WITH coverage AS (
                SELECT w.start_at, w.end_at,
                       MAX(g.next_at) FILTER (WHERE g.next_at <= :at) AS restart_at,
                       COUNT(*) FILTER (WHERE g.previous_at < :at AND :at < g.next_at) AS in_gap
                FROM archive_windows AS w
                LEFT JOIN archive_gaps AS g
                    ON (g.network_id, g.source_file, g.archive_start_at, g.archive_end_at)
                     = (w.network_id, w.source_file, w.start_at, w.end_at)
                WHERE w.network_id = :network_id
                GROUP BY w.source_file, w.start_at, w.end_at
            )
            SELECT COUNT(*), MIN(COALESCE(restart_at, start_at))
                FILTER (WHERE :at BETWEEN start_at AND end_at AND in_gap = 0)
            FROM coverage
            """,
            {"at": at, "network_id": network_id},
        ).fetchone()
    elif "archive_windows" in tables:
        window_count, window_start = db.execute(
            """
            SELECT COUNT(*), MIN(CASE WHEN ? BETWEEN start_at AND end_at THEN start_at END)
            FROM archive_windows
            WHERE network_id = ?
            """,
            (at, network_id),
        ).fetchone()
    else:
        window_count = 0
    if window_count and window_start is None:
        at = None

    columns = {row[1] for row in db.execute("PRAGMA table_info(inventory)")}
    query = INVENTORY_AT.format(
        reported_bikes="i.reported_bikes" if "reported_bikes" in columns else "NULL",
        is_renting="i.is_renting" if "is_renting" in columns else "NULL",
    )
    return query, {"network_id": network_id, "at": at, "window_start": window_start}


def lookup_inventory(db, network_id, station_id, at):
    query, parameters = inventory_query(db, network_id, at)
    return db.execute(
        query + " AND s.station_id = :station_id",
        {**parameters, "station_id": station_id},
    ).fetchone()


def lookup_network_inventory(db, network_id, at, archive_start):
    query, parameters = inventory_query(db, network_id, at)
    return db.execute(
        query + """
        AND EXISTS (
            SELECT 1 FROM inventory AS known
            WHERE known.network_id = s.network_id AND known.station_id = s.station_id
                AND known.observed_at BETWEEN :archive_start AND :snapshot_at
        )
        ORDER BY s.station_id
        """,
        {**parameters, "archive_start": archive_start, "snapshot_at": at},
    ).fetchall()


def inventory_status(available_bikes, is_renting):
    if is_renting == 0:
        return "paused"
    if available_bikes is None:
        return "unknown"
    return "empty" if available_bikes == 0 else "available"


def main():
    parser = argparse.ArgumentParser(description="Look up a station's inventory at a historical time.")
    parser.add_argument("network_id")
    parser.add_argument("station_id")
    parser.add_argument("at", type=query_time)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database file")
    args = parser.parse_args()

    # Read-only mode catches a mistyped path instead of creating an empty database.
    try:
        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            row = lookup_inventory(db, args.network_id, args.station_id, args.at)
    except sqlite3.Error as error:
        parser.exit(1, f"Cannot read database: {error}\n")

    if row is None:
        parser.exit(1, f"Station not found: {args.network_id}/{args.station_id}\n")

    result = dict(row)
    result["at"] = args.at
    result["status"] = inventory_status(result["available_bikes"], result["is_renting"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
