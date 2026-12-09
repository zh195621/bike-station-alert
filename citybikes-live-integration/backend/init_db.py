import argparse
import sqlite3
from contextlib import closing
from pathlib import Path


DEFAULT_DB = Path(__file__).resolve().with_name("bikes.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS cities (
    city_id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    timezone TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stations (
    network_id TEXT NOT NULL,
    station_id TEXT NOT NULL,
    city_id TEXT NOT NULL REFERENCES cities(city_id),
    name TEXT NOT NULL,
    latitude REAL NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude REAL NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    PRIMARY KEY (network_id, station_id)
);

CREATE TABLE IF NOT EXISTS inventory (
    network_id TEXT NOT NULL,
    station_id TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    available_bikes INTEGER CHECK (
        available_bikes IS NULL
        OR (typeof(available_bikes) = 'integer' AND available_bikes >= 0)
    ),
    reported_bikes INTEGER CHECK (reported_bikes >= 0),
    is_renting INTEGER CHECK (is_renting IN (0, 1)),
    PRIMARY KEY (network_id, station_id, observed_at),
    FOREIGN KEY (network_id, station_id) REFERENCES stations(network_id, station_id)
);

CREATE TABLE IF NOT EXISTS archive_windows (
    network_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL CHECK (end_at >= start_at),
    PRIMARY KEY (network_id, source_file, start_at, end_at)
);

CREATE TABLE IF NOT EXISTS archive_gaps (
    network_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    archive_start_at TEXT NOT NULL,
    archive_end_at TEXT NOT NULL,
    previous_at TEXT NOT NULL CHECK (previous_at >= archive_start_at),
    next_at TEXT NOT NULL CHECK (next_at > previous_at AND next_at <= archive_end_at),
    PRIMARY KEY (network_id, source_file, archive_start_at, archive_end_at, previous_at),
    FOREIGN KEY (network_id, source_file, archive_start_at, archive_end_at)
        REFERENCES archive_windows(network_id, source_file, start_at, end_at)
);
"""


def initialize_schema(db):
    db.executescript("BEGIN;\n" + SCHEMA)
    columns = {row[1] for row in db.execute("PRAGMA table_info(inventory)")}
    if "reported_bikes" not in columns:
        db.execute("ALTER TABLE inventory ADD COLUMN reported_bikes INTEGER CHECK (reported_bikes >= 0)")
    if "is_renting" not in columns:
        db.execute("ALTER TABLE inventory ADD COLUMN is_renting INTEGER CHECK (is_renting IN (0, 1))")


def add_demo_data(db):
    db.execute(
        """
        INSERT INTO cities (city_id, name, timezone)
        VALUES ('demo-barcelona', 'Barcelona (demo)', 'Europe/Madrid')
        ON CONFLICT (city_id) DO NOTHING
        """
    )
    db.execute(
        """
        INSERT INTO stations (network_id, station_id, city_id, name, latitude, longitude)
        VALUES ('demo-bicing', 'demo-001', 'demo-barcelona', 'Demo station', 41.387, 2.170)
        ON CONFLICT (network_id, station_id) DO NOTHING
        """
    )
    db.executemany(
        """
        INSERT INTO inventory (network_id, station_id, observed_at, available_bikes, reported_bikes)
        VALUES ('demo-bicing', 'demo-001', ?, ?, ?)
        ON CONFLICT (network_id, station_id, observed_at) DO NOTHING
        """,
        [
            ("2024-11-01T07:07:00.000000Z", 1, 1),
            ("2024-11-01T07:11:00.000000Z", 0, 0),
            ("2024-11-01T07:30:00.000000Z", None, None),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="Initialize the bike inventory database.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database file")
    parser.add_argument("--demo", action="store_true", help="Add clearly labeled sample records")
    args = parser.parse_args()

    with closing(sqlite3.connect(args.db)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            initialize_schema(db)
            if args.demo:
                add_demo_data(db)

    print(f"Database ready: {args.db.resolve()}")


if __name__ == "__main__":
    main()
