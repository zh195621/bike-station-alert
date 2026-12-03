import sqlite3
conn = sqlite3.connect(r"c:\Users\zh\Desktop\黑客松\data\real_bikes.db")
cur = conn.cursor()
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cur.fetchall()
print("Tables:", tables)
for t in tables:
    name = t[0]
    cur.execute(f"SELECT COUNT(*) FROM [{name}]")
    cnt = cur.fetchone()[0]
    cur.execute(f"PRAGMA table_info([{name}])")
    cols = cur.fetchall()
    print(f"\n=== {name} ({cnt} rows) ===")
    for c in cols:
        print(f"  {c[1]:20s} {c[2]}")
    cur.execute(f"SELECT * FROM [{name}] LIMIT 5")
    rows = cur.fetchall()
    col_names = [d[0] for d in cur.description]
    print("  Sample:")
    for r in rows:
        print(f"    {dict(zip(col_names, r))}")
conn.close()
