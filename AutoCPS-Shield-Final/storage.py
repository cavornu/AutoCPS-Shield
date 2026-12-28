"""Local SQLite storage. Preserves the previous schema and database location."""
import sqlite3, json, os, hmac
from pathlib import Path
from contextlib import contextmanager

DB = Path(os.environ.get("AUTOCPS_DB", str(Path.home()/".autocps-shield"/"records.sqlite3")))

@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    c = sqlite3.connect(DB,timeout=15)
    try:
        os.chmod(DB,0o600)
        c.execute("PRAGMA foreign_keys=ON")
        with c:
            c.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS feedback (id TEXT PRIMARY KEY, run_id TEXT UNIQUE REFERENCES runs(id), payload TEXT NOT NULL)")
            yield c
    finally:
        c.close()

def save_run(r):
    with connect() as c:
        c.execute("INSERT INTO runs VALUES (?,?)",(r["id"],json.dumps(r,allow_nan=False)))

def save_evaluation(run, feedback):
    if feedback["run_id"] != run["id"]:
        raise ValueError("Evaluation does not match simulation")
    # Both writes commit together; a failed evaluation cannot leave an orphan run.
    with connect() as c:
        c.execute("INSERT OR IGNORE INTO runs VALUES (?,?)",(run["id"],json.dumps(dict(run,saved=True),allow_nan=False)))
        c.execute("INSERT INTO feedback VALUES (?,?,?)",(feedback["id"],feedback["run_id"],json.dumps(feedback,allow_nan=False)))

def authorized(password):
    secret=os.environ.get("AUTOCPS_ADMIN_PASSWORD","123456")
    return bool(secret) and hmac.compare_digest(password.encode(),secret.encode())

def records(password, table):
    if not authorized(password):
        raise PermissionError("Administrator authentication required")
    if table not in ("runs","feedback"):
        raise ValueError("Invalid table")
    with connect() as c:
        return [json.loads(x[0]) for x in c.execute("SELECT payload FROM "+table+" ORDER BY rowid DESC")]
