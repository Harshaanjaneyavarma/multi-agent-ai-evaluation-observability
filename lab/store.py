import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

from observability import database


def now():
    return datetime.now(UTC).isoformat()


@contextmanager
def connect():
    db = sqlite3.connect(database.DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS experiments (
          id TEXT PRIMARY KEY, started TEXT, config TEXT, status TEXT);
        CREATE TABLE IF NOT EXISTS attempts (
          exp TEXT, packet TEXT, arm TEXT, body TEXT, PRIMARY KEY(exp,packet,arm));
        CREATE TABLE IF NOT EXISTS adjudications (
          seq INTEGER PRIMARY KEY, exp TEXT, packet TEXT, actor TEXT,
          label TEXT, note TEXT, created TEXT);
        """)
        with db:
            yield db
    finally:
        db.close()


def create(uid, config):
    with connect() as db:
        db.execute(
            "INSERT INTO experiments VALUES(?,?,?,?)",
            (uid, now(), json.dumps(config), "RUNNING"),
        )


def save(uid, row):
    with connect() as db:
        db.execute(
            "INSERT INTO attempts VALUES(?,?,?,?)",
            (uid, row["id"], row["arm"], json.dumps(row)),
        )


def finish(uid, status):
    with connect() as db:
        db.execute("UPDATE experiments SET status=? WHERE id=?", (status, uid))


def history():
    with connect() as db:
        return [
            dict(r)
            for r in db.execute(
                "SELECT id,started,status FROM experiments ORDER BY started DESC LIMIT 100"
            )
        ]


def read(uid):
    with connect() as db:
        header = db.execute("SELECT * FROM experiments WHERE id=?", (uid,)).fetchone()
        if not header:
            raise KeyError(uid)
        rows = [
            json.loads(r[0])
            for r in db.execute(
                "SELECT body FROM attempts WHERE exp=? ORDER BY packet,arm", (uid,)
            )
        ]
        reviews = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM adjudications WHERE exp=? ORDER BY seq", (uid,)
            )
        ]
        return {
            **dict(header),
            "config": json.loads(header["config"]),
            "rows": rows,
            "reviews": reviews,
        }


def adjudicate(uid, packet, actor, label, note):
    if (
        label not in ("CONFIRM", "DISPUTE", "INVESTIGATE")
        or not 1 <= len(actor.strip()) <= 60
        or not 1 <= len(note.strip()) <= 500
    ):
        raise ValueError("Supply reviewer initials, a decision and a short note.")
    with connect() as db:
        if not db.execute(
            "SELECT 1 FROM attempts WHERE exp=? AND packet=?", (uid, packet)
        ).fetchone():
            raise KeyError(packet)
        db.execute(
            "INSERT INTO adjudications(exp,packet,actor,label,note,created) VALUES(?,?,?,?,?,?)",
            (uid, packet, actor.strip(), label, note.strip(), now()),
        )
