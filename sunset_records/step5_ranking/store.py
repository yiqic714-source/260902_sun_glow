"""Persist assignments, negative/uncertain decisions, and completed group rankings."""
import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager

GROUP_SIZE = 12
GROUPS = 4

SCHEMA = """
CREATE TABLE images (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    path TEXT NOT NULL,
    shown INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE participants (
    id INTEGER PRIMARY KEY,
    token_hash TEXT UNIQUE NOT NULL
);
CREATE TABLE rounds (
    id INTEGER PRIMARY KEY,
    participant INTEGER NOT NULL REFERENCES participants(id),
    number INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    complete INTEGER NOT NULL DEFAULT 0,
    UNIQUE(participant, number)
);
CREATE TABLE views (
    round INTEGER NOT NULL REFERENCES rounds(id),
    image INTEGER NOT NULL REFERENCES images(id),
    decision TEXT NOT NULL DEFAULT 'pending'
        CHECK(decision IN ('pending', 'no_sunset', 'uncertain', 'has_sunset')),
    position INTEGER NOT NULL,
    PRIMARY KEY(round, image)
);
CREATE INDEX participant_rounds ON rounds(participant, number);
"""

UNDO_SCHEMA = """
CREATE TABLE IF NOT EXISTS undo_history (
    id INTEGER PRIMARY KEY,
    participant INTEGER NOT NULL REFERENCES participants(id),
    round INTEGER NOT NULL REFERENCES rounds(id),
    previous_order TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS participant_undo_history ON undo_history(participant, id);
"""


class Rejected(ValueError):
    pass


@contextmanager
def connect(path):
    db = sqlite3.connect(path, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def initialize(path, images, participants):
    with connect(path) as db:
        db.executescript(SCHEMA + UNDO_SCHEMA)
        db.executemany("INSERT INTO images(name,path) VALUES(?,?)", images)
        invites = []
        for number in range(1, participants + 1):
            token = secrets.token_urlsafe(24)
            db.execute("INSERT INTO participants(id,token_hash) VALUES(?,?)", (number, token_hash(token)))
            invites.append((number, token))
        return invites

def ensure_undo_schema(path):
    with connect(path) as db:
        db.executescript(UNDO_SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='undo_steps'").fetchone()
        if old:
            db.execute("""
                INSERT INTO undo_history(participant, round, previous_order)
                SELECT participant, round, previous_order FROM undo_steps
            """)
            db.execute("DROP TABLE undo_steps")


def participant(db, token):
    if not token or len(token) > 128:
        return None
    found = db.execute("SELECT id FROM participants WHERE token_hash=?", (token_hash(token),)).fetchone()
    return found["id"] if found else None


def assign(db, user, round_id, positions):
    count = len(positions)
    images = db.execute("""
        SELECT id FROM images
        WHERE id NOT IN (
            SELECT v.image FROM views v JOIN rounds r ON r.id=v.round
            WHERE r.participant=?
        )
        ORDER BY shown, random() LIMIT ?
    """, (user, count)).fetchall()
    if len(images) != count:
        raise Rejected("当前图片池没有更多你未看过的图片。请让组织者补充图片。")
    assignment = [(round_id, image["id"], position)
                  for image, position in zip(images, positions, strict=True)]
    db.executemany("INSERT INTO views(round,image,position) VALUES (?,?,?)", assignment)
    db.executemany("UPDATE images SET shown=shown+1 WHERE id=?", [(image["id"],) for image in images])


def state(db, user):
    done = db.execute("SELECT COUNT(*) FROM rounds WHERE participant=? AND complete=1", (user,)).fetchone()[0]
    can_undo = db.execute("SELECT 1 FROM undo_history WHERE participant=? LIMIT 1", (user,)).fetchone() is not None
    if done == GROUPS:
        revision = db.execute("""
            SELECT revision FROM rounds WHERE participant=? ORDER BY number DESC LIMIT 1
        """, (user,)).fetchone()[0]
        return {"complete": done, "total": GROUPS, "round": None, "revision": revision,
                "images": [], "can_undo": can_undo}
    row = db.execute("""
        SELECT * FROM rounds WHERE participant=? AND complete=0 ORDER BY number LIMIT 1
    """, (user,)).fetchone()
    if not row:
        number = done + 1
        round_id = db.execute("INSERT INTO rounds(participant,number) VALUES (?,?)", (user, number)).lastrowid
        assign(db, user, round_id, range(1, GROUP_SIZE + 1))
        row = db.execute("SELECT * FROM rounds WHERE id=?", (round_id,)).fetchone()
    images = db.execute("""
        SELECT image FROM views WHERE round=? AND decision='pending' AND position>0 ORDER BY position
    """, (row["id"],)).fetchall()
    return {"complete": done, "total": GROUPS, "round": row["id"], "number": row["number"],
            "revision": row["revision"], "images": [value["image"] for value in images],
            "can_undo": can_undo}


def undo(db, user, current_round):
    saved = db.execute("""
        SELECT id, round, previous_order FROM undo_history WHERE participant=? ORDER BY id DESC LIMIT 1
    """, (user,)).fetchone()
    if saved is None:
        raise Rejected("没有可撤回的操作。")
    round_id = saved["round"]
    order = json.loads(saved["previous_order"])
    # Keep a withdrawn replacement in the seen history but outside the active order.
    db.execute("UPDATE views SET position=0 WHERE round=? AND decision='pending' AND position>0", (round_id,))
    db.executemany("UPDATE views SET decision='pending', position=? WHERE round=? AND image=?",
                   [(position, round_id, image) for position, image in enumerate(order, 1)])
    db.execute("UPDATE rounds SET complete=0, revision=revision+1 WHERE id=?", (round_id,))
    if current_round is not None and current_round != round_id:
        db.execute("UPDATE rounds SET revision=revision+1 WHERE id=?", (current_round,))
    db.execute("DELETE FROM undo_history WHERE id=?", (saved["id"],))
    return state(db, user)


def action(db, user, payload):
    current = state(db, user)
    round_id = current["round"]
    if (payload.get("round"), payload.get("revision")) != (round_id, current["revision"]):
        raise Rejected("进度已在其他窗口更新，请刷新后继续。")
    decision = payload.get("action")
    if decision == "undo":
        return undo(db, user, round_id)
    if not round_id:
        raise Rejected("进度已在其他窗口更新，请刷新后继续。")
    ids = current["images"]
    if decision in ("no_sunset", "uncertain"):
        image = payload.get("image")
        if type(image) is not int or image not in ids:
            raise Rejected("这张图片已不在本组。")
        position = ids.index(image) + 1
        db.execute("UPDATE views SET decision=? WHERE round=? AND image=?", (decision, round_id, image))
        assign(db, user, round_id, [position])
    elif decision in ("reorder", "complete"):
        order = payload.get("order")
        if (not isinstance(order, list) or len(order) != GROUP_SIZE
                or any(type(image) is not int for image in order) or set(order) != set(ids)):
            raise Rejected("请为本组 12 张图片提供完整排序。")
        if decision == "reorder" and order == ids:
            return current
        db.executemany("UPDATE views SET position=? WHERE round=? AND image=?",
                       [(position, round_id, image) for position, image in enumerate(order, 1)])
        if decision == "complete":
            db.execute("""
                UPDATE views SET decision='has_sunset' WHERE round=? AND decision='pending' AND position>0
            """, (round_id,))
            db.execute("UPDATE rounds SET complete=1 WHERE id=?", (round_id,))
    else:
        raise Rejected("无法识别的操作。")
    db.execute("""
        INSERT INTO undo_history(participant, round, previous_order) VALUES (?, ?, ?)
    """, (user, round_id, json.dumps(ids)))
    db.execute("UPDATE rounds SET revision=revision+1 WHERE id=?", (round_id,))
    # Load the next assignment separately, so an empty reserve never rolls back submission.
    return {"advance": True} if decision == "complete" else state(db, user)
