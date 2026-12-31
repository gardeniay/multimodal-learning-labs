"""SQLite 存文件信息、原文片段和 float32 向量。"""

import sqlite3
from pathlib import Path

import numpy as np


def connect(db: Path):
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY,
            path TEXT UNIQUE NOT NULL,
            kind TEXT NOT NULL,
            signature TEXT NOT NULL,
            title TEXT NOT NULL,
            pages INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS passages (
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (file_id, position)
        );
    """)
    return conn


def signature(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def current(conn, path):
    row = conn.execute("SELECT signature FROM files WHERE path=?", (str(path),)).fetchone()
    return row is not None and row["signature"] == signature(path)


def save(conn, path, kind, title, pages, passages, vectors):
    with conn:
        conn.execute("DELETE FROM files WHERE path=?", (str(path),))
        cursor = conn.execute(
            "INSERT INTO files(path,kind,signature,title,pages) VALUES(?,?,?,?,?)",
            (str(path), kind, signature(path), title, pages),
        )
        conn.executemany(
            "INSERT INTO passages VALUES(?,?,?,?,?)",
            (
                (cursor.lastrowid, pos, page, text, vector.astype("<f4").tobytes())
                for pos, ((page, text), vector) in enumerate(zip(passages, vectors, strict=True))
            ),
        )


def prune(conn, kind, root):
    stale = []
    for row in conn.execute("SELECT id,path FROM files WHERE kind=?", (kind,)):
        path = Path(row["path"])
        if path.is_relative_to(root) and not path.is_file():
            stale.append((row["id"],))
    with conn:
        conn.executemany("DELETE FROM files WHERE id=?", stale)
    return len(stale)


def entries(conn, kind):
    for file in conn.execute("SELECT * FROM files WHERE kind=? ORDER BY path", (kind,)):
        try:
            if signature(Path(file["path"])) != file["signature"]:
                continue
        except OSError:
            continue
        rows = conn.execute(
            "SELECT page,text,vector FROM passages WHERE file_id=? ORDER BY position",
            (file["id"],),
        ).fetchall()
        matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
        yield file, rows, matrix
