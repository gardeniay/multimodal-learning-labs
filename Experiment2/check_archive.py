"""比较演示目录与下载目录，按内容核实每份副本的去向。"""

import argparse
import csv
import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(source, archive, db):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        indexed = {Path(r[0]) for r in conn.execute("SELECT path FROM files WHERE kind='paper'")}
    paths = sorted(archive.rglob("*.pdf"))
    originals = {p.name for p in source.glob("*.pdf")}
    if {p.name for p in paths} != originals or len(paths) != len(originals) or not paths:
        raise ValueError("副本的文件名或数量与原目录不一致")
    if set(paths) != indexed:
        raise ValueError("索引路径与归档文件不一致，请为副本使用独立的 --db")
    rows = []
    for path in paths:
        same = digest(path) == digest(source / path.name)
        if not same:
            raise ValueError(f"{path} 与原件内容不一致")
        rows.append({"file": path.name, "topic": path.parent.name, "identical": same})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "data/papers")
    parser.add_argument("--archive", type=Path, default=HERE / "demo/full")
    parser.add_argument("--db", type=Path, default=HERE.parent / ".library/full.sqlite3")
    parser.add_argument("--output", type=Path, default=HERE / "results/archive.csv")
    args = parser.parse_args()
    records = verify(args.source.resolve(), args.archive.resolve(), args.db)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"已核对 {len(records)} 份副本的内容与索引路径")
    for topic, n in sorted(Counter(r["topic"] for r in records).items()):
        print(f"{topic:<12} {n:2d}")
