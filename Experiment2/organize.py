"""在用户指定的主题范围内归档 PDF，已归档文件不会重复套目录。"""

import filecmp
import shutil

from . import store
from .documents import read_paper
from .library import scan
from .topics import classify, parse_topics


def available_path(directory, source, reserved, copy):
    if directory.is_symlink() or directory.resolve().parent != directory.parent:
        raise ValueError(f"主题目录不能是链接 {directory}")
    candidate = directory / source.name
    n = 1
    while candidate in reserved or candidate.exists() or candidate.is_symlink():
        if candidate == source:
            return candidate, True
        if copy and candidate.is_file() and not candidate.is_symlink():
            if filecmp.cmp(source, candidate, shallow=False):
                return candidate, True
        n += 1
        candidate = directory / f"{source.stem} ({n}){source.suffix}"
    reserved.add(candidate)
    return candidate, False


def transfer(library, source, target, paper, copy):
    # 先独占创建副本。写入或建索引失败时仍保留源文件。
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        try:
            shutil.copyfileobj(src, dst)
            dst.flush()
        except OSError:
            dst.close()
            target.unlink(missing_ok=True)
            raise
    try:
        shutil.copystat(source, target)
        library.save_paper(target, paper)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if not copy:
        source.unlink()
        with library.conn:
            library.conn.execute("DELETE FROM files WHERE path=?", (str(source),))


def organize(library, args):
    topics = parse_topics(args.topics)
    path = args.path.expanduser().resolve()
    if args.command == "add_paper":
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError("请指定一个 PDF 文件")
        files = [path]
        default_root = path.parent.parent if path.parent.name in topics else path.parent
    else:
        files = scan(path, "paper")
        default_root = path
    root = args.dest.expanduser().resolve() if args.dest else default_root
    grouped = {root / topic for topic in topics}
    errors, items, pending = [], [], []
    for source in files:
        if source.parent in grouped:
            if store.current(library.conn, source):
                entry = library.conn.execute(
                    "SELECT title FROM files WHERE path=?", (str(source),)
                ).fetchone()
                title = entry["title"]
            else:
                try:
                    paper = read_paper(source)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append({"path": str(source), "reason": str(exc)})
                    continue
                title = paper.title
                if not args.dry_run:
                    library.save_paper(source, paper)
            items.append(
                {
                    "source": str(source),
                    "path": str(source),
                    "topic": source.parent.name,
                    "status": "unchanged",
                    "title": title,
                }
            )
            continue
        try:
            pending.append((source, read_paper(source)))
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"path": str(source), "reason": str(exc)})
    if pending:
        labels = classify(library.text, [paper.passages[0][1] for _, paper in pending], topics)
        reserved = set()
        for (source, paper), topic in zip(pending, labels, strict=True):
            try:
                dest, exists = available_path(root / topic, source, reserved, args.copy)
                if exists:
                    if not args.dry_run and not store.current(library.conn, dest):
                        library.save_paper(dest, paper)
                    status = "unchanged"
                elif args.dry_run:
                    status = "planned"
                else:
                    transfer(library, source, dest, paper, args.copy)
                    status = "copied" if args.copy else "moved"
                items.append(
                    {
                        "source": str(source),
                        "path": str(dest),
                        "topic": topic,
                        "status": status,
                        "title": paper.title,
                    }
                )
            except OSError as exc:
                errors.append({"path": str(source), "reason": str(exc)})
    return {
        "action": "organize",
        "kind": "paper",
        "total": len(files),
        "root": str(root),
        "dry_run": args.dry_run,
        "topics": topics,
        "items": items,
        "errors": errors,
    }
