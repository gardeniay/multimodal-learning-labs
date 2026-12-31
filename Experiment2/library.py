"""扫描本地文件，更新 SQLite 索引，分派检索和归档命令。"""

from contextlib import closing
from functools import cached_property
from pathlib import Path

from PIL import Image

from encoders import QwenEmbedding, SigLIP, batches, read_image

from . import store
from .documents import read_paper

SUFFIXES = {
    "paper": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"},
}


def scan(root, kind):
    if not root.is_dir():
        raise NotADirectoryError(f"目录不存在 {root}")
    return sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower() in SUFFIXES[kind] and p.is_file() and not p.is_symlink()
    )


class Library:
    def __init__(self, conn, device="auto"):
        self.conn = conn
        self.device = device

    @cached_property
    def text(self):
        return QwenEmbedding(self.device)

    @cached_property
    def vision(self):
        return SigLIP(self.device)

    def save_paper(self, path, paper):
        vectors = self.text.encode([s for _, s in paper.passages])
        store.save(self.conn, path, "paper", paper.title, paper.pages, paper.passages, vectors)

    def index(self, root: Path, kind):
        files = scan(root, kind)
        todo = [p for p in files if not store.current(self.conn, p)]
        errors = []
        if kind == "paper":
            for path in todo:
                try:
                    paper = read_paper(path)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append({"path": str(path), "reason": str(exc)})
                    continue
                self.save_paper(path, paper)
        else:
            for group in batches(todo, 16):
                valid = []
                for p in group:
                    try:
                        valid.append((p, read_image(p)))
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        errors.append({"path": str(p), "reason": str(exc)})
                if valid:
                    vectors = self.vision.images([im for _, im in valid])
                    for (p, _), vector in zip(valid, vectors, strict=True):
                        store.save(self.conn, p, "image", p.name, 0, [(0, "")], [vector])
        removed = store.prune(self.conn, kind, root)
        return {
            "action": "index",
            "kind": kind,
            "root": str(root),
            "total": len(files),
            "updated": len(todo) - len(errors),
            "unchanged": len(files) - len(todo),
            "removed": removed,
            "errors": errors,
        }


def run(args):
    with closing(store.connect(args.db)) as conn:
        library = Library(conn, args.device)
        if args.command in {"index_papers", "index_images"}:
            kind = "paper" if args.command == "index_papers" else "image"
            return library.index(args.path.expanduser().resolve(), kind)
        if args.command in {"search_paper", "search_image"}:
            from .search import search

            return search(library, args.command.removeprefix("search_"), args.query, args.top_k)
        from .organize import organize

        return organize(library, args)
