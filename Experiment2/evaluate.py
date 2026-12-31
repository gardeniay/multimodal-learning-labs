"""用自拟问题和 COCO128 类别名检查排序。只在评测阶段使用标注。"""

import argparse
import csv
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np

from encoders import E5
from . import store
from .library import Library
from .search import search

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read_table(path):
    return [line.split("\t", 1) for line in path.read_text(encoding="utf-8").splitlines()]


def write_csv(path, results):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def report(name, ranks):
    hits = [sum(r <= k for r in ranks) for k in (1, 3, 5)]
    print(f"{name}  查询 {len(ranks)} 条  前 1 / 3 / 5 名命中 {hits[0]} / {hits[1]} / {hits[2]}")


def paper_test(library, output):
    results = []
    expected = {code for code, _ in read_table(HERE / "papers.tsv")}
    for target, question in read_table(HERE / "questions.tsv"):
        items = search(library, "paper", question, len(expected) + 1)["items"]
        ids = [Path(r["path"]).stem for r in items]
        if set(ids) != expected or len(ids) != len(expected):
            raise ValueError("请在只含课程 50 篇论文的索引上运行评测")
        results.append(
            {
                "question": question,
                "target": target,
                "rank": ids.index(target) + 1,
                "first": ids[0],
                "page": items[0]["page"],
                "second": ids[1],
                "third": ids[2],
            }
        )
    write_csv(output, results)
    report(output.stem, [r["rank"] for r in results])


def load_labels(archive):
    with zipfile.ZipFile(archive) as z:
        mapping = {}
        for path in z.namelist():
            if path.startswith("coco128/labels/train2017/") and path.endswith(".txt"):
                lines = z.read(path).decode("utf-8").splitlines()
                mapping[Path(path).stem] = {int(line.split()[0]) for line in lines if line.strip()}
        images = {
            Path(p).stem
            for p in z.namelist()
            if p.startswith("coco128/images/train2017/") and p.endswith(".jpg")
        }
    print(
        "无同名标注", sorted(images - mapping.keys()), "无对应图片", sorted(mapping.keys() - images)
    )
    return {key: mapping.get(key, set()) for key in images}


def image_test(library, output):
    labels = load_labels(DATA / "coco128.zip")
    names = read_table(HERE / "coco_names.tsv")
    records = list(store.entries(library.conn, "image"))
    stems = [Path(file["path"]).stem for file, _, _ in records]
    if set(stems) != labels.keys() or len(stems) != 128:
        raise ValueError("请在只含课程 128 张图片的索引上运行评测")
    matrix = np.stack([m[0] for _, _, m in records])
    classes = sorted(set().union(*labels.values()))
    results = []
    for lang, col in [("zh", 1), ("en", 0)]:
        prompts = [names[c][col] for c in classes]
        vectors = library.vision.text(prompts)
        order = np.argsort(-(vectors @ matrix.T), axis=1, kind="stable")
        ranks = []
        for c, query, ranked in zip(classes, prompts, order, strict=True):
            keys = [stems[i] for i in ranked]
            rank = next(j for j, key in enumerate(keys, 1) if c in labels[key])
            ranks.append(rank)
            results.append(
                {
                    "language": lang,
                    "class_id": c,
                    "query": query,
                    "rank": rank,
                    "first": keys[0] + ".jpg",
                    "second": keys[1] + ".jpg",
                    "third": keys[2] + ".jpg",
                    "first_match": keys[rank - 1] + ".jpg",
                }
            )
        report(lang, ranks)
    write_csv(output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=HERE.parent / ".library/index.sqlite3")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--compare-e5", action="store_true", help="另建轻量模型索引对比")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    with closing(store.connect(args.db)) as conn:
        library = Library(conn, args.device)
        paper_test(library, args.output / "papers_qwen.csv")
        del library.text
        image_test(library, args.output / "images.csv")
        del library
    if args.compare_e5:
        with closing(store.connect(args.db.with_suffix(".e5.sqlite3"))) as conn:
            baseline = Library(conn, args.device)
            baseline.text = E5(args.device)
            baseline.index(DATA / "papers", "paper")
            paper_test(baseline, args.output / "papers_e5.csv")


if __name__ == "__main__":
    main()
