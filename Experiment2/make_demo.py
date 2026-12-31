"""为归档操作准备独立副本，下载的论文库保持原样。"""

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = ["1512.03385", "1506.02640", "1706.03762", "1810.04805", "1312.5602", "1707.06347"]


def prepare(root, whole):
    source = HERE / "data/papers"
    ids = [
        line.split("\t")[0]
        for line in (HERE / "papers.tsv").read_text(encoding="utf-8").splitlines()
    ]
    paths = [source / f"{i}.pdf" for i in (ids if whole else SAMPLE)]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("请先执行 python Experiment2/prepare_data.py --only papers")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} 已经有文件，请用 --out 指定新的演示目录")
    root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, root / path.name)
    print(f"已复制 {len(paths)} 篇到 {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "demo/inbox")
    parser.add_argument("--all", action="store_true", help="复制全部 50 篇")
    args = parser.parse_args()
    prepare(args.out, args.all)
