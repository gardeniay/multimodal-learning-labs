"""下载课程给出的 PDF 与 COCO128，已有文件可复用。"""

import argparse
import re
import time
import zipfile
from pathlib import Path

import pymupdf
import requests

HERE = Path(__file__).resolve().parent
COCO = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with part.open("wb") as f:
            for chunk in response.iter_content(1024 * 256):
                f.write(chunk)
    if dest.suffix == ".pdf":
        with pymupdf.open(stream=part.read_bytes(), filetype="pdf") as doc:
            if not doc.is_pdf or doc.page_count == 0:
                raise ValueError("无效的 PDF")
    elif not zipfile.is_zipfile(part):
        raise ValueError("无效的压缩包")
    part.replace(dest)


def images(root):
    archive = root / "coco128.zip"
    fetch(COCO, archive)
    with zipfile.ZipFile(archive) as z:
        for item in z.namelist():
            if not re.fullmatch(r"coco128/images/train2017/\d+\.jpg", item):
                continue
            if not (root / item).exists():
                z.extract(item, root)
    n = len(list((root / "coco128/images/train2017").glob("*.jpg")))
    if n != 128:
        raise ValueError(f"预期 128 张图片，实际找到 {n} 张")
    print(f"COCO128  共 {n} 张")


def papers(root, limit):
    lines = (HERE / "papers.tsv").read_text(encoding="utf-8").splitlines()[:limit]
    errors = []
    for i, line in enumerate(lines, 1):
        code, title = line.split("\t", 1)
        dest = root / "papers" / f"{code}.pdf"
        if dest.is_file():
            continue
        print(f"[{i:02d}/{len(lines)}] {code}  {title}", flush=True)
        try:
            fetch(f"https://arxiv.org/pdf/{code}", dest)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"下载失败  {code}  {exc}", flush=True)
            errors.append(code)
        time.sleep(3)
    if errors:
        raise SystemExit("下载未完成，重新执行可补齐 " + ", ".join(errors))
    print(f"论文目录已就绪，共 {len(lines)} 篇")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["papers", "images"])
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--limit", type=int, default=50, help="只下载清单前 N 篇论文")
    args = parser.parse_args()
    if args.only != "papers":
        images(args.output)
    if args.only != "images":
        papers(args.output, args.limit)
