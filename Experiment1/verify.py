"""独立复核已经导出的结果，检测程序不引用此模块。"""

import argparse
import json
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
INDEX_URL = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"


def verify(annotations, predictions, index):
    aliases = {}
    for label in {row["annotation_cls"] for row in annotations}:
        for alias in label.split(", "):
            key = alias.casefold()
            if key in aliases and aliases[key] != label:
                raise ValueError(f"同义词有歧义 {alias}")
            aliases[key] = label
    by_id = {k: name.replace("_", " ").casefold() for k, name in index.values()}
    expected = {}
    for row in annotations:
        filename = row["filename"]
        wnid = filename.split("_")[0]
        label = aliases[by_id[wnid]]
        if row["annotation_cls"] != label:
            expected[filename] = label
    predicted = {row["filename"]: row["true_label"] for row in predictions}
    if len(predicted) != len(predictions):
        raise ValueError("预测文件中存在重复的文件名")
    shared = predicted.keys() & expected.keys()
    misses = sorted(expected.keys() - predicted.keys())
    extras = sorted(predicted.keys() - expected.keys())
    wrong = [k for k in sorted(shared) if predicted[k] != expected[k]]
    return {
        "expected": len(expected),
        "selected": len(predicted),
        "matched_files": len(shared),
        "matched_labels": len(shared) - len(wrong),
        "missed": misses,
        "extra": extras,
        "different_labels": wrong,
    }


def read(path):
    return path.read_text(encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="已下载的 imagenet_class_index.json")
    parser.add_argument(
        "--predictions", type=Path, default=HERE / "results/so400m/noisy_labels.json"
    )
    parser.add_argument("--annotations", type=Path, default=HERE / "experiment_1_infos.json")
    args = parser.parse_args()
    if args.index:
        data = json.loads(read(args.index))
    else:
        response = requests.get(INDEX_URL, timeout=30)
        response.raise_for_status()
        data = response.json()
    result = verify(json.loads(read(args.annotations)), json.loads(read(args.predictions)), data)
    print(json.dumps(result, ensure_ascii=False, indent=2))
