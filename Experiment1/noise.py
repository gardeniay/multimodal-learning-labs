"""按图文余弦相似度的差值筛选错标图片。"""

import csv
import json
from pathlib import Path

import numpy as np

from encoders import SigLIP, batches, normalize, read_image

TEMPLATES = (
    "this is a photo of {}.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
    "a photo of a {}.",
    "{}",
)


def read_annotations(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    seen = set()
    labels = []
    for i, row in enumerate(rows, 1):
        name = row.get("filename", row.get("image_name"))
        label = row.get("annotation_cls", row.get("label"))
        if not name or not label or name in {".", ".."} or Path(name).name != name or name in seen:
            raise ValueError(f"第 {i} 条记录的文件名或标签无效，或文件名重复")
        seen.add(name)
        labels.append((name, label))
    if not labels:
        raise ValueError("标注文件为空")
    return labels


def class_vectors(model, classes):
    # 同时保留类别简称和带同义词的全称，避免把 organ 只理解成身体器官。
    names = [[c.split(",")[0] for c in classes], classes]
    prompts = [fmt.format(c) for group in names for fmt in TEMPLATES for c in group]
    features = model.text(prompts)
    features = features.reshape(-1, len(classes), features.shape[-1])
    return normalize(features.mean(axis=0))


def rank_disagreements(labels, classes, scores):
    lookup = {label: i for i, label in enumerate(classes)}
    differences = []
    for (filename, original), row in zip(labels, scores, strict=True):
        best = int(np.argmax(row))
        given = lookup[original]
        if best == given:
            continue
        differences.append(
            {
                "filename": filename,
                "annotation_cls": original,
                "predicted_cls": classes[best],
                "original_rank": int((row > row[given]).sum()) + 1,
                "original_score": float(row[given]),
                "best_score": float(row[best]),
                "gap": float(row[best] - row[given]),
            }
        )
    return sorted(differences, key=lambda row: -row["gap"])


def save_results(differences, count, output):
    if count < 1 or count > len(differences):
        raise ValueError(f"模型有 {len(differences)} 条分歧，无法选出 {count} 条")
    output.mkdir(parents=True, exist_ok=True)
    selected = [
        {"filename": r["filename"], "true_label": r["predicted_cls"]} for r in differences[:count]
    ]
    (output / "noisy_labels.json").write_text(
        json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (output / "disagreements.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "selected", *differences[0]])
        writer.writeheader()
        for i, row in enumerate(differences, 1):
            data = {k: f"{v:.7f}" if isinstance(v, float) else v for k, v in row.items()}
            writer.writerow({"rank": i, "selected": int(i <= count), **data})


def detect(annotations, images, count, variant, output, device):
    labels = read_annotations(annotations)
    classes = sorted({label for _, label in labels})
    paths = [images / name for name, _ in labels]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 张图像，首个缺失文件为 {missing[0]}")
    model = SigLIP(device, key=variant)
    text = class_vectors(model, classes)
    features = [model.images([read_image(p) for p in group]) for group in batches(paths, 16)]
    scores = np.concatenate(features) @ text.T
    differences = rank_disagreements(labels, classes, scores)
    save_results(differences, count, output)
    print(f"SigLIP 2 ({variant})   图像 {len(labels)}   类别 {len(classes)}")
    print(f"预测与原标注不同 {len(differences)} 张，按分差取前 {count} 张")
    for i in range(max(0, count - 2), min(len(differences), count + 2)):
        r = differences[i]
        print(f"{i + 1:3}  {r['filename']:<23} {r['gap']:.5f}  {r['predicted_cls']}")
    print(f"结果已写入 {output}")
