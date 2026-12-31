"""论文按篇去重，图片直接按图文余弦相似度排序。"""

import re

import numpy as np

from . import store

STOP_WORDS = {
    "a",
    "is",
    "it",
    "to",
    "of",
    "at",
    "the",
    "does",
    "how",
    "for",
    "in",
    "what",
    "are",
    "which",
    "on",
    "with",
    "and",
    "from",
    "an",
    "can",
    "do",
}


def terms(text):
    return set(re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())) - STOP_WORDS


def noise_penalty(text):
    """降低参考文献列表、纯数表和作者信息的权重，仍可检索到这些片段。"""
    if text.count("@") >= 2 or len(re.findall(r"\b(?:19|20)\d\d[a-z]?\b", text)) >= 4:
        return 0.06
    if sum(c.isdigit() for c in text) > 0.2 * len(text):
        return 0.05
    return 0.0


def best_passage(query, rows, matrix, keywords):
    cosine = matrix @ query
    # 缩写在跨语言查询中辨识度较高。仅给查询中确实出现的英文术语加分。
    if keywords:
        coverage = np.array([len(terms(r["text"]) & keywords) / len(keywords) for r in rows])
    else:
        coverage = np.zeros(len(rows))
    penalty = np.array([noise_penalty(r["text"]) for r in rows])
    local = cosine + 0.025 * coverage - penalty
    hit = int(local.argmax())
    score = 0.7 * local[hit] + 0.3 * local[0]
    return float(score), rows[hit]


def excerpt(text, keywords, title="", limit=156):
    text = text.split("\n", 1)[-1].strip()
    if title and text.startswith(title):
        text = re.sub(r"^\s*\d*\s+", "", text[len(title) :]) or text
    text = re.sub(r"^(?:Figure|Table) \d+[:.].{1,75}?\.\s+", "", text) or text
    if len(text) <= limit:
        return text
    pos = min((text.lower().find(k) for k in keywords if k in text.lower()), default=0)
    start = min(max(pos - 65, 0), len(text) - limit)
    if start:
        boundary = max(text.rfind(". ", start, pos), text.rfind("。", start, pos))
        if boundary >= start:
            start = boundary + 1
        elif text[start].isascii():
            i = text.find(" ", start, min(start + 20, pos))
            if i >= 0:
                start = i + 1
    end = start + limit
    if end < len(text) and text[end].isascii():
        i = text.rfind(" ", end - 20, end)
        if i > start:
            end = i
    part = text[start:end].strip().rstrip(",，")
    if end < len(text):
        pause = max(part.rfind(m) for m in (". ", ", ", "。", "，"))
        if pause >= len(part) * 0.72:
            part = part[: pause + int(part[pause] in ".。")]
    return (
        ("…" if start else "")
        + part
        + ("…" if end < len(text) and not part.endswith((".", "。")) else "")
    )


def search(library, kind, query, k):
    query = query.strip()
    if not query:
        raise ValueError("查询内容不能为空")
    keywords = terms(query)
    vector = None
    items = []
    for file, rows, matrix in store.entries(library.conn, kind):
        if vector is None:
            if kind == "paper":
                vector = library.text.encode([query], query=True)[0]
            else:
                vector = library.vision.text([query])[0]
        item = {"path": file["path"], "title": file["title"]}
        if kind == "paper":
            score, hit = best_passage(vector, rows, matrix, keywords)
            item.update(page=hit["page"], snippet=excerpt(hit["text"], keywords, file["title"]))
        else:
            score = float(matrix[0] @ vector)
        item["score"] = round(score, 6)
        items.append(item)
    items.sort(key=lambda item: -item["score"])
    return {
        "action": "search",
        "kind": kind,
        "query": query,
        "total": len(items),
        "items": items[:k],
    }
