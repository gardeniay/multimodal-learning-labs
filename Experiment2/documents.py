"""从 PDF 提取标题、摘要和带页码的正文片段。"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Paper:
    title: str
    pages: int
    passages: list[tuple[int, str]]


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"arXiv:\s*\d{4}\.\d+(?:v\d+)?.*?(?:\n|$)", "", text)
    return " ".join(text.split())


def title_from_page(page, fallback):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            if line["bbox"][1] > page.rect.height * 0.55:
                continue
            spans = line["spans"]
            text = clean("".join(s["text"] for s in spans))
            if len(text) > 2 and not text.startswith(("arXiv:", "http")):
                lines.append((max(s["size"] for s in spans), text))
    if not lines:
        return fallback
    largest = max(size for size, _ in lines)
    title = " ".join(t for size, t in lines if size >= largest * 0.94)
    if title.endswith(":") and fallback.startswith(title):
        return fallback
    return title if 3 < len(title) < 220 else fallback


def split_page(text, limit=850, overlap=100):
    """优先在句尾分块，片段之间保留上文，且不跨越页边界。"""
    if not 0 <= overlap < limit // 2:
        raise ValueError("片段重叠长度必须小于片段长度的一半")
    start = 0
    while start < len(text):
        end = start + limit
        if end >= len(text):
            yield text[start:].strip()
            break
        low = start + limit // 2
        punct = max(text.rfind(mark, low, end) for mark in (". ", "。", "！", "？", "? "))
        if punct < low:
            punct = text.rfind(" ", low, end)
        if punct >= low:
            end = punct + 1
        yield text[start:end].strip()
        start = end - overlap
        if overlap and text[start].isascii():
            space = text.find(" ", start, end)
            if space != -1:
                start = space + 1


def read_paper(path: Path) -> Paper:
    with pymupdf.open(path) as doc:
        if doc.needs_pass or not doc.page_count:
            raise ValueError("PDF 已加密或没有页面")
        title = title_from_page(doc[0], clean(doc.metadata.get("title") or "") or path.stem)
        passages = []
        for page in doc:
            text = clean(page.get_text())
            if not text:
                continue
            if not passages:
                parts = re.split(
                    r"\babstract\b[.:\s—]*|摘\s*要[：:\s]*", text, maxsplit=1, flags=re.I
                )
                if len(parts) == 2:
                    body = parts[-1]
                else:
                    blocks = (clean(b[4]) for b in page.get_text("blocks") if b[6] == 0)
                    body = next((b for b in blocks if len(b) >= 320 and ". " in b), text)
                abstract = re.split(
                    r"\b1\.?\s+introduction\b|关键词|关键字", body, maxsplit=1, flags=re.I
                )[0]
                # 第 0 条向量概括整篇文章，后面各条保留原页码。
                passages.append((page.number + 1, f"{title}\n{abstract[:1200]}"))
            limit = 380 if len(re.findall(r"[\u4e00-\u9fff]", text)) > len(text) // 4 else 850
            passages.extend((page.number + 1, s) for s in split_page(text, limit) if s)
        if not passages:
            raise ValueError("未提取到正文，扫描件需要先做 OCR")
        return Paper(title, doc.page_count, passages)
