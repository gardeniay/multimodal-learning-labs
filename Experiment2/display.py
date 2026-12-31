"""将同一份运行结果输出到终端或可离线打开的 HTML。"""

import base64
import io
from collections import Counter
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

KIND = {"paper": "论文", "image": "图片"}
STATUS = {"copied": "已复制", "moved": "已移动", "unchanged": "已在目录", "planned": "待归档"}


def console(result):
    kind = KIND[result["kind"]]
    if result["action"] == "index":
        print(f"{kind}索引  {result['root']}")
        print(
            f"扫描 {result['total']}   新增或更新 {result['updated']}   未变 {result['unchanged']}"
            f"   清理失效路径 {result['removed']}   失败 {len(result['errors'])}"
        )
    elif result["action"] == "organize":
        print(f"归档目录  {result['root']}")
        for item in result["items"]:
            print(
                f"{STATUS[item['status']]}  {item['topic']}/{Path(item['path']).name}  {item['title']}"
            )
        print(f"扫描 {result['total']}   失败 {len(result['errors'])}")
    else:
        print(f"{kind}检索  {result['query']}  （库内 {result['total']}）")
        if not result["items"]:
            print("没有可用文件，请先建立或更新索引")
        for n, item in enumerate(result["items"], 1):
            page = f"  第 {item['page']} 页" if "page" in item else ""
            print(f"{n}. {item['title']}{page}  {item['score']:.4f}")
            if "snippet" in item:
                print("   " + item["snippet"])
            print("   " + item["path"])
    for error in result.get("errors", []):
        print(f"跳过 {error['path']}  {error['reason']}")


def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((650, 460))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def link(path, label, page=None):
    href = Path(path).as_uri() + (f"#page={page}" if page else "")
    return f'<a href="{escape(href)}">{escape(label)}</a>'


def search_page(result):
    paper = result["kind"] == "paper"
    records = result["items"]
    body = [f"<h1>{escape(result['query'])}</h1>"]
    if not records:
        body.append("<p>没有可用文件，请先建立或更新索引。</p>")
    body.append(f'<section class="{"papers" if paper else "images"}">')
    for i, item in enumerate(records, 1):
        name = Path(item["path"]).name
        score = f"{item['score']:.4f}"
        if paper:
            body.append(
                f'<article><span class="num">{i:02d}</span><div>'
                f"<h2>{link(item['path'], item['title'], item['page'])}</h2>"
                f"<small>{escape(name)}　 第 {item['page']} 页　 排序分 {score}</small>"
                f'<p lang="en">{escape(item["snippet"])}</p></div></article>'
            )
        else:
            body.append(
                f'<figure><img src="{thumbnail(item["path"])}" alt="{escape(name)}">'
                f"<figcaption>{link(item['path'], name)}<small>余弦相似度 {score}</small>"
                "</figcaption></figure>"
            )
    body.append("</section>")
    return "".join(body)


def archive_page(result):
    title = "归档预览" if result["dry_run"] else "归档结果"
    body = [f"<h1>{title}　<small>{escape(Path(result['root']).name)}/</small></h1>"]
    counts = Counter(r["topic"] for r in result["items"])
    for topic in result["topics"]:
        if not counts[topic]:
            continue
        body.append(f'<div class="topic">{escape(topic)}/ <small>{counts[topic]} 篇</small></div>')
        for row in result["items"]:
            if row["topic"] != topic:
                continue
            src = row["source"] if row["status"] == "planned" else row["path"]
            body.append(
                f'<div class="file"><span>{link(src, Path(row["path"]).name)}</span>'
                f"<span>{escape(row['title'])}</span>"
                f"<small>{STATUS[row['status']]}</small></div>"
            )
    return "".join(body)


def save_html(path, result):
    if path.suffix.lower() not in (".htm", ".html"):
        raise ValueError("结果页扩展名应为 .html 或 .htm")
    if result["action"] == "search":
        title = KIND[result["kind"]] + "检索"
        body = search_page(result)
    elif result["action"] == "organize":
        title = "论文整理"
        body = archive_page(result)
    else:
        title = KIND[result["kind"]] + "索引"
        body = f"<h1>{escape(Path(result['root']).name)}/</h1>"
        for label, key in (
            ("新增或更新", "updated"),
            ("未变", "unchanged"),
            ("失效路径", "removed"),
        ):
            body += f'<div class="topic">{label}　{result[key]}</div>'
        body += f"<p>读取失败　{len(result['errors'])}</p>"
    for error in result.get("errors", []):
        body += f"<p>跳过 {escape(error['path'])}　{escape(error['reason'])}</p>"
    caption = "共 " + str(result["total"]) + (" 篇" if result["kind"] == "paper" else " 张")
    if result["action"] == "search":
        caption += f"　显示前 {len(result['items'])} 项"
    css = Path(__file__).with_name("result.css").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{css}</style>"
        f"<main><header><strong>本地资料库　/　{title}</strong><span>{caption}</span></header>"
        f"{body}</main></html>",
        encoding="utf-8",
    )
