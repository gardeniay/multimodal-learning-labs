from argparse import Namespace
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from Experiment2.display import save_html
from Experiment2.documents import read_paper, split_page
from Experiment2.library import Library
from Experiment2.organize import organize
from Experiment2.search import search
from Experiment2.store import connect, current
from Experiment2.topics import parse_topics


class TinyEncoder:
    """测试文件路径、分块和排序时使用两个正交方向，无需下载权重。"""

    def encode(self, texts, *, query=False):
        return np.array([[1, 0] if "vision" in s.lower() else [0, 1] for s in texts], dtype=float)

    def images(self, images):
        return np.array([[1, 0] if im.width > im.height else [0, 1] for im in images])

    def text(self, prompts):
        return self.encode(prompts)


@pytest.fixture
def lib(tmp_path):
    conn = connect(tmp_path / "demo.sqlite")
    library = Library(conn)
    library.text = library.vision = TinyEncoder()
    yield library
    conn.close()


def make_pdf(path, pages=("computer vision",)):
    path.parent.mkdir(exist_ok=True, parents=True)
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((42, 72), text, fontsize=14)
        doc.save(path)
    return path


def params(path, **kwargs):
    return Namespace(
        command="add_paper" if path.is_file() else "organize_papers",
        path=path,
        topics="CV,NLP",
        dest=kwargs.get("dest"),
        dry_run=kwargs.get("dry_run", False),
        copy=kwargs.get("copy", False),
    )


def test_chunking_preserves_text_and_page_boundary(tmp_path):
    content = "第一句话。第二段正文。" * 128
    passages = list(split_page(content, limit=40, overlap=8))
    assert all(0 < len(s) <= 40 for s in passages)
    assert all(s[-8:] == next_s[:8] for s, next_s in zip(passages, passages[1:]))
    doc = read_paper(make_pdf(tmp_path / "分页.pdf", ["Text only", "computer vision"]))
    assert {page for page, _ in doc.passages} == {1, 2}
    assert all("vision" not in s for page, s in doc.passages if page == 1)


def test_paper_index_reuse_page_search_and_update(lib, tmp_path):
    path = make_pdf(tmp_path / "子目录" / "多模态.PDF", ["Language", "computer vision"])
    assert lib.index(tmp_path, "paper")["updated"] == 1
    assert lib.index(tmp_path, "paper")["unchanged"] == 1
    result = search(lib, "paper", "vision", 3)
    assert result["items"][0]["page"] == 2
    assert "vision" in result["items"][0]["snippet"]
    assert len(result["items"]) == 1
    path.unlink()
    assert not search(lib, "paper", "vision", 2)["items"]
    assert lib.index(tmp_path, "paper")["removed"] == 1
    assert not lib.conn.execute("SELECT * FROM passages").fetchall()


def test_reindex_removes_old_passages(lib, tmp_path):
    p = make_pdf(tmp_path / "v.pdf", ["first", "second", "third"])
    lib.index(tmp_path, "paper")
    p.unlink()
    make_pdf(p, ["revised abstract"])
    assert lib.index(tmp_path, "paper")["updated"] == 1
    assert lib.conn.execute("SELECT count(*) FROM passages").fetchone()[0] == 2


def test_bad_file_is_reported(lib, tmp_path):
    make_pdf(tmp_path / "copy.pdf")
    make_pdf(tmp_path / "blank.pdf", [""])
    (tmp_path / "broken.pdf").write_bytes(b"not a PDF")
    r = lib.index(tmp_path, "paper")
    assert (r["total"], r["updated"], len(r["errors"])) == (3, 1, 2)


def test_image_index_and_html(lib, tmp_path):
    Image.new("RGB", (5, 9)).save(tmp_path / "001.jpg")
    Image.new("RGB", (8, 5)).save(tmp_path / "宽图.PNG")
    (tmp_path / "bad.jpg").write_bytes(b"?")
    r = lib.index(tmp_path, "image")
    assert r["updated"] == 2 and len(r["errors"]) == 1
    result = search(lib, "image", "vision <b>test</b>", 1)
    assert result["items"][0]["title"] == "宽图.PNG"
    report = tmp_path / "view.html"
    save_html(report, result)
    html = report.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html and "&lt;b&gt;" in html
    assert "<b>test</b>" not in html


def test_moving_updates_index_and_skips_second_pass(lib, tmp_path):
    path = make_pdf(tmp_path / "nested" / "original.pdf")
    lib.index(tmp_path, "paper")
    preview = organize(lib, params(tmp_path, dry_run=True))
    target = tmp_path / "CV" / "original.pdf"
    assert preview["items"][0]["path"] == str(target)
    assert path.is_file() and not target.parent.exists()
    assert organize(lib, params(tmp_path))["items"][0]["status"] == "moved"
    assert current(lib.conn, target) and not path.exists()
    assert lib.conn.execute("SELECT count(*) FROM files").fetchone()[0] == 1
    assert organize(lib, params(tmp_path))["items"][0]["status"] == "unchanged"
    assert not (target.parent / "CV").exists()


def test_duplicate_names_are_preserved(lib, tmp_path):
    a = make_pdf(tmp_path / "a" / "paper.pdf", ["computer vision A"])
    b = make_pdf(tmp_path / "b" / "paper.pdf", ["computer vision B"])
    orig = {a.read_bytes(), b.read_bytes()}
    result = organize(lib, params(tmp_path))
    paths = {Path(item["path"]) for item in result["items"]}
    assert len(paths) == 2 and orig == {p.read_bytes() for p in paths}
    assert not a.exists() and not b.exists()


def test_copy_keeps_original_and_can_be_repeated(lib, tmp_path):
    p = make_pdf(tmp_path / "original.pdf", ["Language"])
    config = params(p, dest=tmp_path / "archive", copy=True)
    result = organize(lib, config)
    copied = Path(result["items"][0]["path"])
    assert copied.parent.name == "NLP" and copied.read_bytes() == p.read_bytes()
    assert organize(lib, config)["items"][0]["status"] == "unchanged"


def test_failed_database_write_preserves_source(lib, tmp_path, monkeypatch):
    path = make_pdf(tmp_path / "original.pdf")
    data = path.read_bytes()

    def fail(*_args):
        raise OSError("write error")

    monkeypatch.setattr(lib, "save_paper", fail)
    result = organize(lib, params(path))
    assert len(result["errors"]) == 1 and path.read_bytes() == data
    assert not (tmp_path / "CV" / path.name).exists()


@pytest.mark.parametrize(
    "name", ["../other", r"C:\folder", "..", ".hidden", "NUL", "COM1.txt", ",", "x/dir"]
)
def test_reject_invalid_topic(name):
    with pytest.raises(ValueError):
        parse_topics(name)


def test_chinese_comma_and_duplicate_topics():
    assert parse_topics(" CV，NLP,cv, 自然语言处理 ") == ["CV", "NLP", "自然语言处理"]


def test_existing_topic_folder_is_indexed_on_first_use(lib, tmp_path):
    path = make_pdf(tmp_path / "CV" / "existing.pdf")
    before = path.read_bytes()
    preview = organize(lib, params(tmp_path, dry_run=True))
    assert preview["items"][0]["status"] == "unchanged"
    assert not current(lib.conn, path)
    result = organize(lib, params(path))
    assert result["items"][0]["status"] == "unchanged"
    assert result["items"][0]["title"] == "computer vision"
    assert current(lib.conn, path) and path.read_bytes() == before
    assert search(lib, "paper", "vision", 1)["items"][0]["path"] == str(path)


def test_existing_copy_is_searchable_in_new_index(lib, tmp_path):
    p = make_pdf(tmp_path / "source.pdf", ["Language"])
    target = tmp_path / "archive" / "NLP" / p.name
    target.parent.mkdir(parents=True)
    target.write_bytes(p.read_bytes())
    result = organize(lib, params(p, dest=tmp_path / "archive", copy=True))
    assert result["items"][0]["status"] == "unchanged"
    assert current(lib.conn, target)
    assert p.read_bytes() == target.read_bytes()


def test_unchanged_archive_is_not_reencoded(lib, tmp_path, monkeypatch):
    p = make_pdf(tmp_path / "CV" / "archived.pdf")
    lib.index(tmp_path, "paper")

    def fail(*_args):
        pytest.fail("An unchanged file should not be embedded twice")

    monkeypatch.setattr(lib, "save_paper", fail)
    assert organize(lib, params(tmp_path))["items"][0]["path"] == str(p)
