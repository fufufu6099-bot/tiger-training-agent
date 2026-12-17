import json
from hashlib import md5
from io import BytesIO
from pathlib import Path

import pytest

from retrieval_graph import knowledge_sources
from retrieval_graph.knowledge_sources import (
    SourceFile,
    iter_sources,
    ocr_sidecar_path,
    split_source,
)


def test_markdown_sections_ignore_headings_inside_fences():
    source = SourceFile(Path("training.md"), "note", "training.md")
    content = b"# Training\nText\n## Diagnose\n```sh\n# shell comment\n```\n### Details\nInspect\n## Verify\nCheck\n"

    chunks = split_source(source, content)

    assert [chunk.metadata["section"] for chunk in chunks] == [
        "Training", "Training > Diagnose", "Training > Diagnose > Details", "Training > Verify",
    ]
    assert chunks[1].metadata["citation"] == "[note: training.md > Training > Diagnose]"
    assert chunks[1].metadata["start_line"] == 3
    assert chunks[1].metadata["end_line"] == 6
    assert chunks[2].metadata["start_line"] == 7
    assert chunks[2].metadata["end_line"] == 8


def test_rst_headings_and_fragment_line_citations():
    source = SourceFile(Path("evaluation.rst"), "recbole", "evaluation.rst")
    content = ("Metrics\n=======\n\nRanking\n-------\n" + ("About NDCG@20. " * 20 + "\n") * 10).encode()

    chunks = split_source(source, content)

    assert [chunk.metadata["section"] for chunk in chunks[1:]] == ["Metrics > Ranking"] * (len(chunks) - 1)
    assert len(chunks) > 2
    assert len({chunk.metadata["citation"] for chunk in chunks}) == len(chunks)
    assert chunks[-1].metadata["end_line"] == 15


def test_python_boundaries_keep_decorators_and_qualified_names():
    source = SourceFile(Path("eval.py"), "code", "ranking/eval.py")
    content = b"import math\n\nclass Score:\n    @staticmethod\n    async def calc():\n        return 1\n"

    chunks = split_source(source, content)

    assert [chunk.metadata["symbol"] for chunk in chunks] == ["<module>", "Score.calc"]
    assert chunks[-1].metadata["citation"] == "[code: ranking/eval.py:3-6]"
    assert chunks[-1].page_content.startswith("class Score:\n    @staticmethod\n")


def test_python_class_docstring_is_kept_and_a_detached_header_is_skipped(monkeypatch):
    source = SourceFile(Path("eval.py"), "code", "eval.py")
    documented = b'class Score:\n    """Ranking score."""\n    def calc(self):\n        return 1\n'

    chunks = split_source(source, documented)
    assert chunks[0].metadata["citation"] == "[code: eval.py:1-2]"
    assert chunks[0].page_content == 'class Score:\n    """Ranking score."""'

    monkeypatch.setattr(knowledge_sources, "_MAX_CHUNK_BYTES", 40)
    long_method = b"class Score:\n    def calculate_overly_long_metric_name(self):\n        return 1\n"
    chunks = split_source(source, long_method)
    assert chunks
    assert all(chunk.page_content.strip() != "class Score:" for chunk in chunks)


def test_repository_discovery_filters_nonsource_artifacts(tmp_path):
    code = tmp_path / "code"
    for filename in ["train.py", "configs/config.yaml", "fit.sh", "weights/save.py", "data/transform.py", "model.pth"]:
        path = code / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    assert {source.file_path for source in iter_sources(tmp_path / "kb", code)} == {
        "train.py", "configs/config.yaml", "fit.sh",
    }


def test_ocr_sidecar_requires_matching_original_pdf(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    stream = BytesIO()
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(stream)
    content = stream.getvalue()
    path = tmp_path / "paper.pdf"
    sidecar = ocr_sidecar_path(path)
    source = SourceFile(path, "paper", "paper.pdf")

    sidecar.write_text(json.dumps({
        "pdf_md5": md5(content, usedforsecurity=False).hexdigest(),
        "pages": ["1Approach\nText from the original page."],
    }), encoding="utf-8")
    monkeypatch.setattr(knowledge_sources, "_ocr_pages", lambda *_: iter([(0, "Fresh OCR")]))

    document, = split_source(source, content)
    assert "from the original page" in document.page_content
    assert document.metadata["citation"] == "[paper: paper.pdf:p1 > 1 Approach]"

    sidecar.write_text(json.dumps({"pdf_md5": "wrong", "pages": ["Stale transcription"]}), encoding="utf-8")
    document, = split_source(source, content)
    assert document.page_content == "Fresh OCR"
