"""Discover local knowledge sources and split them into citable passages."""

import argparse
import ast
import json
import os
import re
import sys
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import md5
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document

if TYPE_CHECKING:
    from pypdf import PdfReader

_TEXT_SUFFIXES = {".md", ".rst"}
_CODE_SUFFIXES = {".py", ".yaml", ".sh"}
_CODE_EXCLUDED_DIRS = {
    "artifacts", "cache", "checkpoint", "checkpoints", "data", "dataset", "datasets", "log", "logs",
    "output", "outputs", "runs", "venv", "wandb", "weight", "weights", "__pycache__",
}
_MAX_CHUNK_BYTES = 1300
_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*$")
_MD_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_RST_ADORNMENT = re.compile(r"^([=\-`:'\"~^_*+#.<>])\1{2,}$")
_PDF_HEADING = re.compile(
    r"^([1-9]\d?|[A-Z])((?:\.[1-9]\d?){0,3})(\.?\s+|(?=[A-Z]))([^\W\d_].{1,100})$"
)
_PDF_UNNUMBERED_HEADINGS = {
    "abstract", "acknowledgments", "acknowledgements", "appendix", "introduction", "references",
}
_PYTHON_SYMBOLS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_CLASS_DECLARATION = re.compile(r"\s*class\s+[^\n#]+:\s*(?:#.*)?")


@dataclass(frozen=True)
class SourceFile:
    """Store the real path and the stable path relative to its source root."""

    path: Path
    source_type: str
    file_path: str


def _raise_scan_error(error: OSError) -> None:
    raise error


def _source_files(root: Path, source_type: str, suffixes: set[str]) -> Iterator[SourceFile]:
    if not root.exists():
        return
    if not root.is_dir():
        raise NotADirectoryError(root)

    root = root.resolve()
    for directory, subdirs, filenames in os.walk(root, onerror=_raise_scan_error, followlinks=False):
        parent = Path(directory)
        subdirs[:] = sorted(
            name for name in subdirs
            if not name.startswith(".")
            and not (source_type == "code" and name.casefold() in _CODE_EXCLUDED_DIRS)
            and not (child := parent / name).is_symlink()
            and child.resolve() == child
        )
        for name in sorted(filenames):
            path = parent / name
            if name.startswith(".") or path.suffix.lower() not in suffixes or path.is_symlink() or not path.is_file():
                continue
            yield SourceFile(path, source_type, path.relative_to(root).as_posix())


def iter_sources(
    knowledge_base: Path, tiger_repo: Path | None, legacy_notes: Path | None = None
) -> Iterator[SourceFile]:
    """Find supported files under the configured local roots."""
    notes = list(_source_files(knowledge_base / "notes", "note", _TEXT_SUFFIXES))
    yield from notes
    if not notes and legacy_notes is not None:
        yield from _source_files(legacy_notes, "note", _TEXT_SUFFIXES)
    yield from _source_files(knowledge_base / "recbole_eval", "recbole", _TEXT_SUFFIXES)
    yield from _source_files(knowledge_base / "paper", "paper", {".pdf"})
    if tiger_repo is not None:
        if not tiger_repo.is_dir():
            raise NotADirectoryError(tiger_repo)
        yield from _source_files(tiger_repo, "code", _CODE_SUFFIXES)


def _line_parts(line: str) -> Iterator[str]:
    while len(line.encode("utf-8")) > _MAX_CHUNK_BYTES:
        part = line.encode("utf-8")[:_MAX_CHUNK_BYTES].decode("utf-8", errors="ignore")
        boundary = part.rfind(" ") + 1
        if boundary > len(part) // 2:
            part = part[:boundary]
        yield part
        line = line[len(part):]
    yield line


def _line_chunks(lines: list[str], start: int, stop: int) -> Iterator[tuple[str, int, int]]:
    """Keep 1-based inclusive line coordinates while bounding passage size."""
    pending: list[tuple[int, str]] = []
    size = 0
    for index in range(start, stop):
        for part in _line_parts(lines[index]):
            cost = len(part.encode("utf-8")) + bool(pending)
            if size + cost > _MAX_CHUNK_BYTES and pending:
                yield from _flush_lines(pending)
                pending = []
                size = 0
                cost = len(part.encode("utf-8"))
            pending.append((index + 1, part))
            size += cost
    yield from _flush_lines(pending)


def _flush_lines(lines: list[tuple[int, str]]) -> Iterator[tuple[str, int, int]]:
    content = [(index, line) for index, line in enumerate(lines) if line[1].strip()]
    if content:
        first, last = content[0][0], content[-1][0]
        yield "\n".join(text for _, text in lines[first:last + 1]), lines[first][0], lines[last][0]


def _markdown_headings(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    fence = ""
    preceding_text = False
    for index, line in enumerate(lines):
        marker = _MD_FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
        elif match := _ATX_HEADING.match(line):
            title = re.sub(r"\s+#+$", "", match[2]).strip()
            yield index, len(match[1]), title
        elif preceding_text and re.fullmatch(r" {0,3}(=+|-+)\s*", line):
            yield index - 1, 1 if line.strip().startswith("=") else 2, lines[index - 1].strip()
        else:
            preceding_text = bool(line.strip()) and not line.startswith((" ", "\t", "#", "- ", ">"))
            continue
        preceding_text = False


def _rst_headings(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    levels: dict[tuple[str, bool], int] = {}
    index = 0
    while index + 1 < len(lines):
        first = lines[index].rstrip()
        second = lines[index + 1].rstrip()
        # RST distinguishes overline-and-underline titles from underline-only titles.
        overline = bool(
            index + 2 < len(lines) and _RST_ADORNMENT.fullmatch(first)
            and first == lines[index + 2].rstrip() and second.strip()
        )
        title, rule = (second, first) if overline else (first, second)
        if (title and not title.startswith((" ", "\t", ".."))
                and not _RST_ADORNMENT.fullmatch(title)
                and _RST_ADORNMENT.fullmatch(rule) and len(rule) >= len(title)):
            level = levels.setdefault((rule[0], overline), len(levels) + 1)
            yield index, level, title
            index += 3 if overline else 2
        else:
            index += 1


def _section_ranges(
    headings: Iterator[tuple[int, int, str]], stop: int
) -> Iterator[tuple[str, int, int]]:
    current = 0
    parents: list[tuple[int, str]] = []
    for start, level, label in headings:
        if current < start:
            yield " > ".join(title for _, title in parents), current, start
        while parents and parents[-1][0] >= level:
            parents.pop()
        parents.append((level, label))
        current = start
    if current < stop:
        yield " > ".join(title for _, title in parents), current, stop


def _child_symbols(node: ast.AST) -> Iterator[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _PYTHON_SYMBOLS):
            yield child
        else:
            yield from _child_symbols(child)


def _symbol_ranges(
    node: ast.AST, lines: list[str], start: int, stop: int, symbol: str = ""
) -> Iterator[tuple[str, int, int]]:
    current = start
    for child in sorted(_child_symbols(node), key=lambda item: item.lineno):
        first = min((decorator.lineno for decorator in child.decorator_list), default=child.lineno) - 1
        last = child.end_lineno or child.lineno
        if current < first:
            if (
                isinstance(node, ast.ClassDef)
                and current == start
                and not any(
                    line.strip() and not line.lstrip().startswith("#")
                    for line in lines[node.lineno:first]
                )
            ):
                # A bare class header is useful as context for its first member.
                first = current
            else:
                yield symbol or "<module>", current, first
        qualified = f"{symbol}.{child.name}" if symbol else child.name
        yield from _symbol_ranges(child, lines, first, last, qualified)
        current = last
    if current < stop:
        yield symbol or "<module>", current, stop


def _text_documents(source: SourceFile, content: bytes, metadata: dict[str, str]) -> Iterator[Document]:
    suffix = source.path.suffix.lower()
    if suffix == ".py":
        encoding, _ = tokenize.detect_encoding(BytesIO(content).readline)
        text = content.decode(encoding)
    else:
        text = content.decode("utf-8-sig")

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if source.source_type == "code":
        if suffix == ".py":
            try:
                tree = ast.parse(text, filename=source.file_path)
            except SyntaxError:
                tree = ast.Module(body=[], type_ignores=[])
            ranges = _symbol_ranges(tree, lines, 0, len(lines))
        else:
            ranges = iter([("<file>", 0, len(lines))])
    else:
        headings = _markdown_headings(lines) if suffix == ".md" else _rst_headings(lines)
        ranges = _section_ranges(headings, len(lines))

    file_path = source.file_path
    for label, start, stop in ranges:
        chunks = list(_line_chunks(lines, start, stop))
        for passage, first_line, last_line in chunks:
            if suffix == ".py" and first_line == last_line and _CLASS_DECLARATION.fullmatch(passage):
                continue
            coordinates = {"start_line": first_line, "end_line": last_line}
            if source.source_type == "code":
                location = {"symbol": label, "citation": f"[code: {file_path}:{first_line}-{last_line}]"}
            else:
                trail = f" > {label}" if label else ""
                if not label or source.source_type == "recbole" or len(chunks) > 1:
                    trail += f":{first_line}-{last_line}"
                location = {"section": label, "citation": f"[{source.source_type}: {file_path}{trail}]"}
            yield Document(page_content=passage, metadata={**metadata, **location, **coordinates})


def _pdf_headings(lines: list[str], in_appendix: bool = False) -> Iterator[tuple[int, int, str]]:
    for index, line in enumerate(lines):
        title = " ".join(line.split())
        if title.casefold() in _PDF_UNNUMBERED_HEADINGS:
            in_appendix |= title.casefold() in {"references", "appendix"}
            yield index, 1, title
        elif (in_appendix and index and re.fullmatch(r"[A-Z]", lines[index - 1].strip())
                and re.fullmatch(r"[A-Z][^.:;,]{2,70}", title)):
            heading = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", title)
            yield index - 1, 1, f"{lines[index - 1].strip()} {heading}"
        elif match := _PDF_HEADING.fullmatch(title):
            label = match[4]
            if match[1].isalpha() and not in_appendix:
                continue
            if label[0].islower() or title.endswith((".", ":", ";", ",")):
                continue
            # OCR can join a section number and title, or words in a bold title.
            if not match[3]:
                if match[1].isalpha() and not label[1].islower():
                    continue
                label = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2,})", " ", label)
            yield index, 1 + match[2].count("."), f"{match[1]}{match[2]} {label}"


def ocr_sidecar_path(path: Path) -> Path:
    """Return the reusable OCR transcription path adjacent to a PDF."""
    return path.with_suffix(".ocr.json")


def _pdf_digest(content: bytes) -> str:
    return md5(content, usedforsecurity=False).hexdigest()


def _load_ocr_sidecar(path: Path, content: bytes, count: int) -> list[str] | None:
    try:
        record = json.loads(ocr_sidecar_path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict) or record.get("pdf_md5") != _pdf_digest(content):
        return None
    pages = record.get("pages")
    if (isinstance(pages, list) and len(pages) == count
            and all(isinstance(text, str) for text in pages) and any(text.strip() for text in pages)):
        return pages
    return None


def _ocr_pages(content: bytes, missing: list[int]) -> Iterator[tuple[int, str]]:
    try:
        import pypdfium2
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as error:
        raise ValueError(
            "PDF pages have no text layer and no matching OCR transcription. "
            "Install the `ocr` optional dependencies to recognize them locally."
        ) from error

    recognize = RapidOCR(det_limit_side_len=1600, intra_op_num_threads=2, inter_op_num_threads=1)
    with pypdfium2.PdfDocument(content) as rendered:
        for index in missing:
            page = rendered[index]
            try:
                bitmap = page.render(scale=min(3, 1650 / page.get_width()))
                try:
                    image = bitmap.to_pil()
                    lines, _ = recognize(image)
                    yield index, "\n".join(text for _, text, _ in lines or [])
                finally:
                    bitmap.close()
            finally:
                page.close()


def _read_pdf_pages(reader: "PdfReader", content: bytes) -> list[str]:
    pages = [page.extract_text() or "" for page in reader.pages]
    missing = [index for index, page in enumerate(pages) if not page.strip()]
    if missing:
        for index, text in _ocr_pages(content, missing):
            pages[index] = text
    return pages


def write_ocr_sidecar(path: Path) -> Path:
    """Persist ordered page text with a digest of the exact original PDF."""
    from pypdf import PdfReader

    content = path.read_bytes()
    reader = PdfReader(BytesIO(content))
    destination = ocr_sidecar_path(path)
    pages = _load_ocr_sidecar(path, content, len(reader.pages))
    if pages is not None:
        return destination
    pages = _read_pdf_pages(reader, content)
    if not any(text.strip() for text in pages):
        raise ValueError(f"PDF has no readable text: {path.name}")
    payload = {"pdf_md5": _pdf_digest(content), "pages": pages}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _outline_titles(reader: "PdfReader") -> dict[int, list[tuple[int, str]]]:
    titles: dict[int, list[tuple[int, str]]] = {}

    def collect(entries: list[Any], parent: list[tuple[int, str]]) -> None:
        trail = parent
        for entry in entries:
            if isinstance(entry, list):
                collect(entry, trail)
            else:
                trail = [*parent, (len(parent) + 1, entry.title)]
                page = reader.get_destination_page_number(entry)
                if page is not None and page >= 0:
                    titles.setdefault(page + 1, trail)

    collect(reader.outline, [])
    return titles


def _pdf_documents(source: SourceFile, content: bytes, metadata: dict[str, str]) -> Iterator[Document]:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(content))
    outline = _outline_titles(reader)
    sidecar_pages = _load_ocr_sidecar(source.path, content, len(reader.pages))
    pages = sidecar_pages if sidecar_pages is not None else _read_pdf_pages(reader, content)
    parents: list[tuple[int, str]] = []
    in_appendix = False
    for page, text in enumerate(pages, start=1):
        lines = text.splitlines()
        headings = list(_pdf_headings(lines, in_appendix=in_appendix))
        in_appendix |= any(title.casefold() in {"references", "appendix"} for _, _, title in headings)
        if not headings and page in outline:
            parents = outline[page].copy()

        def page_ranges() -> Iterator[tuple[str, int, int]]:
            start = 0
            for line, level, title in headings:
                if start < line:
                    yield " > ".join(part for _, part in parents), start, line
                while parents and parents[-1][0] >= level:
                    parents.pop()
                parents.append((level, title))
                start = line
            yield " > ".join(part for _, part in parents), start, len(lines)

        for section, first, last in page_ranges():
            trail = f" > {section}" if section else ""
            citation = f"[paper: {source.file_path}:p{page}{trail}]"
            for passage, _, _ in _line_chunks(lines, first, last):
                yield Document(
                    page_content=passage,
                    metadata={**metadata, "page": page, "section": section, "citation": citation},
                )


def split_source(source: SourceFile, content: bytes) -> list[Document]:
    """Convert source bytes into passages with stable, human-readable citations."""
    metadata = {"source_type": source.source_type, "file_path": source.file_path, "source": source.path.name}
    if source.source_type == "paper":
        documents = list(_pdf_documents(source, content, metadata))
        if not documents:
            raise ValueError(f"PDF has no extractable text: {source.file_path}")
        return documents
    return list(_text_documents(source, content, metadata))


def main() -> None:
    """Generate a reusable local OCR transcription for a PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-paper", type=Path, required=True, help="PDF to transcribe locally")
    args = parser.parse_args()
    sys.stdout.write(f"{write_ocr_sidecar(args.ocr_paper)}\n")


if __name__ == "__main__":
    main()
