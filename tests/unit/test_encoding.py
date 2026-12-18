"""Windows defaults text files to cp1252, Linux/macOS to UTF-8. Every text-mode file call must therefore
name its encoding, or non-ASCII text (e.g. '·' from a PDF) corrupts stored data on Windows."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from src.config.app_config import VectorStoreConfig
from src.core.models import Chunk
from src.vector_store import create_vector_store

ROOT = Path(__file__).resolve().parents[2]
NON_FILE_OPEN = {"pymupdf", "fitz", "Image", "PILImage", "zipfile", "webbrowser", "os"}


def _is_binary(call: ast.Call, mode_index: int = 1) -> bool:
    modes = [a for a in call.args[mode_index:mode_index + 1] if isinstance(a, ast.Constant)] + [
        k.value for k in call.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
    return any(isinstance(m.value, str) and "b" in m.value for m in modes)


def _violations(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        f, kws = node.func, {k.arg for k in node.keywords}
        if isinstance(f, ast.Name) and f.id == "open":
            ok = "encoding" in kws or len(node.args) >= 4 or _is_binary(node)
        elif isinstance(f, ast.Attribute) and f.attr == "fdopen":
            ok = "encoding" in kws or _is_binary(node)
        elif isinstance(f, ast.Attribute) and f.attr == "open" and not (
                isinstance(f.value, ast.Name) and f.value.id in NON_FILE_OPEN):
            ok = "encoding" in kws or _is_binary(node, mode_index=0)  # Path.open(mode, ...)
        elif isinstance(f, ast.Attribute) and f.attr == "read_text":
            ok = "encoding" in kws or len(node.args) >= 1
        elif isinstance(f, ast.Attribute) and f.attr == "write_text":
            ok = "encoding" in kws or len(node.args) >= 2
        else:
            continue
        if not ok:
            out.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    return out


def test_every_text_file_call_names_its_encoding():
    bad = [v for d in ("src", "api", "ui", "scripts") for p in (ROOT / d).rglob("*.py") for v in _violations(p)]
    assert not bad, f"text-mode file calls without encoding= (breaks on Windows): {bad}"


def test_non_ascii_text_roundtrips_and_files_are_utf8(tmp_path):
    cfg = VectorStoreConfig(backend="faiss")
    store = create_vector_store(cfg, "m", root=tmp_path)
    text = "Dose 5 mg · café · 中文 · “quoted”"
    store.add([Chunk(id="c1", document_id="d", text=text, source="a.pdf", page_num=1)], np.eye(4)[:1].tolist())
    for name in ("records.json", "manifest.json"):
        (tmp_path / "faiss" / name).read_bytes().decode("utf-8")  # must be valid UTF-8
    assert create_vector_store(cfg, "m", root=tmp_path).get_all()[0].text == text


def test_legacy_cp1252_records_file_is_still_readable(tmp_path):
    cfg = VectorStoreConfig(backend="faiss")
    store = create_vector_store(cfg, "m", root=tmp_path)
    store.add([Chunk(id="c1", document_id="d", text="a · b", source="a.pdf", page_num=1)], np.eye(4)[:1].tolist())
    rec = tmp_path / "faiss" / "records.json"
    rec.write_bytes(rec.read_bytes().decode("utf-8").encode("cp1252"))  # what the buggy build wrote on Windows
    reopened = create_vector_store(cfg, "m", root=tmp_path)
    assert reopened.get_all()[0].text == "a · b"
    reopened.add([Chunk(id="c2", document_id="d", text="x", source="a.pdf", page_num=1)], np.eye(4)[1:2].tolist())
    rec.read_bytes().decode("utf-8")  # rewritten as UTF-8 on the next mutation
