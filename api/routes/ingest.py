from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from api.schemas.ingest import DeleteResponse, IngestBatchResponse, IngestResponse
from api.security import current_user
from src.app_state import get_pipeline
from src.config.settings import settings
from src.monitoring.logger import logger

router = APIRouter(prefix="/ingest", tags=["ingestion"], dependencies=[Depends(current_user)])

ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
_SAFE = re.compile(r"[^A-Za-z0-9._ -]")


def safe_filename(name: str | None) -> str:
    base = _SAFE.sub("_", Path(name or "upload").name).strip(" .") or "upload"
    return base[:120]


async def save_upload(f: UploadFile, dest: Path, max_bytes: int) -> None:
    """Stream to disk with a hard size cap; validates PDF magic bytes."""
    size = 0
    first = b""
    with dest.open("wb") as out:
        while chunk := await f.read(1 << 20):
            if not first:
                first = chunk[:8]
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, f"{f.filename}: exceeds the {settings.MAX_UPLOAD_MB} MB limit")
            out.write(chunk)
    if size == 0:
        raise HTTPException(400, f"{f.filename}: file is empty")
    if dest.suffix.lower() == ".pdf" and not first.startswith(b"%PDF-"):
        raise HTTPException(400, f"{f.filename}: not a valid PDF file")


@router.post("/upload", response_model=IngestBatchResponse)
async def upload_files(
    files: list[UploadFile] = File(..., description="PDF (or .txt/.md) files to ingest"),
    replace: bool = False,
):
    if len(files) > settings.MAX_UPLOAD_FILES:
        raise HTTPException(413, f"At most {settings.MAX_UPLOAD_FILES} files per request")
    pipeline = get_pipeline()
    tmpdir = Path(tempfile.mkdtemp())
    results: list[IngestResponse] = []
    try:
        paths: list[Path] = []
        for f in files:
            name = safe_filename(f.filename)
            if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
                raise HTTPException(415, f"{name}: unsupported type (allowed: PDF, TXT, MD)")
            dest = tmpdir / name
            await save_upload(f, dest, settings.MAX_UPLOAD_MB * 1024 * 1024)
            paths.append(dest)
        for path in paths:
            r = await pipeline.ingest_pdf(str(path), replace=replace)
            results.append(IngestResponse(**r.model_dump()))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    logger.info("Batch upload completed", files=len(results))
    return IngestBatchResponse(results=results)


@router.delete("/clear", response_model=DeleteResponse)
async def clear_data():
    get_pipeline().clear()
    return DeleteResponse()


@router.get("/stats")
async def get_stats():
    return get_pipeline().get_stats()
