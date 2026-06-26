from __future__ import annotations

import os
import shutil
import tempfile

from fastapi import APIRouter, File, UploadFile

from api.schemas.ingest import DeleteResponse, IngestBatchResponse, IngestResponse
from src.app_state import get_pipeline
from src.monitoring.logger import logger

router = APIRouter(prefix="/ingest", tags=["ingestion"])


@router.post("/upload", response_model=IngestBatchResponse)
async def upload_files(
    files: list[UploadFile] = File(..., description="PDF files to ingest"),
):
    pipeline = get_pipeline()
    results = []
    tmpdir = tempfile.mkdtemp()

    try:
        for f in files:
            path = os.path.join(tmpdir, f.filename)
            with open(path, "wb") as buf:
                buf.write(await f.read())

        pdf_paths = [
            os.path.join(tmpdir, f.filename)
            for f in files
        ]

        for path in pdf_paths:
            result = await pipeline.ingest_pdf(path)
            results.append(IngestResponse(
                document_id=result.document_id,
                filename=result.filename,
                status=result.status,
                pages=result.pages,
                images=result.images,
                chunks=result.chunks,
                total_tokens=result.total_tokens,
                message=result.message,
                latency_ms=result.latency_ms,
            ))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    logger.info("Batch upload completed", files=len(results))
    return IngestBatchResponse(results=results)


@router.delete("/clear", response_model=DeleteResponse)
async def clear_data():
    pipeline = get_pipeline()
    pipeline.clear()
    return DeleteResponse()


@router.get("/stats")
async def get_stats():
    pipeline = get_pipeline()
    return pipeline.get_stats()
