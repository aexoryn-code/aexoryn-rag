# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Document Ingestion Router.

Endpoints:
  POST   /ingest/upload         — Upload and ingest a single document
  POST   /ingest/upload/batch   — Upload and ingest multiple documents
  POST   /ingest/url            — Ingest a document from a URL
  GET    /ingest/documents      — List ingested documents (paginated)
  GET    /ingest/documents/{id} — Get document details
  DELETE /ingest/documents/{id} — Delete a document and its vectors
  GET    /ingest/jobs/{job_id}  — Check ingestion job status
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import List, Optional

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.models.database import Document, User, get_db
from aexoryn_rag.models.schemas import (
    DocumentIngestRequest,
    DocumentListResponse,
    DocumentResponse,
    DocumentStatus,
    IngestJobResponse,
    SuccessResponse,
)
from aexoryn_rag.observability import get_logger
from aexoryn_rag.security import (
    get_current_user,
    require_editor_or_above,
    validate_file_size,
    validate_file_type,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/ingest", tags=["Document Ingestion"])


# ---------------------------------------------------------------------------
# Dependency: get DocumentIngestor from app state
# ---------------------------------------------------------------------------


def get_ingestor(request: Request):
    """Retrieve the DocumentIngestor instance from FastAPI app state."""
    ingestor = getattr(request.app.state, "ingestor", None)
    if ingestor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion service not available. Check server logs.",
        )
    return ingestor


# In-memory job tracker (replace with Redis/DB in production)
_job_status: dict[str, IngestJobResponse] = {}


# ---------------------------------------------------------------------------
# Background Task
# ---------------------------------------------------------------------------


async def _run_ingestion_job(
    job_id: str,
    content: bytes,
    filename: str,
    owner_id: str,
    ingestor,
    db_factory,
    collection: str,
    title: Optional[str],
    tags: List[str],
    language: str,
    extra_metadata: dict,
) -> None:
    """Background task that runs the ingestion pipeline and updates job status."""
    _job_status[job_id].status = DocumentStatus.PROCESSING

    async with db_factory() as db:
        try:
            result = await ingestor.ingest(
                content=content,
                filename=filename,
                owner_id=owner_id,
                db=db,
                collection=collection,
                title=title,
                tags=tags,
                language=language,
                extra_metadata=extra_metadata,
            )
            if result.success:
                _job_status[job_id].status = DocumentStatus.INDEXED
                _job_status[job_id].document_id = uuid.UUID(result.document_id)
                _job_status[job_id].message = f"Successfully indexed {result.chunk_count} chunks."
                _job_status[job_id].progress = 1.0
            else:
                _job_status[job_id].status = DocumentStatus.FAILED
                _job_status[job_id].message = result.error or "Unknown error"
        except Exception as exc:
            _job_status[job_id].status = DocumentStatus.FAILED
            _job_status[job_id].message = str(exc)
            logger.error("ingestion_job_failed", job_id=job_id, error=str(exc))


# ---------------------------------------------------------------------------
# Upload Single Document
# ---------------------------------------------------------------------------


@router.post(
    "/upload",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and ingest a document",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(..., description="Document file to ingest"),
    collection: str = Form("default"),
    title: Optional[str] = Form(None),
    tags: str = Form(""),
    language: str = Form("en"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_editor_or_above),
    settings: Settings = Depends(get_settings),
) -> IngestJobResponse:
    """
    Upload a document file for ingestion into the RAG vector store.

    Accepted formats: PDF, DOCX, TXT, Markdown, HTML, CSV.
    Processing is asynchronous — use the returned job_id to poll status.
    """
    # Validate
    validate_file_type(file.filename, settings)
    content = await file.read()
    validate_file_size(len(content), settings)

    ingestor = get_ingestor(request)
    job_id = str(uuid.uuid4())
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]

    job = IngestJobResponse(
        job_id=job_id,
        document_id=uuid.uuid4(),  # placeholder until actual doc created
        status=DocumentStatus.PENDING,
        message="Queued for processing.",
        progress=0.0,
        created_at=datetime.now(tz=timezone.utc),
    )
    _job_status[job_id] = job

    background_tasks.add_task(
        _run_ingestion_job,
        job_id=job_id,
        content=content,
        filename=file.filename,
        owner_id=str(current_user.id),
        ingestor=ingestor,
        db_factory=request.app.state.db_factory,
        collection=collection,
        title=title,
        tags=tag_list,
        language=language,
        extra_metadata={},
    )

    logger.info(
        "ingestion_job_queued",
        job_id=job_id,
        filename=file.filename,
        user_id=str(current_user.id),
    )
    return job


# ---------------------------------------------------------------------------
# Upload Batch
# ---------------------------------------------------------------------------


@router.post(
    "/upload/batch",
    response_model=List[IngestJobResponse],
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and ingest multiple documents",
)
async def upload_batch(
    background_tasks: BackgroundTasks,
    request: Request,
    files: List[UploadFile] = File(..., description="Documents to ingest"),
    collection: str = Form("default"),
    language: str = Form("en"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_editor_or_above),
    settings: Settings = Depends(get_settings),
) -> List[IngestJobResponse]:
    """Upload up to 20 documents at once. Each is processed independently."""
    if len(files) > 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Maximum 20 files per batch request.",
        )

    ingestor = get_ingestor(request)
    jobs: List[IngestJobResponse] = []

    for file in files:
        validate_file_type(file.filename, settings)
        content = await file.read()
        validate_file_size(len(content), settings)

        job_id = str(uuid.uuid4())
        job = IngestJobResponse(
            job_id=job_id,
            document_id=uuid.uuid4(),
            status=DocumentStatus.PENDING,
            message="Queued for processing.",
            progress=0.0,
            created_at=datetime.now(tz=timezone.utc),
        )
        _job_status[job_id] = job
        jobs.append(job)

        background_tasks.add_task(
            _run_ingestion_job,
            job_id=job_id,
            content=content,
            filename=file.filename,
            owner_id=str(current_user.id),
            ingestor=ingestor,
            db_factory=request.app.state.db_factory,
            collection=collection,
            title=None,
            tags=[],
            language=language,
            extra_metadata={},
        )

    return jobs


# ---------------------------------------------------------------------------
# Ingest from URL
# ---------------------------------------------------------------------------


@router.post(
    "/url",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Ingest a document from a URL",
)
async def ingest_from_url(
    background_tasks: BackgroundTasks,
    request: Request,
    url: str = Form(...),
    collection: str = Form("default"),
    title: Optional[str] = Form(None),
    language: str = Form("en"),
    current_user: User = Depends(require_editor_or_above),
    settings: Settings = Depends(get_settings),
) -> IngestJobResponse:
    """Fetch and ingest a publicly accessible document from a URL (HTML, PDF)."""
    ingestor = get_ingestor(request)
    job_id = str(uuid.uuid4())

    async def _fetch_and_ingest():
        _job_status[job_id].status = DocumentStatus.PROCESSING
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()

            filename = url.split("/")[-1].split("?")[0] or "document.html"
            if not ("." in filename):
                content_type = resp.headers.get("content-type", "")
                filename = "page.html" if "html" in content_type else "document"

            async with request.app.state.db_factory() as db:
                result = await ingestor.ingest(
                    content=resp.content,
                    filename=filename,
                    owner_id=str(current_user.id),
                    db=db,
                    collection=collection,
                    title=title or url,
                    language=language,
                    extra_metadata={"source_url": url},
                )
            if result.success:
                _job_status[job_id].status = DocumentStatus.INDEXED
                _job_status[job_id].document_id = uuid.UUID(result.document_id)
                _job_status[job_id].message = f"Indexed {result.chunk_count} chunks."
                _job_status[job_id].progress = 1.0
            else:
                _job_status[job_id].status = DocumentStatus.FAILED
                _job_status[job_id].message = result.error or "Unknown error"
        except Exception as exc:
            _job_status[job_id].status = DocumentStatus.FAILED
            _job_status[job_id].message = str(exc)

    job = IngestJobResponse(
        job_id=job_id,
        document_id=uuid.uuid4(),
        status=DocumentStatus.PENDING,
        message="Queued for URL ingestion.",
        progress=0.0,
        created_at=datetime.now(tz=timezone.utc),
    )
    _job_status[job_id] = job
    background_tasks.add_task(_fetch_and_ingest)
    return job


# ---------------------------------------------------------------------------
# Job Status
# ---------------------------------------------------------------------------


@router.get(
    "/jobs/{job_id}",
    response_model=IngestJobResponse,
    summary="Check ingestion job status",
)
async def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
) -> IngestJobResponse:
    job = _job_status.get(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found.",
        )
    return job


# ---------------------------------------------------------------------------
# List Documents
# ---------------------------------------------------------------------------


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List ingested documents",
)
async def list_documents(
    collection: Optional[str] = Query(None),
    doc_status: Optional[DocumentStatus] = Query(None, alias="status"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentListResponse:
    """List all documents owned by the current user, with optional filters."""
    query = select(Document).where(Document.owner_id == current_user.id)

    if collection:
        query = query.where(Document.collection == collection)
    if doc_status:
        query = query.where(Document.status == doc_status.value)

    # Count total
    from sqlalchemy import func
    count_q = select(func.count()).select_from(
        query.subquery()
    )
    total_result = await db.execute(count_q)
    total = total_result.scalar() or 0

    # Paginate
    offset = (page - 1) * page_size
    query = query.order_by(Document.created_at.desc()).offset(offset).limit(page_size)
    result = await db.execute(query)
    docs = result.scalars().all()

    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


# ---------------------------------------------------------------------------
# Get Document
# ---------------------------------------------------------------------------


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details",
)
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentResponse.model_validate(doc)


# ---------------------------------------------------------------------------
# Delete Document
# ---------------------------------------------------------------------------


@router.delete(
    "/documents/{document_id}",
    response_model=SuccessResponse,
    summary="Delete a document and its vectors",
)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_editor_or_above),
) -> SuccessResponse:
    """Permanently delete a document from Postgres and Qdrant."""
    ingestor = get_ingestor(request)
    deleted = await ingestor.delete_document(str(document_id), db)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return SuccessResponse(message="Document deleted successfully.")
