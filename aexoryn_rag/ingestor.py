# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Document Ingestion Pipeline.

Handles end-to-end ingestion:
  PDF / DOCX / TXT / Markdown / HTML / CSV
  → Text Extraction → Preprocessing → Semantic Chunking
  → Embedding (Dense + Sparse) → Qdrant Storage → Postgres Metadata
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.chunker import TextChunk, create_chunker
from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.embedder import EmbeddingService
from aexoryn_rag.models.database import Document, DocumentChunk
from aexoryn_rag.observability import Timer, get_logger, record_document_ingest

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Extracted Document Dataclass
# ---------------------------------------------------------------------------


@dataclass
class ExtractedDocument:
    """Raw text extracted from a source file, with page-level metadata."""

    title: str
    filename: str
    file_type: str
    file_size_bytes: int
    file_hash: str
    pages: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    language: str = "en"

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.get("text", "") for p in self.pages if p.get("text"))


# ---------------------------------------------------------------------------
# Text Extractors
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_pdf(content: bytes, filename: str) -> ExtractedDocument:
    """Extract text from a PDF using pypdf with page-level metadata."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_number": i + 1, "text": text.strip()})

    title = filename.replace(".pdf", "").replace("_", " ").title()
    meta = reader.metadata or {}
    doc_title = meta.get("/Title", title) or title

    return ExtractedDocument(
        title=str(doc_title),
        filename=filename,
        file_type="pdf",
        file_size_bytes=len(content),
        file_hash=_sha256(content),
        pages=pages,
        metadata={
            "author": str(meta.get("/Author", "")),
            "creator": str(meta.get("/Creator", "")),
            "total_pages": len(reader.pages),
        },
    )


def _extract_docx(content: bytes, filename: str) -> ExtractedDocument:
    """Extract text from a DOCX file preserving paragraph and heading structure."""
    import docx

    doc = docx.Document(io.BytesIO(content))
    pages = []
    current_section = ""
    buffer: List[str] = []

    for para in doc.paragraphs:
        if para.style.name.startswith("Heading"):
            if buffer:
                pages.append({"page_number": len(pages) + 1, "text": "\n".join(buffer), "section": current_section})
                buffer = []
            current_section = para.text
        elif para.text.strip():
            buffer.append(para.text.strip())

    if buffer:
        pages.append({"page_number": len(pages) + 1, "text": "\n".join(buffer), "section": current_section})

    title = filename.replace(".docx", "").replace("_", " ").title()
    core_props = doc.core_properties
    doc_title = core_props.title or title

    return ExtractedDocument(
        title=doc_title,
        filename=filename,
        file_type="docx",
        file_size_bytes=len(content),
        file_hash=_sha256(content),
        pages=pages,
        metadata={
            "author": core_props.author or "",
            "created": str(core_props.created) if core_props.created else "",
        },
    )


def _extract_text(content: bytes, filename: str) -> ExtractedDocument:
    """Extract plain text or Markdown files."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        import chardet
        enc = chardet.detect(content)["encoding"] or "latin-1"
        text = content.decode(enc, errors="replace")

    title = Path(filename).stem.replace("_", " ").title()
    return ExtractedDocument(
        title=title,
        filename=filename,
        file_type=Path(filename).suffix.lstrip("."),
        file_size_bytes=len(content),
        file_hash=_sha256(content),
        pages=[{"page_number": 1, "text": text}],
    )


def _extract_html(content: bytes, filename: str) -> ExtractedDocument:
    """Extract and clean text from HTML documents."""
    from bs4 import BeautifulSoup

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1", errors="replace")

    soup = BeautifulSoup(text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = title_tag.get_text().strip() if title_tag else filename

    # Collect paragraphs and headings
    sections: List[str] = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td"]):
        t = tag.get_text(separator=" ").strip()
        if t:
            sections.append(t)

    return ExtractedDocument(
        title=title,
        filename=filename,
        file_type="html",
        file_size_bytes=len(content),
        file_hash=_sha256(content),
        pages=[{"page_number": 1, "text": "\n".join(sections)}],
    )


def _extract_csv(content: bytes, filename: str) -> ExtractedDocument:
    """Convert CSV to a textual representation for embedding."""
    import csv

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1", errors="replace")

    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return _extract_text(content, filename)

    headers = rows[0]
    lines: List[str] = []
    for row in rows[1:]:
        pairs = [f"{h}: {v}" for h, v in zip(headers, row) if v.strip()]
        if pairs:
            lines.append(", ".join(pairs))

    title = Path(filename).stem.replace("_", " ").title()
    return ExtractedDocument(
        title=title,
        filename=filename,
        file_type="csv",
        file_size_bytes=len(content),
        file_hash=_sha256(content),
        pages=[{"page_number": 1, "text": "\n".join(lines)}],
        metadata={"rows": len(rows) - 1, "columns": len(headers)},
    )


def extract_document(content: bytes, filename: str) -> ExtractedDocument:
    """
    Route to the appropriate extractor based on file extension.

    Raises ValueError for unsupported types.
    """
    ext = Path(filename).suffix.lower()
    extractors = {
        ".pdf": _extract_pdf,
        ".docx": _extract_docx,
        ".txt": _extract_text,
        ".md": _extract_text,
        ".html": _extract_html,
        ".htm": _extract_html,
        ".csv": _extract_csv,
    }
    if ext not in extractors:
        raise ValueError(f"Unsupported file type: '{ext}'")

    logger.info("extracting_document", filename=filename, file_type=ext)
    return extractors[ext](content, filename)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def preprocess_text(text: str) -> str:
    """
    Clean and normalize extracted text.

    - Remove excessive whitespace and blank lines
    - Normalize unicode dashes and quotes
    - Strip control characters
    """
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"[""]", '"', text)
    text = re.sub(r"['']", "'", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Qdrant Storage Helper
# ---------------------------------------------------------------------------


async def _store_chunks_in_qdrant(
    qdrant_client,
    collection_name: str,
    document_id: str,
    chunks: List[TextChunk],
    dense_vectors: List[List[float]],
    sparse_vectors: List[Optional[dict]],
    doc_metadata: Dict[str, Any],
) -> List[str]:
    """
    Upsert chunks into Qdrant with both dense and sparse vectors.

    Returns list of Qdrant point IDs.
    """
    from qdrant_client.models import PointStruct, SparseVector

    points = []
    qdrant_ids: List[str] = []

    for i, (chunk, dense_vec) in enumerate(zip(chunks, dense_vectors)):
        qdrant_id = str(uuid.uuid4())
        qdrant_ids.append(qdrant_id)

        payload = {
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "page_number": chunk.page_number,
            "section": chunk.section,
            "token_count": chunk.token_count,
            **doc_metadata,
            **chunk.metadata,
        }

        vectors: Dict[str, Any] = {"dense": dense_vec}
        if sparse_vectors and sparse_vectors[i]:
            sv = sparse_vectors[i]
            vectors["sparse"] = SparseVector(
                indices=sv["indices"], values=sv["values"]
            )

        points.append(
            PointStruct(id=qdrant_id, vector=vectors, payload=payload)
        )

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        await asyncio.to_thread(
            qdrant_client.upsert,
            collection_name=collection_name,
            points=batch,
        )

    return qdrant_ids


# ---------------------------------------------------------------------------
# Ingestion Pipeline
# ---------------------------------------------------------------------------


@dataclass
class IngestionResult:
    """Result of a document ingestion operation."""

    document_id: str
    title: str
    filename: str
    chunk_count: int
    success: bool
    error: Optional[str] = None
    duration_seconds: float = 0.0


class DocumentIngestor:
    """
    Full document ingestion pipeline.

    Flow:
      File bytes → Extract → Preprocess → Chunk → Embed → Qdrant + Postgres
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        qdrant_client,
        settings: Optional[Settings] = None,
    ) -> None:
        self._embedder = embedding_service
        self._qdrant = qdrant_client
        self._settings = settings or get_settings()
        self._chunker = create_chunker(self._settings)

    async def ingest(
        self,
        content: bytes,
        filename: str,
        owner_id: str,
        db: AsyncSession,
        collection: Optional[str] = None,
        title: Optional[str] = None,
        tags: Optional[List[str]] = None,
        language: str = "en",
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """
        Full ingestion pipeline for a single document.

        Idempotent: if the same file hash already exists in the collection,
        returns the existing document without re-indexing.
        """
        with Timer() as timer:
            try:
                # 1. Extract text
                extracted = await asyncio.to_thread(extract_document, content, filename)
                if title:
                    extracted.title = title
                extracted.language = language
                collection_name = collection or self._settings.qdrant_collection

                # 2. Check for duplicates via file hash
                from sqlalchemy import select
                existing = await db.execute(
                    select(Document).where(
                        Document.file_hash == extracted.file_hash,
                        Document.collection == collection_name,
                    )
                )
                dup = existing.scalar_one_or_none()
                if dup:
                    logger.info(
                        "duplicate_document_skipped",
                        document_id=str(dup.id),
                        filename=filename,
                    )
                    return IngestionResult(
                        document_id=str(dup.id),
                        title=dup.title,
                        filename=filename,
                        chunk_count=dup.chunk_count,
                        success=True,
                        duration_seconds=timer.elapsed_ms / 1000,
                    )

                # 3. Create document record
                doc_id = uuid.uuid4()
                doc = Document(
                    id=doc_id,
                    owner_id=owner_id,
                    title=extracted.title,
                    filename=extracted.filename,
                    file_type=extracted.file_type,
                    file_size_bytes=extracted.file_size_bytes,
                    file_hash=extracted.file_hash,
                    collection=collection_name,
                    tags=tags or [],
                    status="processing",
                    language=language,
                    metadata=extra_metadata or {},
                )
                db.add(doc)
                await db.flush()

                # 4. Extract + chunk all pages
                all_chunks: List[TextChunk] = []
                for page in extracted.pages:
                    text = preprocess_text(page.get("text", ""))
                    if not text:
                        continue
                    page_chunks = self._chunker.chunk(
                        text=text,
                        page_number=page.get("page_number"),
                        section=page.get("section"),
                        metadata={"document_title": extracted.title, "collection": collection_name},
                    )
                    all_chunks.extend(page_chunks)

                if not all_chunks:
                    doc.status = "failed"
                    doc.error_message = "No text could be extracted from the document."
                    await db.flush()
                    return IngestionResult(
                        document_id=str(doc_id),
                        title=extracted.title,
                        filename=filename,
                        chunk_count=0,
                        success=False,
                        error="No text extracted",
                    )

                # Re-index chunk indices sequentially
                for i, chunk in enumerate(all_chunks):
                    chunk.chunk_index = i

                # 5. Embed all chunks
                chunk_texts = [c.content for c in all_chunks]
                dense_vectors = await self._embedder.embed_texts(chunk_texts)
                sparse_vectors = self._embedder.embed_texts_sparse(chunk_texts)

                # 6. Store in Qdrant
                doc_meta = {
                    "document_title": extracted.title,
                    "filename": filename,
                    "collection": collection_name,
                    "language": language,
                    "tags": tags or [],
                }
                qdrant_ids = await _store_chunks_in_qdrant(
                    qdrant_client=self._qdrant,
                    collection_name=collection_name,
                    document_id=str(doc_id),
                    chunks=all_chunks,
                    dense_vectors=dense_vectors,
                    sparse_vectors=sparse_vectors,
                    doc_metadata=doc_meta,
                )

                # 7. Store chunk metadata in Postgres
                for chunk, qdrant_id in zip(all_chunks, qdrant_ids):
                    content_hash = hashlib.sha256(chunk.content.encode()).hexdigest()
                    db_chunk = DocumentChunk(
                        document_id=doc_id,
                        qdrant_id=qdrant_id,
                        content=chunk.content,
                        content_hash=content_hash,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        section=chunk.section,
                        token_count=chunk.token_count,
                        metadata=chunk.metadata,
                    )
                    db.add(db_chunk)

                # 8. Update document status
                from datetime import datetime, timezone
                doc.status = "indexed"
                doc.chunk_count = len(all_chunks)
                doc.indexed_at = datetime.now(tz=timezone.utc)
                await db.flush()

                record_document_ingest(
                    collection=collection_name, file_type=extracted.file_type
                )
                logger.info(
                    "document_ingested",
                    document_id=str(doc_id),
                    title=extracted.title,
                    chunk_count=len(all_chunks),
                    duration_ms=timer.elapsed_ms,
                )

                return IngestionResult(
                    document_id=str(doc_id),
                    title=extracted.title,
                    filename=filename,
                    chunk_count=len(all_chunks),
                    success=True,
                    duration_seconds=timer.elapsed_ms / 1000,
                )

            except Exception as exc:
                logger.error(
                    "ingestion_failed", filename=filename, error=str(exc), exc_info=True
                )
                return IngestionResult(
                    document_id="",
                    title=title or filename,
                    filename=filename,
                    chunk_count=0,
                    success=False,
                    error=str(exc),
                    duration_seconds=timer.elapsed_ms / 1000,
                )

    async def delete_document(
        self,
        document_id: str,
        db: AsyncSession,
    ) -> bool:
        """
        Delete a document and all its vectors from Qdrant and Postgres.

        Returns True on success, False if document not found.
        """
        from sqlalchemy import select, delete as sql_delete
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        result = await db.execute(select(Document).where(Document.id == document_id))
        doc = result.scalar_one_or_none()
        if not doc:
            return False

        # Delete vectors from Qdrant
        try:
            await asyncio.to_thread(
                self._qdrant.delete,
                collection_name=doc.collection,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                ),
            )
        except Exception as exc:
            logger.warning("qdrant_delete_failed", document_id=document_id, error=str(exc))

        # Delete from Postgres (cascades to chunks)
        await db.delete(doc)
        await db.flush()

        logger.info("document_deleted", document_id=document_id)
        return True
