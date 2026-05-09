# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
scripts/ingest_docs.py — Batch Document Ingestion CLI.

Ingest one or more documents from the filesystem directly into Aexoryn RAG.
Useful for bulk loading during initial deployment or data migration.

Usage:
    python scripts/ingest_docs.py ./documents/
    python scripts/ingest_docs.py report.pdf --collection legal
    python scripts/ingest_docs.py ./docs/ --collection hr --owner-id <user-uuid>
    python scripts/ingest_docs.py ./docs/ --dry-run
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import List, Optional

# Ensure project root on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

console = Console()
app = typer.Typer(help="Aexoryn RAG — Batch document ingestion CLI.")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".csv"}


def _collect_files(path: Path, recursive: bool = True) -> List[Path]:
    """Collect all supported document files from a path."""
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [path]
        console.print(f"[yellow]Skipping unsupported file: {path.name}[/yellow]")
        return []

    pattern = "**/*" if recursive else "*"
    files = [
        f for f in path.glob(pattern)
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


async def _ingest_file(
    file_path: Path,
    ingestor,
    db_factory,
    owner_id: str,
    collection: str,
    language: str,
) -> dict:
    """Ingest a single file and return result metadata."""
    content = file_path.read_bytes()
    start = time.perf_counter()

    async with db_factory() as db:
        result = await ingestor.ingest(
            content=content,
            filename=file_path.name,
            owner_id=owner_id,
            db=db,
            collection=collection,
            language=language,
        )

    elapsed = (time.perf_counter() - start) * 1000
    return {
        "filename": file_path.name,
        "success": result.success,
        "chunk_count": result.chunk_count,
        "document_id": result.document_id,
        "error": result.error,
        "elapsed_ms": round(elapsed, 1),
    }


async def _run_batch(
    files: List[Path],
    owner_id: str,
    collection: str,
    language: str,
    concurrency: int,
    dry_run: bool,
) -> List[dict]:
    """Run batch ingestion with concurrency control."""
    from qdrant_client import QdrantClient

    from aexoryn_rag.config import get_settings
    from aexoryn_rag.embedder import EmbeddingService
    from aexoryn_rag.ingestor import DocumentIngestor
    from aexoryn_rag.models.database import create_engine, create_session_factory, dispose_engine

    settings = get_settings()

    if dry_run:
        console.print("[bold yellow]DRY RUN — no files will be ingested.[/bold yellow]")
        return [
            {"filename": f.name, "success": True, "chunk_count": 0, "document_id": "", "error": None, "elapsed_ms": 0.0}
            for f in files
        ]

    # Initialize services
    engine = create_engine(settings.postgres_url, pool_size=concurrency + 2)
    db_factory = create_session_factory(engine)

    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
    )

    embedding_service = EmbeddingService.from_settings(settings)
    ingestor = DocumentIngestor(
        embedding_service=embedding_service,
        qdrant_client=qdrant_client,
        settings=settings,
    )

    # Ensure collection exists
    from aexoryn_rag.retriever import CollectionManager
    mgr = CollectionManager(qdrant_client, settings)
    mgr.ensure_collection(collection_name=collection, dimensions=settings.embedding_dimensions)

    results: List[dict] = []
    semaphore = asyncio.Semaphore(concurrency)

    async def _guarded_ingest(file: Path) -> dict:
        async with semaphore:
            return await _ingest_file(file, ingestor, db_factory, owner_id, collection, language)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Ingesting {len(files)} documents...", total=len(files))
        tasks = [_guarded_ingest(f) for f in files]

        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            status = "[green]✓[/green]" if result["success"] else "[red]✗[/red]"
            progress.advance(task)
            progress.console.print(
                f"  {status} {result['filename']} "
                f"({result['chunk_count']} chunks, {result['elapsed_ms']}ms)"
                + (f" [red]ERROR: {result['error']}[/red]" if result.get("error") else "")
            )

    await dispose_engine()
    return results


# ---------------------------------------------------------------------------
# CLI Command
# ---------------------------------------------------------------------------


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="File or directory to ingest", exists=True),
    collection: str = typer.Option("default", "--collection", "-c", help="Target collection name"),
    owner_id: str = typer.Option(..., "--owner-id", "-u", help="UUID of the owning user"),
    language: str = typer.Option("en", "--language", "-l", help="Document language (ISO 639-1)"),
    concurrency: int = typer.Option(3, "--concurrency", "-j", help="Parallel ingestion workers"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Scan subdirectories"),
    dry_run: bool = typer.Option(False, "--dry-run", help="List files without ingesting"),
) -> None:
    """
    Bulk-ingest documents into Aexoryn RAG.

    Supports PDF, DOCX, TXT, Markdown, HTML, and CSV files.
    """
    files = _collect_files(path, recursive=recursive)

    if not files:
        console.print("[yellow]No supported documents found.[/yellow]")
        raise typer.Exit()

    console.print(f"\n[bold cyan]Aexoryn RAG — Batch Ingestion[/bold cyan]")
    console.print(f"  Files found  : [bold]{len(files)}[/bold]")
    console.print(f"  Collection   : [cyan]{collection}[/cyan]")
    console.print(f"  Owner ID     : [cyan]{owner_id}[/cyan]")
    console.print(f"  Language     : {language}")
    console.print(f"  Concurrency  : {concurrency} workers\n")

    results = asyncio.run(
        _run_batch(files, owner_id, collection, language, concurrency, dry_run)
    )

    # Summary table
    success = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    total_chunks = sum(r["chunk_count"] for r in success)

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Total files", str(len(results)))
    table.add_row("Succeeded", f"[green]{len(success)}[/green]")
    table.add_row("Failed", f"[red]{len(failed)}[/red]")
    table.add_row("Total chunks created", str(total_chunks))

    console.print(table)

    if failed:
        console.print("\n[bold red]Failed files:[/bold red]")
        for r in failed:
            console.print(f"  ✗ {r['filename']}: {r['error']}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
