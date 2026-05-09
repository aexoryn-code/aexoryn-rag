# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
scripts/init_db.py — Database Initialization Script.

Creates all PostgreSQL tables and seeds an initial admin user.
Run this once after deploying Aexoryn RAG to a fresh database.

Usage:
    python scripts/init_db.py
    python scripts/init_db.py --seed-admin
    python scripts/init_db.py --drop-all  # DANGEROUS: wipes all data
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

# Ensure project root is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
app = typer.Typer(help="Aexoryn RAG — Database initialization utilities.")


async def _create_tables(drop_first: bool = False) -> None:
    """Create all SQLAlchemy models in the database."""
    from aexoryn_rag.config import get_settings
    from aexoryn_rag.models.database import Base, create_engine, dispose_engine

    settings = get_settings()
    engine = create_engine(
        settings.postgres_url,
        pool_size=5,
        max_overflow=2,
    )

    async with engine.begin() as conn:
        if drop_first:
            console.print("[bold red]Dropping all existing tables...[/bold red]")
            await conn.run_sync(Base.metadata.drop_all)
            console.print("[yellow]All tables dropped.[/yellow]")

        await conn.run_sync(Base.metadata.create_all)
        console.print("[bold green]✓ All tables created successfully.[/bold green]")

    await dispose_engine()


async def _seed_admin(username: str, email: str, password: str) -> None:
    """Create the initial admin user if one does not already exist."""
    from sqlalchemy import select

    from aexoryn_rag.config import get_settings
    from aexoryn_rag.models.database import User, create_engine, create_session_factory, dispose_engine
    from aexoryn_rag.security import hash_password

    settings = get_settings()
    engine = create_engine(settings.postgres_url, pool_size=5, max_overflow=2)
    session_factory = create_session_factory(engine)

    async with session_factory() as db:
        existing = await db.execute(select(User).where(User.email == email))
        if existing.scalar_one_or_none():
            console.print(f"[yellow]Admin user '{email}' already exists. Skipping seed.[/yellow]")
            await dispose_engine()
            return

        admin = User(
            id=uuid.uuid4(),
            email=email,
            username=username,
            hashed_password=hash_password(password),
            full_name="Aexoryn Admin",
            role="admin",
            is_active=True,
            is_verified=True,
        )
        db.add(admin)
        await db.commit()

    console.print(Panel(
        f"[bold green]Admin user created![/bold green]\n\n"
        f"  Username : [cyan]{username}[/cyan]\n"
        f"  Email    : [cyan]{email}[/cyan]\n"
        f"  Role     : [magenta]admin[/magenta]\n\n"
        f"[yellow]Change the password immediately after first login.[/yellow]",
        title="✓ Seed Complete",
        border_style="green",
    ))

    await dispose_engine()


async def _ensure_qdrant_collection() -> None:
    """Create the default Qdrant collection if it does not exist."""
    from qdrant_client import QdrantClient

    from aexoryn_rag.config import get_settings
    from aexoryn_rag.retriever import CollectionManager

    settings = get_settings()
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
    )
    mgr = CollectionManager(client, settings)
    mgr.ensure_collection(
        collection_name=settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
    )
    console.print(
        f"[bold green]✓ Qdrant collection '{settings.qdrant_collection}' ready.[/bold green]"
    )


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------


@app.command()
def init(
    drop_all: bool = typer.Option(False, "--drop-all", help="Drop ALL tables before creating (DESTRUCTIVE)"),
    seed_admin: bool = typer.Option(False, "--seed-admin", help="Create an initial admin user"),
    admin_username: str = typer.Option("admin", "--admin-username"),
    admin_email: str = typer.Option("admin@aexoryn.local", "--admin-email"),
    admin_password: str = typer.Option("Admin@12345!", "--admin-password"),
    skip_qdrant: bool = typer.Option(False, "--skip-qdrant", help="Skip Qdrant collection setup"),
) -> None:
    """Initialize the Aexoryn RAG database and vector store."""
    console.print(Panel(
        "[bold cyan]Aexoryn RAG — Database Initialization[/bold cyan]",
        border_style="cyan",
    ))

    if drop_all:
        confirm = typer.confirm(
            "⚠️  This will DROP ALL tables and data. Are you sure?", default=False
        )
        if not confirm:
            console.print("[yellow]Aborted.[/yellow]")
            raise typer.Exit()

    # Create tables
    console.print("\n[bold]Step 1:[/bold] Creating database tables...")
    asyncio.run(_create_tables(drop_first=drop_all))

    # Seed admin
    if seed_admin:
        console.print("\n[bold]Step 2:[/bold] Seeding admin user...")
        asyncio.run(_seed_admin(admin_username, admin_email, admin_password))

    # Qdrant
    if not skip_qdrant:
        console.print("\n[bold]Step 3:[/bold] Ensuring Qdrant collection...")
        try:
            asyncio.run(_ensure_qdrant_collection())
        except Exception as exc:
            console.print(f"[yellow]Warning: Qdrant setup failed: {exc}[/yellow]")

    console.print("\n[bold green]✓ Database initialization complete![/bold green]")


@app.command()
def status() -> None:
    """Check database and Qdrant connection status."""
    from aexoryn_rag.config import get_settings

    settings = get_settings()
    table = Table(title="Aexoryn RAG — Service Status")
    table.add_column("Service", style="cyan")
    table.add_column("Config", style="yellow")
    table.add_column("Status", style="green")

    table.add_row("PostgreSQL", settings.postgres_url.split("@")[-1], "Check manually")
    table.add_row("Redis", settings.redis_url, "Check manually")
    table.add_row("Qdrant", settings.qdrant_url, "Check manually")

    console.print(table)
    console.print("[dim]Run the full health check via: GET /api/v1/admin/health[/dim]")


if __name__ == "__main__":
    app()
