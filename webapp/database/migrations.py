"""
Safe, idempotent, non-destructive SQLite database migration helper.
Preserves all existing tables and records while creating new Phase 1 tables.
"""

import shutil
from datetime import datetime
from pathlib import Path
from sqlalchemy import inspect

from .connection import Base, engine
from ..models import db_models  # noqa: F401 - ensure all models are registered


def backup_sqlite_db(db_path: Path) -> Path | None:
    """Create a timestamped backup of the SQLite database if it exists."""
    if not db_path.exists():
        return None
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.with_suffix(f".db.bak.{ts}")
    shutil.copy2(str(db_path), str(backup_path))
    return backup_path


def run_safe_migrations(target_engine=None) -> list[str]:
    """
    Create any missing tables without modifying or dropping existing tables.
    Returns the list of newly created table names.
    """
    eng = target_engine or engine
    inspector = inspect(eng)
    existing_before = set(inspector.get_table_names())

    Base.metadata.create_all(bind=eng, checkfirst=True)

    inspector_after = inspect(eng)
    existing_after = set(inspector_after.get_table_names())
    created = sorted(existing_after - existing_before)
    return created
