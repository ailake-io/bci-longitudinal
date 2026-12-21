"""PostgreSQL & SQLite relational DDL generator and idempotent metadata sync."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl

from bci_longitudinal.storage.lakehouse import (
    TABLE_PRIMARY_KEYS,
    TABLE_SCHEMAS,
    BCILakehouse,
)

SQLDialect = Literal["postgres", "sqlite"]

# Topological order respecting foreign key relationships
SYNC_TABLE_ORDER: tuple[str, ...] = (
    "subjects",
    "clinical_assessments",
    "sessions",
    "recording_streams",
    "intervention_params",
    "event_markers",
    "derived_datasets",
    "biomarker_features",
)

_FOREIGN_KEYS: dict[str, list[tuple[str, str, str]]] = {
    "clinical_assessments": [("subject_id", "subjects", "subject_id")],
    "sessions": [("subject_id", "subjects", "subject_id")],
    "recording_streams": [
        ("subject_id", "subjects", "subject_id"),
        ("session_id", "sessions", "session_id"),
    ],
    "intervention_params": [
        ("subject_id", "subjects", "subject_id"),
        ("session_id", "sessions", "session_id"),
    ],
    "event_markers": [
        ("subject_id", "subjects", "subject_id"),
        ("session_id", "sessions", "session_id"),
        ("stream_id", "recording_streams", "stream_id"),
    ],
    "derived_datasets": [("parent_stream_id", "recording_streams", "stream_id")],
    "biomarker_features": [("stream_id", "recording_streams", "stream_id")],
}

_INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_assessments_sub_date "
    "ON clinical_assessments (subject_id, assessment_date);",
    "CREATE INDEX IF NOT EXISTS idx_sessions_sub_idx "
    "ON sessions (subject_id, session_index);",
    "CREATE INDEX IF NOT EXISTS idx_streams_sub_mod "
    "ON recording_streams (subject_id, modality);",
    "CREATE INDEX IF NOT EXISTS idx_events_stream_onset "
    "ON event_markers (stream_id, onset_sec);",
    "CREATE INDEX IF NOT EXISTS idx_biomarkers_sub "
    "ON biomarker_features (subject_id, derived_pipeline);",
)


@dataclass(frozen=True)
class SQLSyncResult:
    """Counts of synchronized relational metadata rows per Lakehouse table."""

    dialect: SQLDialect
    target: str
    rows_synced: dict[str, int]

    @property
    def total_rows(self) -> int:
        return sum(self.rows_synced.values())


def _polars_to_sql_type(dtype: pl.DataType, dialect: SQLDialect) -> str:
    if dtype == pl.String:
        return "TEXT"
    if dtype == pl.Int32:
        return "INTEGER"
    if dtype == pl.Int64:
        return "BIGINT" if dialect == "postgres" else "INTEGER"
    if dtype in (pl.Float32, pl.Float64):
        return "DOUBLE PRECISION" if dialect == "postgres" else "REAL"
    if dtype == pl.Boolean:
        return "BOOLEAN" if dialect == "postgres" else "INTEGER"
    if dtype == pl.Date:
        return "DATE" if dialect == "postgres" else "TEXT"
    if isinstance(dtype, pl.Datetime):
        return "TIMESTAMPTZ" if dialect == "postgres" else "TEXT"
    if isinstance(dtype, pl.List):
        return "JSONB" if dialect == "postgres" else "TEXT"
    return "TEXT"


def generate_sql_ddl(dialect: SQLDialect = "postgres") -> str:
    """Generate complete CREATE TABLE + INDEX DDL for all 8 Lakehouse metadata tables."""
    statements: list[str] = [
        f"-- BCI Longitudinal Lakehouse Relational Schema ({dialect.upper()})"
    ]

    for table_name in SYNC_TABLE_ORDER:
        schema = TABLE_SCHEMAS[table_name]
        pk = TABLE_PRIMARY_KEYS[table_name]
        col_defs: list[str] = []
        for col, dtype in schema.items():
            sql_type = _polars_to_sql_type(dtype, dialect)
            if col == pk:
                col_defs.append(f"    {col} {sql_type} PRIMARY KEY")
            else:
                col_defs.append(f"    {col} {sql_type}")
        for fk_col, ref_tbl, ref_col in _FOREIGN_KEYS.get(table_name, []):
            col_defs.append(f"    FOREIGN KEY ({fk_col}) REFERENCES {ref_tbl} ({ref_col})")

        stmt = f"CREATE TABLE IF NOT EXISTS {table_name} (\n" + ",\n".join(col_defs) + "\n);"
        statements.append(stmt)

    statements.extend(_INDEX_STATEMENTS)
    return "\n\n".join(statements) + "\n"


def _adapt_value(val: Any, dialect: SQLDialect) -> Any:
    if val is None:
        return None
    if isinstance(val, list):
        return json.dumps(val)
    if isinstance(val, datetime):
        return val if dialect == "postgres" else val.isoformat()
    if isinstance(val, date):
        return val if dialect == "postgres" else val.isoformat()
    if isinstance(val, bool) and dialect == "sqlite":
        return int(val)
    return val


def sync_lakehouse_to_sql(
    lakehouse: BCILakehouse,
    connection_uri: str,
) -> SQLSyncResult:
    """Idempotently sync all Lakehouse Parquet metadata tables to SQLite or PostgreSQL.

    Supported URIs:
    - ``sqlite:///path/to/clinical.db`` (built-in Python ``sqlite3``)
    - ``postgresql://user:pass@host:5432/dbname`` (requires ``bci-longitudinal[postgres]``)
    """
    if connection_uri.startswith("sqlite:///"):
        db_path = Path(connection_uri[len("sqlite:///") :])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return _sync_sqlite(lakehouse, db_path, connection_uri)

    if connection_uri.startswith(("postgresql://", "postgres://")):
        return _sync_postgres(lakehouse, connection_uri)

    raise ValueError(
        "Unsupported SQL URI scheme. Use 'sqlite:///path/to/db.sqlite' or 'postgresql://...'"
    )


def _sync_sqlite(lakehouse: BCILakehouse, db_path: Path, uri: str) -> SQLSyncResult:
    ddl = generate_sql_ddl(dialect="sqlite")
    counts: dict[str, int] = {}

    with sqlite3.connect(db_path) as con:
        con.executescript(ddl)
        for table_name in SYNC_TABLE_ORDER:
            df = lakehouse.load_table(table_name)
            if df.is_empty():
                counts[table_name] = 0
                continue
            cols = list(df.columns)
            pk = TABLE_PRIMARY_KEYS[table_name]
            placeholders = ", ".join("?" for _ in cols)
            update_cols = [c for c in cols if c != pk]
            update_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
            sql = (
                f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT({pk}) DO UPDATE SET {update_clause}"
            )
            rows = [
                tuple(_adapt_value(row[c], "sqlite") for c in cols)
                for row in df.to_dicts()
            ]
            con.executemany(sql, rows)
            counts[table_name] = len(rows)
        con.commit()

    return SQLSyncResult(dialect="sqlite", target=uri, rows_synced=counts)


def _sync_postgres(lakehouse: BCILakehouse, uri: str) -> SQLSyncResult:
    try:
        import psycopg
    except ImportError as exc:
        raise ImportError(
            "psycopg is required for PostgreSQL sync. "
            "Install with: pip install 'bci-longitudinal[postgres]'"
        ) from exc

    ddl = generate_sql_ddl(dialect="postgres")
    counts: dict[str, int] = {}

    with psycopg.connect(uri) as con, con.cursor() as cur:
        ddl_stmts = [
            s.strip()
            for s in ddl.split(";")
            if s.strip() and not s.strip().startswith("--")
        ]
        for stmt in ddl_stmts:
            cur.execute(stmt + ";")

        for table_name in SYNC_TABLE_ORDER:
            df = lakehouse.load_table(table_name)
            if df.is_empty():
                counts[table_name] = 0
                continue
            cols = list(df.columns)
            pk = TABLE_PRIMARY_KEYS[table_name]
            placeholders = ", ".join("%s" for _ in cols)
            update_cols = [c for c in cols if c != pk]
            update_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
            sql = (
                f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT ({pk}) DO UPDATE SET {update_clause}"
            )
            rows = [
                tuple(_adapt_value(row[c], "postgres") for c in cols)
                for row in df.to_dicts()
            ]
            cur.executemany(sql, rows)
            counts[table_name] = len(rows)
        con.commit()

    return SQLSyncResult(dialect="postgres", target=uri.split("@")[-1], rows_synced=counts)
