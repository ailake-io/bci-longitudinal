"""Immutable dataset snapshot & deterministic citation hash for reproducible papers."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from bci_longitudinal.schema.models import SCHEMA_VERSION

if TYPE_CHECKING:
    from bci_longitudinal.query.engine import ClinicalFilter
    from bci_longitudinal.storage.lakehouse import BCILakehouse


class DatasetSnapshot(BaseModel):
    """Frozen, citable manifest uniquely identifying a Lakehouse cohort & selection."""

    snapshot_id: str
    citation_sha256: str
    schema_version: str
    created_at_utc: datetime
    lakehouse_root: str
    derived_pipeline: str | None
    clinical_filter: dict[str, Any] | None
    n_subjects: int
    n_sessions: int
    n_streams: int
    subject_ids: list[str]
    stream_ids: list[str]
    table_sha256: dict[str, str]
    notes: str | None = None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def create_dataset_snapshot(
    lakehouse: BCILakehouse,
    clinical_filter: ClinicalFilter | None = None,
    derived_pipeline: str | None = None,
    notes: str | None = None,
    output_path: str | Path | None = None,
) -> DatasetSnapshot:
    """Create a deterministic SHA-256 citation manifest freezing a Lakehouse query cohort.

    Two researchers running the exact same filter over the same immutable Lakehouse
    data obtain the identical ``citation_sha256``, enabling verifiable reporting in
    scientific manuscripts.
    """
    from bci_longitudinal.query.engine import LakehouseQueryEngine
    from bci_longitudinal.storage.lakehouse import TABLE_SCHEMAS

    engine = LakehouseQueryEngine(lakehouse)
    streams_df = engine.query_longitudinal_streams(
        clinical_filter=clinical_filter,
        derived_pipeline=derived_pipeline,
    )

    subject_ids = (
        sorted(streams_df["subject_id"].unique().to_list()) if streams_df.height else []
    )
    session_ids = (
        sorted(streams_df["session_id"].unique().to_list()) if streams_df.height else []
    )
    stream_ids = (
        sorted(streams_df["stream_id"].unique().to_list()) if streams_df.height else []
    )

    table_hashes: dict[str, str] = {}
    for table_name in sorted(TABLE_SCHEMAS):
        raw = lakehouse.read_table_bytes(table_name)
        if raw is not None:
            table_hashes[table_name] = hashlib.sha256(raw).hexdigest()

    # Canonical payload excludes wall-clock timestamps and local path so hash is portable
    canonical_payload = {
        "schema_version": SCHEMA_VERSION,
        "derived_pipeline": derived_pipeline,
        "clinical_filter": (
            clinical_filter.model_dump(mode="json", exclude_none=True)
            if clinical_filter is not None
            else None
        ),
        "subject_ids": subject_ids,
        "session_ids": session_ids,
        "stream_ids": stream_ids,
        "table_sha256": table_hashes,
    }
    serialized = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
    citation_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    snap = DatasetSnapshot(
        snapshot_id=f"snap-{citation_hash[:12]}",
        citation_sha256=citation_hash,
        schema_version=SCHEMA_VERSION,
        created_at_utc=datetime.now(UTC),
        lakehouse_root=str(lakehouse.root_dir),
        derived_pipeline=derived_pipeline,
        clinical_filter=canonical_payload["clinical_filter"],
        n_subjects=len(subject_ids),
        n_sessions=len(session_ids),
        n_streams=len(stream_ids),
        subject_ids=subject_ids,
        stream_ids=stream_ids,
        table_sha256=table_hashes,
        notes=notes,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(snap.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return snap
