"""Tests for v0.5.0: Cloud fsspec Lakehouse, SQLite/PostgreSQL sync, Clinical Dashboard & CLI."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bci_longitudinal import (
    BCILakehouse,
    BiologicalSex,
    BiomarkerExtractor,
    ClinicalAssessment,
    Etiology,
    LakehouseQueryEngine,
    PreprocessingConfig,
    RecordingStream,
    Session,
    SignalModality,
    SpatialReference,
    Subject,
    SubjectStrictSplitter,
    create_dataloaders,
    create_dataset_snapshot,
    generate_sql_ddl,
    generate_synthetic_lakehouse,
    sync_lakehouse_to_sql,
)
from bci_longitudinal.api import create_app
from bci_longitudinal.cli import app as cli_app


def test_fsspec_cloud_memory_lakehouse_end_to_end() -> None:
    """Verify remote fsspec URI backend (Zarr v3 + Parquet + DuckDB + Lineage + PyTorch)."""
    lake = BCILakehouse("memory://bci_v05_cloud_test")
    assert lake.is_remote is True

    rng = np.random.default_rng(77)
    for idx in (1, 2):
        sub_id = f"sub-cloud{idx:02d}"
        ses_id = f"ses-cloud{idx:02d}-001"
        str_id = f"str-{sub_id}-{ses_id}-eeg"
        dt = datetime(2026, 4, idx, 10, 0, tzinfo=UTC)

        lake.upsert_subjects(
            [
                Subject(
                    subject_id=sub_id,
                    cohort="MULTICENTER-CLOUD",
                    site_id="S3-SITE-01",
                    sex=BiologicalSex.F if idx == 1 else BiologicalSex.M,
                    etiology=Etiology.STROKE_ISCHEMIC,
                    enrollment_date=date(2026, 4, 1),
                )
            ]
        )
        lake.upsert_assessments(
            [
                ClinicalAssessment(
                    assessment_id=f"asm-{sub_id}-1",
                    subject_id=sub_id,
                    assessment_date=date(2026, 4, idx),
                    nihss=6 + idx,
                    barthel_mbi=70,
                    mrs=2,
                )
            ]
        )
        lake.upsert_sessions(
            [
                Session(
                    session_id=ses_id,
                    subject_id=sub_id,
                    session_index=1,
                    session_datetime_utc=dt,
                    protocol_phase="cloud_mi",
                    duration_sec=8.0,
                )
            ]
        )
        data = rng.normal(0.0, 20.0, size=(4, 2000)).astype(np.float32)
        lake.write_raw_signal(
            stream=RecordingStream(
                stream_id=str_id,
                subject_id=sub_id,
                session_id=ses_id,
                modality=SignalModality.EEG,
                sampling_rate_hz=250.0,
                n_channels=4,
                n_samples=2000,
                duration_sec=8.0,
                channel_names=["C3", "Cz", "C4", "Pz"],
                channel_units=["uV", "uV", "uV", "uV"],
                start_timestamp_utc=dt,
                zarr_path=f"{sub_id}/{ses_id}/{str_id}",
            ),
            data=data,
            storage_dtype="int16",
            overwrite=True,
        )

    # Derived lineage, DuckDB join, snapshot hash, and PyTorch DataLoader all work over fsspec!
    derived = lake.materialize_derived_all(
        PreprocessingConfig(
            pipeline_name="cloud_car",
            bandpass_low_hz=8.0,
            bandpass_high_hz=30.0,
            spatial_reference=SpatialReference.CAR,
        )
    )
    assert len(derived) == 2

    engine = LakehouseQueryEngine(lake)
    joined = engine.query_longitudinal_streams(derived_pipeline="cloud_car")
    assert joined.height == 2
    assert set(joined["nihss"].to_list()) == {7, 8}

    snap = create_dataset_snapshot(lake, derived_pipeline="cloud_car")
    assert len(snap.citation_sha256) == 64
    assert snap.n_subjects == 2

    loaders = create_dataloaders(
        lakehouse=lake,
        window_sec=2.0,
        stride_sec=2.0,
        derived_pipeline="cloud_car",
        splitter=SubjectStrictSplitter(train_ratio=0.5, val_ratio=0.0, test_ratio=0.5, seed=1),
        batch_size=4,
    )
    batch = next(iter(loaders["train"]))
    assert isinstance(batch["signal"], torch.Tensor)
    assert batch["signal"].shape[1:] == (4, 500)


def test_sql_ddl_and_sqlite_sync(tmp_path: Path) -> None:
    pg_ddl = generate_sql_ddl("postgres")
    assert "CREATE TABLE IF NOT EXISTS subjects" in pg_ddl
    assert "CREATE TABLE IF NOT EXISTS biomarker_features" in pg_ddl
    assert "TIMESTAMPTZ" in pg_ddl
    assert "JSONB" in pg_ddl

    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "sql_lake",
        n_subjects=3,
        sessions_per_subject=2,
        duration_sec=10.0,
        sampling_rate_hz=250.0,
        seed=15,
    )
    lake = BCILakehouse(gen.lakehouse_dir)
    BiomarkerExtractor().materialize_biomarkers(lake)

    db_file = tmp_path / "clinical.sqlite"
    uri = f"sqlite:///{db_file}"
    res1 = sync_lakehouse_to_sql(lake, connection_uri=uri)
    assert res1.dialect == "sqlite"
    assert res1.rows_synced["subjects"] == 3
    assert res1.rows_synced["sessions"] == 6
    assert res1.rows_synced["biomarker_features"] == 6

    # Idempotent re-sync must not create duplicate rows
    res2 = sync_lakehouse_to_sql(lake, connection_uri=uri)
    assert res2.total_rows == res1.total_rows

    with sqlite3.connect(db_file) as con:
        n_sub = con.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
        n_bio = con.execute("SELECT COUNT(*) FROM biomarker_features").fetchone()[0]
        assert n_sub == 3
        assert n_bio == 6


def test_clinical_dashboard_qc_endpoint_and_v05_cli(tmp_path: Path) -> None:
    gen = generate_synthetic_lakehouse(
        output_dir=tmp_path / "dash_lake",
        n_subjects=2,
        sessions_per_subject=2,
        duration_sec=10.0,
        sampling_rate_hz=250.0,
        seed=19,
    )
    lake = BCILakehouse(gen.lakehouse_dir)
    BiomarkerExtractor().materialize_biomarkers(lake)

    client = TestClient(create_app(gen.lakehouse_dir))

    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code == 307
    assert r_root.headers["location"] == "/dashboard"

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert "BCI Longitudinal Neurorehabilitation" in r_dash.text
    assert "trajectory-canvas" in r_dash.text
    assert "eeg-canvas" in r_dash.text

    r_qc = client.get("/qc")
    assert r_qc.status_code == 200
    qc_body = r_qc.json()
    assert qc_body["total_streams"] == 4
    assert 0.0 <= qc_body["pass_rate_pct"] <= 100.0

    # CLI commands `export-ddl` and `sync-sql`
    runner = CliRunner()
    ddl_file = tmp_path / "schema.sql"
    r_ddl = runner.invoke(
        cli_app, ["export-ddl", "--dialect", "postgres", "--output", str(ddl_file)]
    )
    assert r_ddl.exit_code == 0, r_ddl.output
    assert ddl_file.exists()

    sqlite_file = tmp_path / "cli_sync.db"
    r_sync = runner.invoke(
        cli_app,
        ["sync-sql", str(gen.lakehouse_dir), "--uri", f"sqlite:///{sqlite_file}"],
    )
    assert r_sync.exit_code == 0, r_sync.output
    assert json.loads(r_sync.output)["rows_synced"]["subjects"] == 2
