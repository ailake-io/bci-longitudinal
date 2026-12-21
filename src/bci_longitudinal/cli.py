"""Command-line interface (`bci-lake`) for managing the BCI Longitudinal Lakehouse."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from bci_longitudinal.biomarkers.features import BiomarkerExtractor
from bci_longitudinal.ingestion.edf_ingestor import ingest_clinical_csv, ingest_edf_recording
from bci_longitudinal.ingestion.liu2024 import fetch_liu2024_stroke
from bci_longitudinal.ingestion.physionet import fetch_physionet_eegmmi
from bci_longitudinal.ingestion.synthetic import generate_synthetic_lakehouse
from bci_longitudinal.ingestion.xdf_ingestor import ingest_xdf_recording
from bci_longitudinal.interop.bids_exporter import export_to_bids_eeg
from bci_longitudinal.lineage.snapshot import create_dataset_snapshot
from bci_longitudinal.ml.benchmark import run_bci_benchmark, run_decoder_suite
from bci_longitudinal.privacy.deidentify import deidentify_edf
from bci_longitudinal.qc.engine import QCThresholds, SignalQCEngine
from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema.models import (
    PreprocessingConfig,
    SignalModality,
    SpatialReference,
    export_json_schemas,
)
from bci_longitudinal.storage.lakehouse import BCILakehouse
from bci_longitudinal.storage.sql_sync import generate_sql_ddl, sync_lakehouse_to_sql

app = typer.Typer(
    name="bci-lake",
    help="BCI Longitudinal Schema & Lightweight Lakehouse CLI (Zarr v3 + Parquet + DuckDB/Polars).",
    no_args_is_help=True,
)


@app.command()
def demo(
    output: Path = typer.Option(Path("./data/demo_lakehouse"), "--output", "-o"),
    subjects: int = typer.Option(6, "--subjects", min=2),
    sessions_per_subject: int = typer.Option(4, "--sessions-per-subject", min=1),
    duration_sec: float = typer.Option(30.0, "--duration-sec", min=4.0),
    sampling_rate_hz: float = typer.Option(250.0, "--fs", min=50.0),
    seed: int = typer.Option(42, "--seed"),
    multimodal: bool = typer.Option(False, "--multimodal", help="Also generate sEMG + VR_POSE."),
) -> None:
    """Generate a synthetic longitudinal Lakehouse (real EDF+ files + clinical CSV + VR/FES)."""
    res = generate_synthetic_lakehouse(
        output_dir=output,
        n_subjects=subjects,
        sessions_per_subject=sessions_per_subject,
        duration_sec=duration_sec,
        sampling_rate_hz=sampling_rate_hz,
        seed=seed,
        include_multimodal=multimodal,
    )
    typer.echo(
        json.dumps(
            {
                "lakehouse_dir": str(res.lakehouse_dir),
                "clinical_csv": str(res.clinical_csv_path),
                "subjects": res.n_subjects,
                "assessments": res.n_assessments,
                "sessions": res.n_sessions,
                "streams": res.n_streams,
                "events": res.n_events,
                "interventions": res.n_interventions,
            },
            indent=2,
        )
    )


@app.command()
def summary(lakehouse_dir: Path = typer.Argument(...)) -> None:
    """Display Lakehouse entity counts, cohorts, modalities, and longitudinal date span."""
    lake = BCILakehouse(lakehouse_dir)
    typer.echo(json.dumps(lake.summary(), indent=2))


@app.command("ingest-csv")
def ingest_csv_cmd(
    lakehouse: Path = typer.Option(..., "--lakehouse", "-l"),
    csv_path: Path = typer.Option(..., "--csv", "-c"),
) -> None:
    """Ingest longitudinal clinical CSV into validated Subject and ClinicalAssessment tables."""
    lake = BCILakehouse(lakehouse)
    subjects, assessments = ingest_clinical_csv(lake, csv_path)
    typer.echo(f"Ingested {len(subjects)} subjects and {len(assessments)} clinical assessments.")


@app.command("ingest-edf")
def ingest_edf_cmd(
    lakehouse: Path = typer.Option(..., "--lakehouse", "-l"),
    edf: Path = typer.Option(..., "--edf", "-e"),
    subject_id: str = typer.Option(..., "--subject-id"),
    session_id: str = typer.Option(..., "--session-id"),
    session_index: int = typer.Option(1, "--session-index"),
    protocol_phase: str = typer.Option("closed_loop_bci", "--phase"),
    modality: SignalModality = typer.Option(SignalModality.EEG, "--modality"),
    clinical_csv: Path | None = typer.Option(None, "--clinical-csv"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    storage_dtype: str = typer.Option("float32", "--storage-dtype", help="float32 or int16"),
) -> None:
    """Ingest an EDF/BDF recording (and optional clinical CSV) into Zarr v3 + Parquet."""
    if storage_dtype not in {"float32", "int16"}:
        raise typer.BadParameter("storage_dtype must be 'float32' or 'int16'")
    lake = BCILakehouse(lakehouse)
    if clinical_csv is not None:
        ingest_clinical_csv(lake, clinical_csv)

    res = ingest_edf_recording(
        lakehouse=lake,
        edf_path=edf,
        subject_id=subject_id,
        session_id=session_id,
        session_index=session_index,
        protocol_phase=protocol_phase,
        modality=modality,
        overwrite=overwrite,
        storage_dtype=storage_dtype,  # type: ignore[arg-type]
    )
    typer.echo(
        json.dumps(
            {
                "stream_id": res.stream.stream_id,
                "zarr_path": res.stream.zarr_path,
                "shape": [res.stream.n_channels, res.stream.n_samples],
                "sampling_rate_hz": res.stream.sampling_rate_hz,
                "events_ingested": res.n_events_ingested,
            },
            indent=2,
        )
    )


@app.command()
def derive(
    lakehouse_dir: Path = typer.Argument(...),
    pipeline: str = typer.Option("mu_beta_car", "--pipeline", "-p"),
    version: str = typer.Option("1.0.0", "--version"),
    low_hz: float | None = typer.Option(8.0, "--low"),
    high_hz: float | None = typer.Option(30.0, "--high"),
    notch_hz: float | None = typer.Option(60.0, "--notch"),
    target_fs: float | None = typer.Option(None, "--target-fs"),
    ref: SpatialReference = typer.Option(SpatialReference.CAR, "--ref"),
    modality: SignalModality = typer.Option(SignalModality.EEG, "--modality"),
) -> None:
    """Materialize a versioned DerivedDataset preprocessing pipeline across matching streams."""
    lake = BCILakehouse(lakehouse_dir)
    cfg = PreprocessingConfig(
        pipeline_name=pipeline,
        pipeline_version=version,
        bandpass_low_hz=low_hz,
        bandpass_high_hz=high_hz,
        notch_hz=notch_hz,
        target_sampling_rate_hz=target_fs,
        spatial_reference=ref,
    )
    derived = lake.materialize_derived_all(cfg, modality=modality)
    typer.echo(f"Materialized {len(derived)} derived streams under pipeline '{pipeline}'.")


@app.command()
def query(
    lakehouse_dir: Path = typer.Argument(...),
    cohort: str | None = typer.Option(None, "--cohort"),
    etiology: str | None = typer.Option(None, "--etiology"),
    min_wisci: int | None = typer.Option(None, "--min-wisci"),
    max_wisci: int | None = typer.Option(None, "--max-wisci"),
    min_lems: int | None = typer.Option(None, "--min-lems"),
    min_fugl_meyer_ue: int | None = typer.Option(None, "--min-fm-ue"),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
) -> None:
    """Query longitudinal streams joined with their nearest clinical assessments."""
    lake = BCILakehouse(lakehouse_dir)
    engine = LakehouseQueryEngine(lake)
    filt = ClinicalFilter(
        cohorts=[cohort] if cohort else None,
        etiologies=[etiology] if etiology else None,
        min_wisci_ii=min_wisci,
        max_wisci_ii=max_wisci,
        min_asia_motor_lems=min_lems,
        min_fugl_meyer_ue=min_fugl_meyer_ue,
    )
    df = engine.query_longitudinal_streams(
        clinical_filter=filt,
        derived_pipeline=derived_pipeline,
    )
    cols = [
        c
        for c in [
            "subject_id",
            "session_id",
            "cohort",
            "etiology",
            "timepoint_label",
            "wisci_ii",
            "asia_grade",
            "asia_motor_lems",
            "fugl_meyer_ue",
            "duration_sec",
            "is_derived",
        ]
        if c in df.columns
    ]
    typer.echo(str(df.select(cols)))


@app.command("export-schema")
def export_schema_cmd(
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Export JSON Schema (draft 2020-12) contracts for all Pydantic v2 entities."""
    schemas = export_json_schemas()
    rendered = json.dumps(schemas, indent=2) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote JSON schemas to {output}")
    else:
        typer.echo(rendered)


@app.command("fetch-physionet")
def fetch_physionet_cmd(
    output: Path = typer.Option(Path("./data/physionet_lakehouse"), "--output", "-o"),
    subjects: str = typer.Option("1,2,3", "--subjects", help="Comma-separated IDs (1..109)."),
    runs: str = typer.Option("4,8,12", "--runs", help="Comma-separated run numbers (1..14)."),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    simulate_clinical: bool = typer.Option(
        True, "--simulate-clinical/--no-simulate-clinical"
    ),
    storage_dtype: str = typer.Option("float32", "--storage-dtype", help="float32 or int16"),
) -> None:
    """Download real 64-ch human EEG from PhysioNet EEGMMI v1.0.0 into a Lakehouse."""
    if storage_dtype not in {"float32", "int16"}:
        raise typer.BadParameter("storage_dtype must be 'float32' or 'int16'")
    subj_list = [int(s.strip()) for s in subjects.split(",") if s.strip()]
    run_list = [int(r.strip()) for r in runs.split(",") if r.strip()]
    res = fetch_physionet_eegmmi(
        output_dir=output,
        subjects=subj_list,
        runs=run_list,
        cache_dir=cache_dir,
        simulate_longitudinal_clinical=simulate_clinical,
        storage_dtype=storage_dtype,  # type: ignore[arg-type]
    )
    typer.echo(
        json.dumps(
            {
                "lakehouse_dir": str(res.lakehouse_dir),
                "cache_dir": str(res.cache_dir),
                "subjects": res.subjects,
                "runs": res.runs,
                "streams": res.n_streams,
                "events": res.n_events,
                "assessments": res.n_assessments,
            },
            indent=2,
        )
    )


@app.command("ingest-xdf")
def ingest_xdf_cmd(
    lakehouse: Path = typer.Option(..., "--lakehouse", "-l"),
    xdf: Path = typer.Option(..., "--xdf", "-x"),
    subject_id: str = typer.Option(..., "--subject-id"),
    session_id: str = typer.Option(..., "--session-id"),
    session_index: int = typer.Option(1, "--session-index"),
    protocol_phase: str = typer.Option("multimodal_lsl_bci", "--phase"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Ingest a multimodal Lab Streaming Layer (.xdf) recording into Zarr v3 + Parquet."""
    lake = BCILakehouse(lakehouse)
    res = ingest_xdf_recording(
        lakehouse=lake,
        xdf_path=xdf,
        subject_id=subject_id,
        session_id=session_id,
        session_index=session_index,
        protocol_phase=protocol_phase,
        overwrite=overwrite,
    )
    typer.echo(
        json.dumps(
            {
                "session_id": res.session.session_id,
                "streams": [
                    {
                        "stream_id": st.stream_id,
                        "modality": str(st.modality),
                        "shape": [st.n_channels, st.n_samples],
                        "sampling_rate_hz": st.sampling_rate_hz,
                    }
                    for st in res.streams
                ],
                "events_ingested": res.n_events_ingested,
            },
            indent=2,
        )
    )


@app.command()
def qc(
    lakehouse_dir: Path = typer.Argument(...),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
    max_amp_uv: float = typer.Option(500.0, "--max-amp-uv"),
    min_std_uv: float = typer.Option(0.25, "--min-std-uv"),
    html_out: Path | None = typer.Option(None, "--html-out"),
    json_out: Path | None = typer.Option(None, "--json-out"),
) -> None:
    """Run automated Signal Quality Control across all Lakehouse streams."""
    lake = BCILakehouse(lakehouse_dir)
    engine = SignalQCEngine(
        thresholds=QCThresholds(
            max_abs_amplitude_uv=max_amp_uv,
            min_channel_std_uv=min_std_uv,
        )
    )
    reports = engine.evaluate_all_streams(lake, derived_pipeline=derived_pipeline)
    summary_payload = [
        {
            "stream_id": r.stream_id,
            "subject_id": r.subject_id,
            "qc_passed": r.qc_passed,
            "qc_score": r.qc_score,
            "bad_channels": r.bad_channels,
        }
        for r in reports
    ]
    if html_out is not None:
        engine.export_report_html(reports, html_out)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps([r.model_dump(mode="json") for r in reports], indent=2) + "\n",
            encoding="utf-8",
        )
    typer.echo(json.dumps(summary_payload, indent=2))


@app.command("deidentify-edf")
def deidentify_edf_cmd(
    input_edf: Path = typer.Option(..., "--input", "-i"),
    output_edf: Path = typer.Option(..., "--output", "-o"),
    pseudonym: str | None = typer.Option(None, "--pseudonym"),
    salt: str | None = typer.Option(None, "--salt"),
    date_shift_days: int | None = typer.Option(None, "--date-shift-days"),
) -> None:
    """Strip PII from EDF/EDF+ headers and apply deterministic date shifting (LGPD/HIPAA)."""
    receipt = deidentify_edf(
        input_path=input_edf,
        output_path=output_edf,
        pseudonym=pseudonym,
        salt=salt,
        date_shift_days=date_shift_days,
    )
    typer.echo(receipt.model_dump_json(indent=2))


@app.command()
def biomarkers(
    lakehouse_dir: Path = typer.Argument(...),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
    correlate: bool = typer.Option(True, "--correlate/--no-correlate"),
) -> None:
    """Extract neurophysiological biomarkers (Bandpower, ERD/ERS, BSI, CMC) to Feature Store."""
    lake = BCILakehouse(lakehouse_dir)
    extractor = BiomarkerExtractor()
    records = extractor.materialize_biomarkers(lake, derived_pipeline=derived_pipeline)
    payload: dict[str, object] = {
        "n_materialized": len(records),
        "derived_pipeline": derived_pipeline,
    }
    if correlate:
        _joined, correlations = extractor.correlate_with_clinical_scales(
            lake, derived_pipeline=derived_pipeline
        )
        payload["clinical_correlations"] = correlations
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def benchmark(
    lakehouse_dir: str = typer.Argument(..., help="Local path or cloud URI"),
    decoder: str = typer.Option(
        "eegnet",
        "--decoder",
        help="eegnet, csp_lda, riemann_mdm, riemann_ts, or suite (runs all).",
    ),
    ea: bool = typer.Option(
        False,
        "--ea/--no-ea",
        help="Apply unsupervised per-session Euclidean Alignment (He & Wu, 2020).",
    ),
    split_mode: str = typer.Option(
        "subject_strict",
        "--split-mode",
        help="Either 'subject_strict' or 'temporal_forward'.",
    ),
    labels: str = typer.Option(
        "MI_LEFT_HAND,MI_RIGHT_HAND,GAIT_IMAGERY,REST",
        "--labels",
    ),
    window_sec: float = typer.Option(2.0, "--window-sec"),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
    epochs: int = typer.Option(5, "--epochs", min=1),
    batch_size: int = typer.Option(16, "--batch-size", min=1),
    qc_filter: bool = typer.Option(False, "--qc-filter"),
) -> None:
    """Run reproducible zero-leakage BCI benchmarks (EEGNet, CSP+LDA, Riemannian + EA)."""
    if split_mode not in {"subject_strict", "temporal_forward"}:
        raise typer.BadParameter("split_mode must be 'subject_strict' or 'temporal_forward'")
    valid_decoders = {"eegnet", "csp_lda", "riemann_mdm", "riemann_ts", "suite"}
    if decoder not in valid_decoders:
        raise typer.BadParameter(f"decoder must be one of {sorted(valid_decoders)}")
    lake = BCILakehouse(lakehouse_dir)
    label_list = [lbl.strip() for lbl in labels.split(",") if lbl.strip()]
    if decoder == "suite":
        results = run_decoder_suite(
            lakehouse=lake,
            event_labels=label_list,
            window_sec=window_sec,
            split_mode=split_mode,  # type: ignore[arg-type]
            derived_pipeline=derived_pipeline,
            epochs=epochs,
            batch_size=batch_size,
        )
        typer.echo(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    else:
        res = run_bci_benchmark(
            lakehouse=lake,
            decoder=decoder,  # type: ignore[arg-type]
            euclidean_alignment=ea,
            event_labels=label_list,
            window_sec=window_sec,
            split_mode=split_mode,  # type: ignore[arg-type]
            derived_pipeline=derived_pipeline,
            qc_filter=qc_filter,
            epochs=epochs,
            batch_size=batch_size,
        )
        typer.echo(res.model_dump_json(indent=2))


@app.command("fetch-liu2024")
def fetch_liu2024_cmd(
    output: Path = typer.Option(Path("./data/liu2024_stroke_lake"), "--output", "-o"),
    subjects: str | None = typer.Option(
        None, "--subjects", help="Optional comma-separated IDs (1..50); defaults to all 50."
    ),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    storage_dtype: str = typer.Option("int16", "--storage-dtype", help="int16 or float32"),
    include_eog: bool = typer.Option(False, "--include-eog"),
) -> None:
    """Download and ingest Liu et al. (2024) 50 Acute Stroke Patients EEG + NIHSS/MBI/mRS."""
    if storage_dtype not in {"float32", "int16"}:
        raise typer.BadParameter("storage_dtype must be 'float32' or 'int16'")
    subj_list = [int(s.strip()) for s in subjects.split(",") if s.strip()] if subjects else None
    res = fetch_liu2024_stroke(
        output_dir=output,
        subjects=subj_list,
        cache_dir=cache_dir,
        storage_dtype=storage_dtype,  # type: ignore[arg-type]
        include_eog=include_eog,
    )
    typer.echo(
        json.dumps(
            {
                "lakehouse_dir": str(res.lakehouse_dir),
                "subjects": len(res.subjects),
                "streams": res.n_streams,
                "events": res.n_events,
                "assessments": res.n_assessments,
                "storage_dtype": res.storage_dtype,
            },
            indent=2,
        )
    )


@app.command("export-bids")
def export_bids_cmd(
    lakehouse_dir: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    dataset_name: str = typer.Option("BCI Longitudinal Dataset", "--name"),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
    task_label: str = typer.Option("bci", "--task"),
) -> None:
    """Export a Lakehouse cohort to an OpenNeuro-ready BIDS-EEG 1.9.0 directory tree."""
    lake = BCILakehouse(lakehouse_dir)
    res = export_to_bids_eeg(
        lakehouse=lake,
        bids_root=output,
        dataset_name=dataset_name,
        derived_pipeline=derived_pipeline,
        task_label=task_label,
    )
    typer.echo(
        json.dumps(
            {
                "bids_root": str(res.bids_root),
                "subjects": res.n_subjects,
                "sessions": res.n_sessions,
                "eeg_files": res.n_eeg_files,
            },
            indent=2,
        )
    )


@app.command()
def snapshot(
    lakehouse_dir: Path = typer.Argument(...),
    output: Path | None = typer.Option(None, "--output", "-o"),
    derived_pipeline: str | None = typer.Option(None, "--derived-pipeline"),
    notes: str | None = typer.Option(None, "--notes"),
) -> None:
    """Create a deterministic SHA-256 citation snapshot manifest for reproducible papers."""
    lake = BCILakehouse(lakehouse_dir)
    snap = create_dataset_snapshot(
        lakehouse=lake,
        derived_pipeline=derived_pipeline,
        notes=notes,
        output_path=output,
    )
    typer.echo(snap.model_dump_json(indent=2))


@app.command("export-ddl")
def export_ddl_cmd(
    dialect: str = typer.Option("postgres", "--dialect", "-d", help="postgres or sqlite"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Export relational SQL DDL (PostgreSQL or SQLite) for all 8 Lakehouse metadata tables."""
    if dialect not in {"postgres", "sqlite"}:
        raise typer.BadParameter("dialect must be 'postgres' or 'sqlite'")
    ddl = generate_sql_ddl(dialect=dialect)  # type: ignore[arg-type]
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(ddl, encoding="utf-8")
        typer.echo(f"Wrote {dialect} DDL to {output}")
    else:
        typer.echo(ddl)


@app.command("sync-sql")
def sync_sql_cmd(
    lakehouse_dir: str = typer.Argument(..., help="Local path or cloud URI (e.g. s3://...)"),
    uri: str = typer.Option(..., "--uri", help="sqlite:///path.db or postgresql://..."),
) -> None:
    """Idempotently sync Lakehouse Parquet metadata tables to SQLite or PostgreSQL."""
    lake = BCILakehouse(lakehouse_dir)
    res = sync_lakehouse_to_sql(lake, connection_uri=uri)
    typer.echo(
        json.dumps(
            {
                "dialect": res.dialect,
                "target": res.target,
                "total_rows": res.total_rows,
                "rows_synced": res.rows_synced,
            },
            indent=2,
        )
    )


@app.command()
def serve(
    lakehouse_dir: str = typer.Argument(..., help="Local path or cloud URI (e.g. s3://...)"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    storage_options_json: str | None = typer.Option(
        None,
        "--storage-options-json",
        help="Optional JSON dict passed to fsspec (or set BCI_STORAGE_OPTIONS_JSON).",
    ),
) -> None:
    """Run the FastAPI longitudinal query server + Interactive Clinical Dashboard (/dashboard)."""
    import uvicorn

    from bci_longitudinal.api.app import create_app

    raw_opts = storage_options_json or os.environ.get("BCI_STORAGE_OPTIONS_JSON")
    storage_options = json.loads(raw_opts) if raw_opts else None
    api = create_app(lakehouse_dir, storage_options=storage_options)
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
