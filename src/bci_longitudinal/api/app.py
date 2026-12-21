"""FastAPI service exposing longitudinal BCI Lakehouse queries and signal windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse

from bci_longitudinal.api.dashboard import DASHBOARD_HTML
from bci_longitudinal.biomarkers.features import BiomarkerExtractor
from bci_longitudinal.qc.engine import SignalQCEngine
from bci_longitudinal.query.engine import ClinicalFilter, LakehouseQueryEngine
from bci_longitudinal.schema.models import SCHEMA_VERSION, export_json_schemas
from bci_longitudinal.storage.lakehouse import BCILakehouse


def create_app(
    lakehouse_dir: str | Path,
    storage_options: dict[str, Any] | None = None,
) -> FastAPI:
    """Create a FastAPI application + Clinical Dashboard bound to a local or cloud BCILakehouse."""
    lakehouse = BCILakehouse(lakehouse_dir, storage_options=storage_options)
    engine = LakehouseQueryEngine(lakehouse)

    app = FastAPI(
        title="BCI Longitudinal Lakehouse API",
        version=SCHEMA_VERSION,
        description=(
            "Query longitudinal clinical neurorehabilitation scales, session metadata, "
            "preprocessing lineage, biomarkers, QC reports, and Zarr v3 signal windows."
        ),
    )

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "schema_version": SCHEMA_VERSION}

    @app.get("/summary")
    def summary() -> dict[str, Any]:
        return lakehouse.summary()

    @app.get("/schema")
    def schema() -> dict[str, Any]:
        return export_json_schemas()

    @app.get("/subjects")
    def list_subjects(
        cohort: str | None = None,
        etiology: str | None = None,
    ) -> list[dict[str, Any]]:
        df = lakehouse.load_table("subjects")
        if cohort:
            df = df.filter(pl.col("cohort") == cohort)
        if etiology:
            df = df.filter(pl.col("etiology") == etiology)
        return df.to_dicts()

    @app.get("/subjects/{subject_id}/trajectory")
    def subject_trajectory(subject_id: str) -> list[dict[str, Any]]:
        df = engine.query_subject_trajectories(subject_id=subject_id)
        if df.is_empty():
            raise HTTPException(status_code=404, detail=f"No trajectory found for {subject_id}")
        return df.to_dicts()

    @app.get("/streams")
    def query_streams(
        cohort: str | None = None,
        etiology: str | None = None,
        modality: str | None = None,
        min_wisci_ii: int | None = None,
        max_wisci_ii: int | None = None,
        min_lems: int | None = None,
        max_lems: int | None = None,
        min_fugl_meyer_ue: int | None = None,
        max_fugl_meyer_ue: int | None = None,
        min_nihss: int | None = None,
        max_nihss: int | None = None,
        min_mrs: int | None = None,
        max_mrs: int | None = None,
        derived_pipeline: str | None = None,
    ) -> list[dict[str, Any]]:
        clinical_filter = ClinicalFilter(
            cohorts=[cohort] if cohort else None,
            etiologies=[etiology] if etiology else None,
            modalities=[modality] if modality else None,
            min_wisci_ii=min_wisci_ii,
            max_wisci_ii=max_wisci_ii,
            min_asia_motor_lems=min_lems,
            max_asia_motor_lems=max_lems,
            min_fugl_meyer_ue=min_fugl_meyer_ue,
            max_fugl_meyer_ue=max_fugl_meyer_ue,
            min_nihss=min_nihss,
            max_nihss=max_nihss,
            min_mrs=min_mrs,
            max_mrs=max_mrs,
        )
        df = engine.query_longitudinal_streams(
            clinical_filter=clinical_filter,
            derived_pipeline=derived_pipeline,
        )
        return df.to_dicts()

    @app.get("/streams/{stream_id}/window")
    def get_signal_window(
        stream_id: str,
        start_sec: float = Query(0.0, ge=0.0),
        duration_sec: float = Query(2.0, gt=0.0, le=30.0),
        derived_pipeline: str | None = None,
        include_samples: bool = False,
    ) -> dict[str, Any]:
        streams = lakehouse.load_table("recording_streams").filter(
            pl.col("stream_id") == stream_id
        )
        if streams.is_empty():
            raise HTTPException(status_code=404, detail=f"Stream '{stream_id}' not found")
        row = streams.to_dicts()[0]

        is_derived = False
        zarr_path = row["zarr_path"]
        fs = float(row["sampling_rate_hz"])
        n_samples = int(row["n_samples"])

        if derived_pipeline:
            drv = lakehouse.load_table("derived_datasets").filter(
                (pl.col("parent_stream_id") == stream_id)
                & (pl.col("pipeline_name") == derived_pipeline)
            )
            if drv.is_empty():
                raise HTTPException(
                    status_code=404,
                    detail=f"Derived pipeline '{derived_pipeline}' not found for '{stream_id}'",
                )
            d_row = drv.sort("created_at_utc", descending=True).to_dicts()[0]
            is_derived = True
            zarr_path = d_row["zarr_path"]
            fs = float(d_row["sampling_rate_hz"])
            n_samples = int(d_row["n_samples"])

        start_sample = int(round(start_sec * fs))
        end_sample = start_sample + int(round(duration_sec * fs))
        if end_sample > n_samples:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Requested window [{start_sample}, {end_sample}) "
                    f"exceeds stream length {n_samples}"
                ),
            )

        arr = lakehouse.read_signal_window(
            zarr_path=zarr_path,
            start_sample=start_sample,
            end_sample=end_sample,
            derived=is_derived,
        )
        payload: dict[str, Any] = {
            "stream_id": stream_id,
            "is_derived": is_derived,
            "derived_pipeline": derived_pipeline,
            "sampling_rate_hz": fs,
            "channel_names": row["channel_names"],
            "shape": list(arr.shape),
            "start_sec": start_sample / fs,
            "end_sec": end_sample / fs,
            "channel_rms": [round(float((ch**2).mean() ** 0.5), 4) for ch in arr],
        }
        if include_samples:
            payload["samples"] = arr.tolist()
        return payload

    @app.get("/streams/{stream_id}/qc")
    def get_stream_qc(
        stream_id: str,
        derived_pipeline: str | None = None,
    ) -> dict[str, Any]:
        qc = SignalQCEngine()
        try:
            report = qc.evaluate_stream(
                lakehouse=lakehouse,
                stream_id=stream_id,
                derived_pipeline=derived_pipeline,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return report.model_dump(mode="json")

    @app.get("/qc")
    def cohort_qc(derived_pipeline: str | None = None) -> dict[str, Any]:
        qc = SignalQCEngine()
        reports = qc.evaluate_all_streams(lakehouse, derived_pipeline=derived_pipeline)
        n_total = len(reports)
        n_passed = sum(1 for r in reports if r.qc_passed)
        return {
            "total_streams": n_total,
            "passed_streams": n_passed,
            "pass_rate_pct": round(100.0 * n_passed / max(1, n_total), 2),
            "streams": [
                {
                    "stream_id": r.stream_id,
                    "subject_id": r.subject_id,
                    "qc_passed": r.qc_passed,
                    "qc_score": r.qc_score,
                    "bad_channels": r.bad_channels,
                }
                for r in reports
            ],
        }

    @app.get("/biomarkers")
    def list_biomarkers(
        derived_pipeline: str | None = None,
        include_correlations: bool = False,
    ) -> dict[str, Any]:
        joined, correlations = BiomarkerExtractor.correlate_with_clinical_scales(
            lakehouse=lakehouse,
            derived_pipeline=derived_pipeline,
        )
        resp: dict[str, Any] = {
            "count": joined.height,
            "records": joined.to_dicts() if not joined.is_empty() else [],
        }
        if include_correlations:
            resp["clinical_correlations"] = correlations
        return resp

    return app
