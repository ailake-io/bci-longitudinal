"""Tests for the FastAPI query service and `bci-lake` Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bci_longitudinal.api import create_app
from bci_longitudinal.cli import app as cli_app
from bci_longitudinal.ingestion import generate_synthetic_lakehouse


def test_fastapi_endpoints(tmp_path: Path) -> None:
    lake_dir = tmp_path / "api_lake"
    generate_synthetic_lakehouse(
        output_dir=lake_dir,
        n_subjects=4,
        sessions_per_subject=2,
        duration_sec=12.0,
        sampling_rate_hz=250.0,
        seed=5,
    )
    client = TestClient(create_app(lake_dir))

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_summary = client.get("/summary")
    assert r_summary.status_code == 200
    assert r_summary.json()["counts"]["subjects"] == 4

    r_schema = client.get("/schema")
    assert r_schema.status_code == 200
    assert "Subject" in r_schema.json()

    r_traj = client.get("/subjects/sub-001/trajectory")
    assert r_traj.status_code == 200
    assert len(r_traj.json()) == 3

    r_streams = client.get("/streams", params={"etiology": "SCI_TRAUMATIC"})
    assert r_streams.status_code == 200
    streams = r_streams.json()
    assert len(streams) == 4

    stream_id = streams[0]["stream_id"]
    r_win = client.get(
        f"/streams/{stream_id}/window",
        params={"start_sec": 1.0, "duration_sec": 2.0},
    )
    assert r_win.status_code == 200
    body = r_win.json()
    assert body["shape"] == [8, 500]
    assert len(body["channel_rms"]) == 8


def test_cli_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    lake_dir = tmp_path / "cli_lake"

    r_demo = runner.invoke(
        cli_app,
        [
            "demo",
            "--output",
            str(lake_dir),
            "--subjects",
            "4",
            "--sessions-per-subject",
            "2",
            "--duration-sec",
            "12",
        ],
    )
    assert r_demo.exit_code == 0, r_demo.output
    demo_payload = json.loads(r_demo.output)
    assert demo_payload["subjects"] == 4
    assert demo_payload["streams"] == 8

    r_sum = runner.invoke(cli_app, ["summary", str(lake_dir)])
    assert r_sum.exit_code == 0, r_sum.output

    r_derive = runner.invoke(
        cli_app,
        [
            "derive",
            str(lake_dir),
            "--pipeline",
            "alpha_car",
            "--low",
            "8",
            "--high",
            "13",
            "--ref",
            "CAR",
        ],
    )
    assert r_derive.exit_code == 0, r_derive.output
    assert "Materialized 8 derived streams" in r_derive.output

    r_query = runner.invoke(
        cli_app,
        ["query", str(lake_dir), "--derived-pipeline", "alpha_car"],
    )
    assert r_query.exit_code == 0, r_query.output

    schema_out = tmp_path / "schemas.json"
    r_exp = runner.invoke(cli_app, ["export-schema", "--output", str(schema_out)])
    assert r_exp.exit_code == 0, r_exp.output
    assert schema_out.exists()
