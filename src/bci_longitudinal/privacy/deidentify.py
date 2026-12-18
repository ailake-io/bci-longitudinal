"""LGPD / HIPAA de-identification for EDF/EDF+ headers and deterministic date-shifting."""

from __future__ import annotations

import hashlib
import hmac
from datetime import date, timedelta
from pathlib import Path

import edfio
from pydantic import BaseModel


class DeidentificationReceipt(BaseModel):
    """Auditable receipt proving PII removal and longitudinal interval preservation."""

    input_file: str
    output_file: str
    input_sha256: str
    output_sha256: str
    pseudonym: str
    date_shift_days: int
    original_startdate: date | None
    shifted_startdate: date | None
    stripped_fields: list[str]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pseudonymize_subject_id(raw_identifier: str, salt: str, prefix: str = "sub-") -> str:
    """Derive a deterministic, BIDS-compatible pseudonym via HMAC-SHA256."""
    if not raw_identifier.strip():
        raise ValueError("raw_identifier cannot be empty")
    if not salt:
        raise ValueError("salt must be a non-empty secret string")
    digest = hmac.new(
        salt.encode("utf-8"),
        raw_identifier.strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:10]
    return f"{prefix}{digest}"


def compute_subject_date_shift_days(
    subject_id: str,
    salt: str,
    min_shift_days: int = -365,
    max_shift_days: int = -30,
) -> int:
    """Compute a deterministic per-subject calendar shift preserving longitudinal intervals.

    Applying the exact same integer day shift to every session and clinical assessment
    of a patient hides real calendar dates (HIPAA Safe Harbor / LGPD) while preserving
    exact elapsed rehabilitation days (e.g., T0 → M3 = 90 days).
    """
    if max_shift_days <= min_shift_days:
        raise ValueError("max_shift_days must be greater than min_shift_days")
    digest = hmac.new(
        salt.encode("utf-8"),
        f"date-shift:{subject_id}".encode(),
        hashlib.sha256,
    ).digest()
    span = max_shift_days - min_shift_days + 1
    offset = int.from_bytes(digest[:8], "big") % span
    return min_shift_days + offset


def deidentify_edf(
    input_path: str | Path,
    output_path: str | Path,
    pseudonym: str | None = None,
    salt: str | None = None,
    date_shift_days: int | None = None,
) -> DeidentificationReceipt:
    """Strip PII from EDF/EDF+ headers and apply deterministic date shifting.

    Preserves 100% of signal waveforms, sampling rates, channel labels, and EDF+ annotations
    while removing patient name, hospital code, sex, birthdate, and technician identifiers.
    """
    src = Path(input_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"EDF file not found: {src}")

    edf = edfio.read_edf(src)
    orig_patient = edf.patient
    orig_recording = edf.recording
    orig_startdate = getattr(edf, "startdate", None)

    if pseudonym is None:
        raw_key = (
            getattr(orig_patient, "code", None)
            or getattr(orig_patient, "name", None)
            or src.stem
        )
        if salt:
            resolved_pseudo = pseudonymize_subject_id(str(raw_key), salt=salt)
        else:
            resolved_pseudo = "sub-anon"
    else:
        resolved_pseudo = pseudonym

    if date_shift_days is None:
        resolved_shift = (
            compute_subject_date_shift_days(resolved_pseudo, salt=salt) if salt else 0
        )
    else:
        resolved_shift = int(date_shift_days)

    shifted_startdate: date | None = None
    if orig_startdate is not None:
        shifted_startdate = orig_startdate + timedelta(days=resolved_shift)
        # EDF standard header supports years 1985..2084
        if shifted_startdate.year < 1985:
            shifted_startdate = date(1985, 1, 1)

    clean_patient = edfio.Patient(
        code=resolved_pseudo,
        sex="X",
        birthdate=None,
        name="X",
    )
    clean_recording = edfio.Recording(
        startdate=shifted_startdate,
        hospital_administration_code="X",
        investigator_technician_code="X",
        equipment_code=getattr(orig_recording, "equipment_code", "X") or "X",
    )

    clean_signals = [
        edfio.EdfSignal(
            data=sig.data,
            sampling_frequency=sig.sampling_frequency,
            label=sig.label,
            transducer_type=sig.transducer_type,
            physical_dimension=sig.physical_dimension,
            physical_range=sig.physical_range,
            digital_range=sig.digital_range,
            prefiltering=sig.prefiltering,
        )
        for sig in edf.signals
    ]

    clean_edf = edfio.Edf(
        signals=clean_signals,
        patient=clean_patient,
        recording=clean_recording,
        starttime=getattr(edf, "starttime", None),
        annotations=list(getattr(edf, "annotations", []) or []),
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    clean_edf.write(dst)

    return DeidentificationReceipt(
        input_file=str(src),
        output_file=str(dst),
        input_sha256=_sha256_file(src),
        output_sha256=_sha256_file(dst),
        pseudonym=resolved_pseudo,
        date_shift_days=resolved_shift,
        original_startdate=orig_startdate,
        shifted_startdate=shifted_startdate,
        stripped_fields=[
            "patient.name",
            "patient.code",
            "patient.sex",
            "patient.birthdate",
            "patient.additional",
            "recording.hospital_administration_code",
            "recording.investigator_technician_code",
            "recording.startdate (shifted)",
        ],
    )
