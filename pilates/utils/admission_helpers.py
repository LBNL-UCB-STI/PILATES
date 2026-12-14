"""Shared helpers for persisting and extracting PILATES input-admission reports."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

import consist

from pilates.utils.path_utils import find_project_root


def resolve_local_source_uri(raw_uri: str | None) -> Path | None:
    """Resolve a local path or ``file://`` URI relative to the project root."""
    if not isinstance(raw_uri, str) or not raw_uri.strip():
        return None
    uri = raw_uri.strip()
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        if parsed.netloc and parsed.netloc != "localhost":
            return None
        local_source = unquote(parsed.path)
    elif "://" in uri:
        return None
    else:
        local_source = uri
    candidate = Path(local_source).expanduser()
    if candidate.is_absolute():
        return candidate
    pilates_root = find_project_root(start_path=os.path.dirname(__file__))
    base_root = Path(pilates_root) if pilates_root else Path.cwd()
    return (base_root / candidate).resolve()


@runtime_checkable
class AdmissionMetadataLogger(Protocol):
    """Minimal active-run metadata capability required for admission evidence."""

    def log_meta(self, **metadata: object) -> None: ...


def extract_admission_reports(
    run: object | None,
    *,
    default: Mapping[str, object] | None = None,
) -> Mapping[str, object] | None:
    """Return the active run's ``admission_reports`` mapping when present."""
    try:
        meta = run.meta  # type: ignore[attr-defined]
    except AttributeError:
        return default
    if isinstance(meta, Mapping):
        reports = meta.get("admission_reports")
        if isinstance(reports, Mapping):
            return reports
    return default


def resolve_tracker_report_dir(
    tracker: object | None,
    *,
    fallback: Path | str,
) -> Path:
    """Resolve the admission report directory from a tracker's ``run_dir`` or fallback."""
    try:
        run_dir = tracker.run_dir  # type: ignore[attr-defined]
    except AttributeError:
        run_dir = None
    return Path(run_dir) if run_dir else Path(fallback)


def persist_admission_report(
    *,
    report: consist.admission.AdmissionReport,
    report_dir: Path | str,
    report_filename: str,
    role: str,
    metadata_logger: AdmissionMetadataLogger | None,
    existing_admission_reports: Mapping[str, object] | None = None,
    extra_payload: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Write deterministic admission evidence to disk and merge into run metadata."""
    canonical_report = report.canonical_json()
    payload: dict[str, Any] = json.loads(canonical_report)
    has_extra = False
    if extra_payload is not None:
        for key, value in extra_payload.items():
            if value is not None:
                payload[key] = dict(value)
                has_extra = True
    serialized = (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        if has_extra
        else canonical_report
    )
    report_path = Path(report_dir) / "admission" / report_filename
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(serialized + "\n", encoding="utf-8")

    if metadata_logger is not None:
        admission_reports = dict(existing_admission_reports or {})
        admission_reports[role] = payload
        metadata_logger.log_meta(admission_reports=admission_reports)
    return payload


def parse_expected_file_digest(raw: str) -> consist.Digest:
    """Parse and validate an expected file digest with scheme 'sha256:file'."""
    digest = consist.Digest.parse(raw)
    if digest.scheme != "sha256:file":
        raise ValueError(f"Expected digest scheme 'sha256:file', got '{digest.scheme}'")
    return digest


def stage_initial_skims_from_admission(
    settings: Any,
    dest_skims: str | Path,
    *,
    require_existing_source: bool = False,
) -> Path | None:
    """Stage ``initial_skims`` (and its provenance sidecar) from admission config.

    Returns the resolved source path if staged, or ``None`` if no admission
    source URI is configured (or if it is missing and ``require_existing_source``
    is ``False``).
    """
    from pilates.utils.settings_helper import get as get_setting

    raw_source_uri = get_setting(
        settings,
        "activitysim.admission.initial_skims.expectation.source_uri",
    )
    if not raw_source_uri:
        raw_source_uri = get_setting(
            settings,
            "activitysim.admission.initial_skims.expectation.expected_bytes_path",
        )
    cand_path_obj = resolve_local_source_uri(
        str(raw_source_uri) if raw_source_uri else None
    )
    if cand_path_obj is None:
        return None
    if not cand_path_obj.is_file():
        if require_existing_source:
            raise FileNotFoundError(
                f"Configured initial_skims source_uri does not exist: {cand_path_obj}"
            )
        return None

    dest_path = Path(dest_skims)
    if dest_path.is_symlink() and not dest_path.exists():
        try:
            dest_path.unlink()
        except OSError:
            pass
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cand_path_obj, dest_path)

    sidecar_src = Path(f"{cand_path_obj}.provenance.json")
    sidecar_dst = Path(f"{dest_path}.provenance.json")
    if sidecar_dst.is_symlink() and not sidecar_dst.exists():
        try:
            sidecar_dst.unlink()
        except OSError:
            pass
    if sidecar_src.is_file() and not sidecar_dst.exists():
        shutil.copy2(sidecar_src, sidecar_dst)
    return cand_path_obj


__all__ = [
    "AdmissionMetadataLogger",
    "extract_admission_reports",
    "parse_expected_file_digest",
    "persist_admission_report",
    "resolve_local_source_uri",
    "resolve_tracker_report_dir",
    "stage_initial_skims_from_admission",
]
