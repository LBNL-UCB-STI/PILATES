"""Consist-tracked merger for BEAM FullSkimsCreatorApp OMX skim slices.

Combines a baseline BEAM full-skim OMX (e.g., transit + walk + prior auto) with
a partial-mode overlay OMX (e.g., a regenerated ``--modesToBuild drive`` slice),
preserving untouched baseline matrices while overwriting the regenerated slice,
validating zone alignment and schema compatibility, and recomputing
``logical_matrices_sha256`` and portable Consist provenance sidecars.

Designed to compose cleanly with :mod:`pilates.beam.full_skim_converter`:
merging raw BEAM OMX files *before* ``convert_beam_full_skims_to_activitysim_omx``
ensures intrazonal diagonal imputation, ``HOV*`` copies, ``RH_*`` ridehail
derivations, and ``DIST`` updates automatically reflect the newly merged ``SOV*``
matrices.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from pydantic import BaseModel, Field

import consist as cr
from consist import Tracker

from pilates.beam.full_skim_converter import (
    CONVERTED_ATTR_KEY,
    FullSkimConversionConfig,
    FullSkimConversionReport,
    convert_beam_full_skims_to_activitysim_omx,
    is_omx_already_converted,
)
from pilates.beam.skim_provenance import (
    compute_omx_logical_matrices_sha256,
    normalize_logical_matrices_identity,
    read_skim_provenance_sidecar,
    write_skim_provenance_sidecar,
)

logger = logging.getLogger(__name__)

FULL_SKIM_MERGER_VERSION = "pilates.full_skim_merger.v1"


class FullSkimMergeConfig(BaseModel):
    """Configuration for merging a partial BEAM OMX overlay into a baseline OMX."""

    matrix_prefixes: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Optional matrix-name prefix filter (e.g., ('SOV_', 'SOVTOLL_')). "
            "When None, all matrices present in the overlay OMX are applied."
        ),
    )
    require_same_conversion_state: bool = Field(
        default=True,
        description=(
            "Refuse to merge a raw BEAM OMX with an already ActivitySim-converted "
            "OMX (prevents mixing unscaled and 100x-scaled matrices)."
        ),
    )

    def to_consist_facet(self) -> dict[str, Any]:
        return {
            "merger_version": FULL_SKIM_MERGER_VERSION,
            "matrix_prefixes": (
                list(self.matrix_prefixes) if self.matrix_prefixes is not None else None
            ),
            "require_same_conversion_state": self.require_same_conversion_state,
        }


class FullSkimMergeReport(BaseModel):
    """Summary of a completed OMX merge operation."""

    baseline_omx_path: Path
    overlay_omx_path: Path
    output_omx_path: Path
    provenance_sidecar_path: Path | None = None
    zone_count: int
    baseline_matrix_count: int
    overlay_matrix_count: int
    overwritten_matrix_count: int
    added_matrix_count: int
    output_matrix_count: int
    logical_matrices_sha256: str
    conversion_report: FullSkimConversionReport | None = None
    config_facet: dict[str, Any] = Field(default_factory=dict)


def _decode_attr(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    if hasattr(val, "item") and callable(val.item):
        try:
            item_val = val.item()
            if isinstance(item_val, (bytes, bytearray)):
                return item_val.decode("utf-8", errors="replace")
            return str(item_val)
        except Exception:
            pass
    return str(val)


def _extract_zone_lookup(h5f: h5py.File, path: Path) -> tuple[str, np.ndarray]:
    lookup = h5f.get("lookup")
    if lookup is None or not hasattr(lookup, "keys"):
        raise ValueError(f"OMX file {path} is missing /lookup group.")
    for key in ("zone_number", "TAZ", "zone_id"):
        if key in lookup:
            return key, np.asarray(lookup[key][:])
    available = sorted(str(k) for k in lookup.keys())
    raise ValueError(
        f"OMX file {path} has no zone lookup dataset in /lookup (found: {available})."
    )


def _get_data_group(h5f: h5py.File, path: Path) -> h5py.Group:
    for key in ("data", "DATA"):
        if key in h5f:
            grp = h5f[key]
            if isinstance(grp, h5py.Group):
                return grp
    raise ValueError(f"OMX file {path} is missing /data group.")


def _validate_compatibility(
    base_h5: h5py.File,
    overlay_h5: h5py.File,
    base_path: Path,
    overlay_path: Path,
    cfg: FullSkimMergeConfig,
) -> int:
    if cfg.require_same_conversion_state:
        base_conv = is_omx_already_converted(base_path)
        overlay_conv = is_omx_already_converted(overlay_path)
        if base_conv != overlay_conv:
            raise ValueError(
                f"Cannot merge OMX files with mismatched {CONVERTED_ATTR_KEY} state: "
                f"baseline={base_conv} ({base_path}), overlay={overlay_conv} ({overlay_path})."
            )

    for attr_key in ("taz_count", "skims_geo_type", "beam_skims_schema_version"):
        if attr_key in base_h5.attrs and attr_key in overlay_h5.attrs:
            b_val = _decode_attr(base_h5.attrs[attr_key])
            o_val = _decode_attr(overlay_h5.attrs[attr_key])
            if b_val != o_val:
                raise ValueError(
                    f"Incompatible OMX attribute {attr_key!r}: "
                    f"baseline={b_val!r} ({base_path}) vs overlay={o_val!r} ({overlay_path})."
                )

    base_lk_name, base_zones = _extract_zone_lookup(base_h5, base_path)
    overlay_lk_name, overlay_zones = _extract_zone_lookup(overlay_h5, overlay_path)
    if base_zones.shape != overlay_zones.shape or not np.array_equal(
        base_zones, overlay_zones
    ):
        raise ValueError(
            f"Zone lookup mismatch between baseline ({base_lk_name}, len={len(base_zones)}) "
            f"and overlay ({overlay_lk_name}, len={len(overlay_zones)})."
        )
    return int(len(base_zones))


def _merge_modes_built(base_val: str | None, overlay_val: str | None) -> str | None:
    tokens: set[str] = set()
    for raw in (base_val, overlay_val):
        if raw:
            for part in raw.split(","):
                cleaned = part.strip()
                if cleaned:
                    tokens.add(cleaned)
    return ",".join(sorted(tokens)) if tokens else None


def merge_beam_full_skims_omx(
    baseline_omx_path: Path | str,
    overlay_omx_path: Path | str,
    output_omx_path: Path | str,
    *,
    config: FullSkimMergeConfig | None = None,
    emit_provenance_sidecar: bool = True,
    producer_step: str = "beam_full_skim_omx_merger",
    run_id: str | None = None,
    scenario: str | None = None,
    region: str | None = None,
    year: int | None = None,
    iteration: int | None = None,
    tracker_db_path: Path | str | None = None,
) -> FullSkimMergeReport:
    """Merge ``overlay_omx_path`` matrices into ``baseline_omx_path`` and write ``output_omx_path``.

    Safe when ``output_omx_path`` aliases ``baseline_omx_path`` or ``overlay_omx_path``
    (writes to a temporary file first and atomically replaces the destination).
    """
    cfg = config or FullSkimMergeConfig()
    base_path = Path(baseline_omx_path)
    overlay_path = Path(overlay_omx_path)
    out_path = Path(output_omx_path)

    if not base_path.is_file():
        raise FileNotFoundError(f"Baseline OMX file does not exist: {base_path}")
    if not overlay_path.is_file():
        raise FileNotFoundError(f"Overlay OMX file does not exist: {overlay_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out_path = out_path.parent / f".tmp_{out_path.name}.{os.getpid()}"
    if tmp_out_path.exists():
        tmp_out_path.unlink()

    try:
        with h5py.File(base_path, "r") as base_h5, h5py.File(
            overlay_path, "r"
        ) as overlay_h5, h5py.File(tmp_out_path, "w") as dst_h5:
            zone_count = _validate_compatibility(
                base_h5, overlay_h5, base_path, overlay_path, cfg
            )
            base_data = _get_data_group(base_h5, base_path)
            overlay_data = _get_data_group(overlay_h5, overlay_path)

            base_names = sorted(str(k) for k in base_data.keys())
            all_overlay_names = sorted(str(k) for k in overlay_data.keys())
            if cfg.matrix_prefixes is not None:
                overlay_names = [
                    name
                    for name in all_overlay_names
                    if any(name.startswith(p) for p in cfg.matrix_prefixes)
                ]
            else:
                overlay_names = all_overlay_names

            if not overlay_names:
                raise ValueError(
                    f"No overlay matrices selected from {overlay_path} "
                    f"(prefix filter={cfg.matrix_prefixes})."
                )

            # Copy root attributes from baseline, then update merge metadata.
            for attr_k, attr_v in base_h5.attrs.items():
                dst_h5.attrs[attr_k] = attr_v

            merged_modes = _merge_modes_built(
                _decode_attr(base_h5.attrs.get("modes_built")),
                _decode_attr(overlay_h5.attrs.get("modes_built")),
            )
            if merged_modes is not None:
                dst_h5.attrs["modes_built"] = merged_modes

            if "bifurcate_tolls" in overlay_h5.attrs:
                overlay_bif = _decode_attr(overlay_h5.attrs["bifurcate_tolls"])
                base_bif = _decode_attr(base_h5.attrs.get("bifurcate_tolls"))
                if overlay_bif == "true" or base_bif == "true":
                    dst_h5.attrs["bifurcate_tolls"] = "true"
                elif overlay_bif is not None:
                    dst_h5.attrs["bifurcate_tolls"] = overlay_bif

            # Copy /lookup datasets and attributes from baseline.
            dst_lookup = dst_h5.create_group("lookup")
            base_lookup = base_h5["lookup"]
            for lk_name in sorted(base_lookup.keys()):
                src_ds = base_lookup[lk_name]
                dst_ds = dst_lookup.create_dataset(lk_name, data=src_ds[:])
                for ak, av in src_ds.attrs.items():
                    dst_ds.attrs[ak] = av

            # Copy baseline /data matrices, then overwrite/add overlay matrices.
            dst_data = dst_h5.create_group("data")
            overlay_set = set(overlay_names)
            expected_shape = (zone_count, zone_count)

            for name in base_names:
                if name in overlay_set:
                    continue
                src_ds = base_data[name]
                if src_ds.shape != expected_shape:
                    raise ValueError(
                        f"Baseline matrix {name!r} has shape {src_ds.shape}, expected {expected_shape}."
                    )
                dst_ds = dst_data.create_dataset(
                    name, data=np.asarray(src_ds[:], dtype=np.float32)
                )
                for ak, av in src_ds.attrs.items():
                    dst_ds.attrs[ak] = av

            overwritten_count = 0
            added_count = 0
            base_set = set(base_names)
            for name in overlay_names:
                src_ds = overlay_data[name]
                if src_ds.shape != expected_shape:
                    raise ValueError(
                        f"Overlay matrix {name!r} has shape {src_ds.shape}, expected {expected_shape}."
                    )
                dst_ds = dst_data.create_dataset(
                    name, data=np.asarray(src_ds[:], dtype=np.float32)
                )
                for ak, av in src_ds.attrs.items():
                    dst_ds.attrs[ak] = av
                if name in base_set:
                    overwritten_count += 1
                else:
                    added_count += 1

            logical_hex = compute_omx_logical_matrices_sha256(dst_h5)
            logical_identity = f"sha256:logical_matrices:{logical_hex}"
            dst_h5.attrs["logical_matrices_sha256"] = logical_identity
            output_matrix_count = len(dst_data.keys())

        tmp_out_path.replace(out_path)
    except Exception:
        if tmp_out_path.exists():
            tmp_out_path.unlink()
        raise

    sidecar_path: Path | None = None
    if emit_provenance_sidecar:
        sidecar_path, _ = write_skim_provenance_sidecar(
            out_path,
            producer_step=producer_step,
            run_id=run_id,
            scenario=scenario,
            region=region,
            year=year,
            iteration=iteration,
            tracker_db_path=tracker_db_path,
            extra_metadata={
                "merger_version": FULL_SKIM_MERGER_VERSION,
                "baseline_omx_path": str(base_path),
                "overlay_omx_path": str(overlay_path),
                "overwritten_matrix_count": overwritten_count,
                "added_matrix_count": added_count,
                "logical_matrices_sha256": logical_identity,
            },
        )

    logger.info(
        "[FullSkimMerger] Merged %s (%d matrices) + %s (%d selected) -> %s (%d matrices, overwritten=%d, added=%d, logical_sha256=%s)",
        base_path,
        len(base_names),
        overlay_path,
        len(overlay_names),
        out_path,
        output_matrix_count,
        overwritten_count,
        added_count,
        logical_identity,
    )

    return FullSkimMergeReport(
        baseline_omx_path=base_path,
        overlay_omx_path=overlay_path,
        output_omx_path=out_path,
        provenance_sidecar_path=sidecar_path,
        zone_count=zone_count,
        baseline_matrix_count=len(base_names),
        overlay_matrix_count=len(overlay_names),
        overwritten_matrix_count=overwritten_count,
        added_matrix_count=added_count,
        output_matrix_count=output_matrix_count,
        logical_matrices_sha256=logical_identity,
        config_facet=cfg.to_consist_facet(),
    )


def _sidecar_artifact_kwargs(sidecar_path: Path | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if sidecar_path is not None and sidecar_path.is_file():
        prov_payload = read_skim_provenance_sidecar(sidecar_path)
        meta["skim_provenance"] = prov_payload
        identity = prov_payload.get("identity")
        if isinstance(identity, str) and identity.startswith("sha256:file:"):
            meta["admission_file_identity"] = identity
        logical_val = prov_payload.get("skim_metadata", {}).get(
            "logical_matrices_sha256"
        ) or prov_payload.get("logical_matrices_sha256")
        if isinstance(logical_val, str) and logical_val.strip():
            norm_logical = normalize_logical_matrices_identity(logical_val)
            if norm_logical:
                meta["logical_identity"] = norm_logical
                meta["logical_profile"] = "float32_matrices_v1"
    return meta


def run_tracked_full_skim_merge(
    baseline_omx_path: Path | str,
    overlay_omx_path: Path | str,
    output_omx_path: Path | str,
    *,
    config: FullSkimMergeConfig | None = None,
    converted_output_omx_path: Path | str | None = None,
    conversion_config: FullSkimConversionConfig | None = None,
    tracker_db_path: Path | str | None = None,
    run_dir: Path | str | None = None,
    run_id: str | None = None,
    scenario: str | None = None,
    region: str | None = None,
    year: int | None = None,
    iteration: int | None = None,
) -> FullSkimMergeReport:
    """Execute OMX merge (and optional ActivitySim conversion) inside a Consist-tracked run."""
    cfg = config or FullSkimMergeConfig()
    base_path = Path(baseline_omx_path).resolve()
    overlay_path = Path(overlay_omx_path).resolve()
    out_path = Path(output_omx_path).resolve()
    conv_out_path = (
        Path(converted_output_omx_path).resolve()
        if converted_output_omx_path is not None
        else None
    )

    resolved_run_dir = (
        Path(run_dir).resolve() if run_dir is not None else out_path.parent.resolve()
    )
    resolved_db_path = (
        Path(tracker_db_path).resolve()
        if tracker_db_path is not None
        else (resolved_run_dir / ".consist" / "provenance.duckdb")
    )
    resolved_db_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_run_id = run_id or f"beam_full_skim_omx_merger_{timestamp}"

    tracker = Tracker(
        run_dir=resolved_run_dir,
        db_path=resolved_db_path,
    )
    with tracker.start_run(
        run_id=resolved_run_id,
        model="beam_full_skim_omx_merger",
        config=cfg.to_consist_facet(),
        year=year,
        iteration=iteration,
        tags=["skims", "activitysim", "omx_merge"],
    ):
        cr.log_artifact(
            str(base_path),
            key="baseline_beam_full_skims",
            direction="input",
        )
        cr.log_artifact(
            str(overlay_path),
            key="overlay_beam_full_skims",
            direction="input",
        )
        report = merge_beam_full_skims_omx(
            base_path,
            overlay_path,
            out_path,
            config=cfg,
            emit_provenance_sidecar=True,
            producer_step="beam_full_skim_omx_merger",
            run_id=resolved_run_id,
            scenario=scenario,
            region=region,
            year=year,
            iteration=iteration,
            tracker_db_path=resolved_db_path,
        )
        cr.log_artifact(
            str(out_path),
            key="merged_beam_full_skims",
            direction="output",
            **_sidecar_artifact_kwargs(report.provenance_sidecar_path),
        )

        if conv_out_path is not None:
            conv_cfg = conversion_config or FullSkimConversionConfig()
            conv_report = convert_beam_full_skims_to_activitysim_omx(
                out_path,
                conv_out_path,
                config=conv_cfg,
                emit_provenance_sidecar=True,
                producer_step="beam_full_skim_omx_converter",
                run_id=resolved_run_id,
                scenario=scenario,
                region=region,
                year=year,
                iteration=iteration,
                tracker_db_path=resolved_db_path,
            )
            report.conversion_report = conv_report
            cr.log_artifact(
                str(conv_out_path),
                key="final_skims_omx",
                direction="output",
                **_sidecar_artifact_kwargs(conv_report.provenance_sidecar_path),
            )

    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge a partial BEAM FullSkimsCreatorApp OMX overlay (e.g., drive-only) "
            "into a baseline OMX file with Consist provenance tracking."
        )
    )
    parser.add_argument(
        "--baseline",
        "-b",
        required=True,
        type=Path,
        help="Path to baseline BEAM .omx file.",
    )
    parser.add_argument(
        "--overlay",
        "-v",
        required=True,
        type=Path,
        help="Path to partial overlay BEAM .omx file (e.g., drive-only).",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="Path to write merged BEAM .omx file.",
    )
    parser.add_argument(
        "--converted-output",
        type=Path,
        default=None,
        help="Optional path to also write ActivitySim-converted .omx from the merged file.",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        dest="prefixes",
        default=None,
        help="Optional matrix-name prefix filter (repeatable, e.g. --prefix SOV_ --prefix SOVTOLL_).",
    )
    parser.add_argument(
        "--tracker-db",
        type=Path,
        default=None,
        help="Consist DuckDB path (default: <run-dir>/.consist/provenance.duckdb).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Consist run directory (default: output parent directory).",
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--region", type=str, default=None)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Skip Consist Tracker DB logging (still writes provenance JSON sidecar).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    cfg = FullSkimMergeConfig(
        matrix_prefixes=tuple(args.prefixes) if args.prefixes else None
    )
    if args.no_track:
        report = merge_beam_full_skims_omx(
            args.baseline,
            args.overlay,
            args.output,
            config=cfg,
            emit_provenance_sidecar=True,
        )
        if args.converted_output is not None:
            convert_beam_full_skims_to_activitysim_omx(
                args.output,
                args.converted_output,
                emit_provenance_sidecar=True,
            )
    else:
        run_tracked_full_skim_merge(
            args.baseline,
            args.overlay,
            args.output,
            config=cfg,
            converted_output_omx_path=args.converted_output,
            tracker_db_path=args.tracker_db,
            run_dir=args.run_dir,
            run_id=args.run_id,
            scenario=args.scenario,
            region=args.region,
            year=args.year,
            iteration=args.iteration,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
