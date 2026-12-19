"""Unit tests for scripts/repair_zero_od_skims.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import openmatrix as omx
import pandas as pd
import xarray as xr

SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "repair_zero_od_skims.py"
)
AUTO_PREFIXES = ("SOV", "SOVTOLL", "HOV2", "HOV2TOLL", "HOV3", "HOV3TOLL")
FREE_PREFIXES = ("SOV", "HOV2", "HOV3")
TOLL_PREFIXES = ("SOVTOLL", "HOV2TOLL", "HOV3TOLL")


def _build_synthetic_inputs(
    tmp_path: Path,
) -> tuple[Path, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 4x4 synthetic matrices exercising all 3 repair tiers across SOV/HOV2/HOV3.

    Off-diagonal zero injection:
      - (0, 1): Tier 1 — free auto = 0, paired toll > 0 (toll time = 90.0 < 120.0 cap).
      - (0, 2): Tier 2 — both free & toll = 0 in (0, 2), positive in (2, 0).
      - (1, 3) & (3, 1): Tier 3 — both directions 0 in DIST, DISTWALK, DISTBIKE,
        all auto DIST/TIME, and WALK_TIME/BIKE_TIME.
    """
    # Zones spaced ~60-180 miles apart in latitude so DIST >= 40 mi for fitting.
    zones_df = pd.DataFrame(
        {
            "TAZ": [1, 2, 3, 4],
            "lon": [-122.4, -122.4, -122.4, -122.4],
            "lat": [37.0, 38.0, 39.0, 40.0],
        }
    )
    zones_csv = tmp_path / "zones.csv"
    zones_df.to_csv(zones_csv, index=False)

    base_dist = np.array(
        [
            [0.0, 70.0, 140.0, 210.0],
            [72.0, 0.0, 75.0, 145.0],
            [142.0, 74.0, 0.0, 68.0],
            [212.0, 144.0, 70.0, 0.0],
        ],
        dtype=np.float32,
    )
    # 50 mph baseline travel time for free, slightly faster (45 mph? no, 55 mph) for toll.
    base_free_time = (base_dist / 50.0 * 60.0).astype(np.float32)
    base_toll_time = (base_dist / 55.0 * 60.0).astype(np.float32)
    # Set (0, 1) toll time to 90.0 min (below 120.0 cap) to test cap floor.
    base_toll_time[0, 1] = 90.0
    base_toll_dist = base_dist.copy()
    base_toll_dist[0, 1] = 73.5

    mat_2d: dict[str, np.ndarray] = {
        "DIST": base_dist.copy(),
        "DISTWALK": base_dist.copy(),
        "DISTBIKE": base_dist.copy(),
        "WALK_TIME": (base_dist * 20.0).astype(np.float32),
        "BIKE_TIME": (base_dist * 5.0).astype(np.float32),
    }
    for name in ("DIST", "DISTWALK", "DISTBIKE", "WALK_TIME", "BIKE_TIME"):
        mat_2d[name][1, 3] = 0.0
        mat_2d[name][3, 1] = 0.0

    mat_3d: dict[str, np.ndarray] = {}
    for prefix in AUTO_PREFIXES:
        is_free = prefix in FREE_PREFIXES
        d = base_dist.copy() if is_free else base_toll_dist.copy()
        t = base_free_time.copy() if is_free else base_toll_time.copy()
        # Slightly distinct HOV2/HOV3 toll distances to confirm paired toll lookup is used.
        if prefix == "HOV2TOLL":
            d[0, 1] = 74.0
        elif prefix == "HOV3TOLL":
            d[0, 1] = 75.0
        # Tier 1: free = 0 at (0, 1), toll > 0 at (0, 1).
        if is_free:
            d[0, 1] = 0.0
            t[0, 1] = 0.0
        # Tier 2: both free & toll = 0 at (0, 2), positive at (2, 0).
        d[0, 2] = 0.0
        t[0, 2] = 0.0
        # Tier 3: both directions 0 at (1, 3) and (3, 1).
        d[1, 3] = 0.0
        d[3, 1] = 0.0
        t[1, 3] = 0.0
        t[3, 1] = 0.0
        mat_3d[f"{prefix}_DIST"] = d
        mat_3d[f"{prefix}_TIME"] = t

    # Untouched toll matrix with legitimate zeros on non-tolled ODs.
    vtoll = np.zeros((4, 4), dtype=np.float32)
    vtoll[0, 1] = 450.0
    mat_3d["SOVTOLL_VTOLL"] = vtoll
    return zones_csv, mat_2d, mat_3d


def _offdiag_zeros(arr: np.ndarray) -> int:
    off = ~np.eye(arr.shape[0], dtype=bool)
    return int((off & (~np.isfinite(arr) | (arr <= 0.0))).sum())


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_repair_omx_all_auto_families(tmp_path: Path) -> None:
    zones_csv, mat_2d, mat_3d = _build_synthetic_inputs(tmp_path)
    in_omx = tmp_path / "in.omx"
    out_omx = tmp_path / "out.omx"
    report_json = tmp_path / "report.json"

    with omx.open_file(str(in_omx), "w") as f:
        for k, v in mat_2d.items():
            f[k] = v
        for k, v in mat_3d.items():
            f[f"{k}__AM"] = v
        f.create_mapping("TAZ", [1, 2, 3, 4])

    _run_cli(
        str(in_omx),
        "--output",
        str(out_omx),
        "--zones",
        str(zones_csv),
        "--report-json",
        str(report_json),
    )

    with omx.open_file(str(out_omx), "r") as f:
        # Every 2D and auto matrix has 0 off-diagonal zeros and preserved 0 diagonal.
        for name in (
            *mat_2d.keys(),
            *(f"{p}_DIST__AM" for p in AUTO_PREFIXES),
            *(f"{p}_TIME__AM" for p in AUTO_PREFIXES),
        ):
            arr = np.asarray(f[name])
            assert _offdiag_zeros(arr) == 0, f"{name} still has off-diagonal zeros"
            assert np.all(np.diag(arr) == 0.0), f"{name} diagonal modified"

        # Tier 1: paired toll distance & capped toll time copied to free matrices.
        assert np.isclose(f["SOV_DIST__AM"][0, 1], 73.5)
        assert np.isclose(f["HOV2_DIST__AM"][0, 1], 74.0)
        assert np.isclose(f["HOV3_DIST__AM"][0, 1], 75.0)
        for prefix in FREE_PREFIXES:
            assert np.isclose(f[f"{prefix}_TIME__AM"][0, 1], 120.0)

        # Tier 2: transpose filled both free and toll at (0, 2) from (2, 0).
        for prefix in AUTO_PREFIXES:
            assert np.isclose(
                f[f"{prefix}_DIST__AM"][0, 2], f[f"{prefix}_DIST__AM"][2, 0]
            )
            assert np.isclose(
                f[f"{prefix}_TIME__AM"][0, 2], f[f"{prefix}_TIME__AM"][2, 0]
            )

        # Tier 3: derived non-motorized times imputed from repaired distances.
        assert np.isclose(f["WALK_TIME"][1, 3], f["DISTWALK"][1, 3] * 20.0, rtol=1e-4)
        assert np.isclose(f["BIKE_TIME"][1, 3], f["DISTBIKE"][1, 3] * 5.0, rtol=1e-4)

        # Untouched toll matrix preserved identically.
        np.testing.assert_array_equal(
            np.asarray(f["SOVTOLL_VTOLL__AM"]), mat_3d["SOVTOLL_VTOLL"]
        )

    # Input OMX must remain unmodified.
    with omx.open_file(str(in_omx), "r") as f_in:
        assert f_in["SOV_TIME__AM"][0, 1] == 0.0
        assert f_in["HOV2_TIME__AM"][0, 1] == 0.0
        assert f_in["HOV3_TIME__AM"][0, 1] == 0.0

    report = json.loads(report_json.read_text(encoding="utf-8"))
    reported_vars = {entry["variable"] for entry in report["stats"]}
    for prefix in AUTO_PREFIXES:
        assert f"{prefix}_DIST" in reported_vars
        assert f"{prefix}_TIME" in reported_vars


def test_repair_zarr_all_auto_families(tmp_path: Path) -> None:
    zones_csv, mat_2d, mat_3d = _build_synthetic_inputs(tmp_path)
    in_zarr = tmp_path / "in.zarr"
    out_zarr = tmp_path / "out.zarr"

    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        k: (("otaz", "dtaz"), v) for k, v in mat_2d.items()
    }
    for k, v in mat_3d.items():
        data_vars[k] = (("time_period", "otaz", "dtaz"), v[None, :, :])

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={"time_period": ["AM"], "otaz": [0, 1, 2, 3], "dtaz": [0, 1, 2, 3]},
    )
    ds.to_zarr(in_zarr, mode="w")

    _run_cli(str(in_zarr), "--output", str(out_zarr), "--zones", str(zones_csv))

    out_ds = xr.open_zarr(out_zarr)
    for name in mat_2d:
        arr = np.asarray(out_ds[name].values)
        assert _offdiag_zeros(arr) == 0, f"{name} still has off-diagonal zeros"
    for prefix in AUTO_PREFIXES:
        for measure in ("DIST", "TIME"):
            var = f"{prefix}_{measure}"
            arr = np.asarray(out_ds[var].sel(time_period="AM").values)
            assert _offdiag_zeros(arr) == 0, f"{var} still has off-diagonal zeros"
            assert np.all(np.diag(arr) == 0.0)

    assert np.isclose(out_ds["HOV2_DIST"].sel(time_period="AM").values[0, 1], 74.0)
    assert np.isclose(out_ds["HOV3_DIST"].sel(time_period="AM").values[0, 1], 75.0)
    for prefix in FREE_PREFIXES:
        assert np.isclose(
            out_ds[f"{prefix}_TIME"].sel(time_period="AM").values[0, 1], 120.0
        )
    for prefix in TOLL_PREFIXES:
        assert out_ds[f"{prefix}_TIME"].sel(time_period="AM").values[0, 1] < 120.0
    np.testing.assert_array_equal(
        np.asarray(out_ds["SOVTOLL_VTOLL"].sel(time_period="AM").values),
        mat_3d["SOVTOLL_VTOLL"],
    )


def test_dry_run_reports_all_families_without_writing_output(tmp_path: Path) -> None:
    zones_csv, mat_2d, mat_3d = _build_synthetic_inputs(tmp_path)
    in_omx = tmp_path / "in.omx"
    report_json = tmp_path / "dry_report.json"

    with omx.open_file(str(in_omx), "w") as f:
        for k, v in mat_2d.items():
            f[k] = v
        for k, v in mat_3d.items():
            f[f"{k}__AM"] = v
        f.create_mapping("TAZ", [1, 2, 3, 4])

    _run_cli(
        str(in_omx),
        "--dry-run",
        "--zones",
        str(zones_csv),
        "--report-json",
        str(report_json),
    )

    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["output_path"] is None
    reported_vars = {entry["variable"] for entry in report["stats"]}
    for prefix in AUTO_PREFIXES:
        assert f"{prefix}_DIST" in reported_vars
        assert f"{prefix}_TIME" in reported_vars


def test_repair_h5py_array_omx_matches_full_skim_converter(tmp_path: Path) -> None:
    zones_csv, mat_2d, mat_3d = _build_synthetic_inputs(tmp_path)
    in_omx = tmp_path / "h5_array.omx"
    out_omx = tmp_path / "h5_array_repaired.omx"
    dry_report_json = tmp_path / "h5_dry_report.json"

    with h5py.File(in_omx, "w") as h5f:
        h5f.attrs["SHAPE"] = np.array([4, 4], dtype=np.int32)
        lookup = h5f.create_group("lookup")
        lookup.create_dataset("TAZ", data=np.array([1, 2, 3, 4], dtype=np.int64))
        data_group = h5f.create_group("data")
        for k, v in mat_2d.items():
            ds = data_group.create_dataset(
                k, data=v, dtype="f4", compression="gzip", compression_opts=1
            )
            ds.attrs["CLASS"] = np.bytes_("ARRAY")
        for k, v in mat_3d.items():
            ds = data_group.create_dataset(
                f"{k}__AM", data=v, dtype="f4", compression="gzip", compression_opts=1
            )
            ds.attrs["CLASS"] = np.bytes_("ARRAY")

    dry_proc = _run_cli(
        str(in_omx),
        "--dry-run",
        "--zones",
        str(zones_csv),
        "--report-json",
        str(dry_report_json),
    )
    assert "No matching variables found." not in dry_proc.stdout
    dry_report = json.loads(dry_report_json.read_text(encoding="utf-8"))
    reported_vars = {entry["variable"] for entry in dry_report["stats"]}
    for name in ("DIST", "DISTWALK", "DISTBIKE"):
        assert name in reported_vars
    for prefix in AUTO_PREFIXES:
        assert f"{prefix}_DIST" in reported_vars
        assert f"{prefix}_TIME" in reported_vars

    _run_cli(
        str(in_omx),
        "--output",
        str(out_omx),
        "--zones",
        str(zones_csv),
    )

    with h5py.File(out_omx, "r") as h5_out:
        data_out = h5_out["data"]
        for name in (
            *mat_2d.keys(),
            *(f"{p}_DIST__AM" for p in AUTO_PREFIXES),
            *(f"{p}_TIME__AM" for p in AUTO_PREFIXES),
        ):
            arr = np.asarray(data_out[name][...])
            assert _offdiag_zeros(arr) == 0, f"{name} still has off-diagonal zeros"
            assert np.all(np.diag(arr) == 0.0), f"{name} diagonal modified"
        np.testing.assert_array_equal(
            np.asarray(data_out["SOVTOLL_VTOLL__AM"][...]),
            mat_3d["SOVTOLL_VTOLL"],
        )
