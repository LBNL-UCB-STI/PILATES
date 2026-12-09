"""Tests for Consist-tracked BEAM full-skim OMX merger."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from pilates.beam.full_skim_converter import (
    CONVERTED_ATTR_KEY,
    convert_beam_full_skims_to_activitysim_omx,
)
from pilates.beam.full_skim_merger import (
    FullSkimMergeConfig,
    merge_beam_full_skims_omx,
    run_tracked_full_skim_merge,
)
from pilates.beam.skim_provenance import compute_omx_logical_matrices_sha256


def _write_omx(
    path: Path,
    *,
    zones: list[int],
    matrices: dict[str, np.ndarray],
    modes_built: str = "drive,transit,walk",
    bifurcate_tolls: str = "true",
    skims_geo_type: str = "taz",
    converted: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["taz_count"] = np.int32(len(zones))
        f.attrs["modes_built"] = modes_built
        f.attrs["bifurcate_tolls"] = bifurcate_tolls
        f.attrs["skims_geo_type"] = skims_geo_type
        f.attrs["beam_skims_schema_version"] = "1.0"
        if converted:
            f.attrs[CONVERTED_ATTR_KEY] = True

        lk = f.create_group("lookup")
        lk.create_dataset("zone_number", data=np.asarray(zones, dtype=np.int32))

        data = f.create_group("data")
        for name, arr in matrices.items():
            ds = data.create_dataset(name, data=np.asarray(arr, dtype=np.float32))
            ds.attrs["measure"] = name.split("_")[-3] if "__" in name else name

        hex_digest = compute_omx_logical_matrices_sha256(f)
        f.attrs["logical_matrices_sha256"] = f"sha256:logical_matrices:{hex_digest}"


def _sample_baseline_matrices(n: int = 3) -> dict[str, np.ndarray]:
    base_time = np.array(
        [[0.0, 12.0, 20.0], [12.0, 0.0, 15.0], [20.0, 15.0, 0.0]], dtype=np.float32
    )
    base_dist = np.array(
        [[0.0, 8.0, 14.0], [8.0, 0.0, 10.0], [14.0, 10.0, 0.0]], dtype=np.float32
    )
    wlk_ivt = np.array(
        [[0.0, 25.0, 35.0], [25.0, 0.0, 30.0], [35.0, 30.0, 0.0]], dtype=np.float32
    )
    zeros = np.zeros((n, n), dtype=np.float32)

    mats: dict[str, np.ndarray] = {}
    for tp in ("EA", "AM", "MD", "PM", "EV"):
        mats[f"SOV_TIME__{tp}"] = base_time.copy()
        mats[f"SOV_DIST__{tp}"] = base_dist.copy()
        mats[f"SOV_BTOLL__{tp}"] = zeros.copy()
        mats[f"SOVTOLL_TIME__{tp}"] = base_time.copy()
        mats[f"SOVTOLL_DIST__{tp}"] = base_dist.copy()
        mats[f"SOVTOLL_BTOLL__{tp}"] = zeros.copy()
        mats[f"SOVTOLL_VTOLL__{tp}"] = zeros.copy()
        mats[f"WALK_TIME__{tp}"] = base_time * 3.0
        mats[f"WALK_DIST__{tp}"] = base_dist.copy()
        mats[f"BIKE_TIME__{tp}"] = base_time * 1.5
        mats[f"BIKE_DIST__{tp}"] = base_dist.copy()
        mats[f"WLK_LOC_WLK_TOTIVT__{tp}"] = wlk_ivt.copy()
        mats[f"WLK_LOC_WLK_IWAIT__{tp}"] = np.full((n, n), 5.0, dtype=np.float32)
        mats[f"WLK_LOC_WLK_XWAIT__{tp}"] = zeros.copy()
        mats[f"WLK_LOC_WLK_WACC__{tp}"] = np.full((n, n), 4.0, dtype=np.float32)
        mats[f"WLK_LOC_WLK_WAUX__{tp}"] = zeros.copy()
        mats[f"WLK_LOC_WLK_WEGR__{tp}"] = np.full((n, n), 4.0, dtype=np.float32)
        mats[f"WLK_LOC_WLK_FAR__{tp}"] = np.full((n, n), 250.0, dtype=np.float32)
        mats[f"WLK_LOC_WLK_BOARDS__{tp}"] = np.ones((n, n), dtype=np.float32)
        mats[f"WLK_LOC_WLK_TRIPS__{tp}"] = np.ones((n, n), dtype=np.float32)
        mats[f"WLK_LOC_WLK_FAILURES__{tp}"] = zeros.copy()
    return mats


def _sample_drive_overlay_matrices(n: int = 3) -> dict[str, np.ndarray]:
    # Updated bifurcated SOV (detour) and SOVTOLL (tolled)
    sov_time = np.array(
        [[0.0, 40.0, 20.0], [40.0, 0.0, 15.0], [20.0, 15.0, 0.0]], dtype=np.float32
    )
    sov_dist = np.array(
        [[0.0, 30.0, 14.0], [30.0, 0.0, 10.0], [14.0, 10.0, 0.0]], dtype=np.float32
    )
    sovtoll_time = np.array(
        [[0.0, 12.0, 20.0], [12.0, 0.0, 15.0], [20.0, 15.0, 0.0]], dtype=np.float32
    )
    sovtoll_dist = np.array(
        [[0.0, 8.0, 14.0], [8.0, 0.0, 10.0], [14.0, 10.0, 0.0]], dtype=np.float32
    )
    vtoll = np.array(
        [[0.0, 700.0, 0.0], [700.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32
    )
    zeros = np.zeros((n, n), dtype=np.float32)

    mats: dict[str, np.ndarray] = {}
    for tp in ("EA", "AM", "MD", "PM", "EV"):
        mats[f"SOV_TIME__{tp}"] = sov_time.copy()
        mats[f"SOV_DIST__{tp}"] = sov_dist.copy()
        mats[f"SOV_BTOLL__{tp}"] = zeros.copy()
        mats[f"SOVTOLL_TIME__{tp}"] = sovtoll_time.copy()
        mats[f"SOVTOLL_DIST__{tp}"] = sovtoll_dist.copy()
        mats[f"SOVTOLL_BTOLL__{tp}"] = zeros.copy()
        mats[f"SOVTOLL_VTOLL__{tp}"] = vtoll.copy()
    return mats


def test_merge_and_convert_updates_sov_hov_rh_and_preserves_transit(
    tmp_path: Path,
) -> None:
    zones = [10, 20, 30]
    base_path = tmp_path / "baseline.omx"
    overlay_path = tmp_path / "drive_overlay.omx"
    merged_path = tmp_path / "merged_raw.omx"
    converted_path = tmp_path / "final_skims.omx"

    _write_omx(
        base_path,
        zones=zones,
        matrices=_sample_baseline_matrices(),
        modes_built="transit,walk",
        bifurcate_tolls="false",
    )
    _write_omx(
        overlay_path,
        zones=zones,
        matrices=_sample_drive_overlay_matrices(),
        modes_built="drive",
        bifurcate_tolls="true",
    )

    report = merge_beam_full_skims_omx(base_path, overlay_path, merged_path)
    assert report.zone_count == 3
    assert report.overwritten_matrix_count == 35  # 7 SOV/SOVTOLL matrices * 5 periods
    assert report.added_matrix_count == 0
    assert report.provenance_sidecar_path is not None
    assert report.provenance_sidecar_path.is_file()

    with h5py.File(merged_path, "r") as f:
        assert f.attrs["modes_built"] == "drive,transit,walk"
        assert f.attrs["bifurcate_tolls"] == "true"
        expected_hex = compute_omx_logical_matrices_sha256(f)
        assert (
            f.attrs["logical_matrices_sha256"]
            == f"sha256:logical_matrices:{expected_hex}"
        )
        # Updated SOV detour and SOVTOLL toll
        assert float(f["/data/SOV_TIME__AM"][0, 1]) == pytest.approx(40.0)
        assert float(f["/data/SOVTOLL_VTOLL__AM"][0, 1]) == pytest.approx(700.0)
        # Untouched transit
        assert float(f["/data/WLK_LOC_WLK_TOTIVT__AM"][0, 1]) == pytest.approx(25.0)

    # Downstream ActivitySim converter consumes merged raw OMX cleanly
    conv_report = convert_beam_full_skims_to_activitysim_omx(
        merged_path, converted_path
    )
    assert conv_report.output_matrix_count > 0
    with h5py.File(converted_path, "r") as f:
        assert float(f["/data/SOV_TIME__AM"][0, 1]) == pytest.approx(40.0)
        assert float(f["/data/HOV2_TIME__AM"][0, 1]) == pytest.approx(40.0)
        assert float(f["/data/HOV2TOLL_VTOLL__AM"][0, 1]) == pytest.approx(700.0)
        # Transit scaled by 100.0
        assert float(f["/data/WLK_LOC_WLK_TOTIVT__AM"][0, 1]) == pytest.approx(2500.0)


def test_run_tracked_full_skim_merge_with_conversion(tmp_path: Path) -> None:
    zones = [1, 2, 3]
    base_path = tmp_path / "baseline.omx"
    overlay_path = tmp_path / "overlay.omx"
    merged_path = tmp_path / "merged.omx"
    converted_path = tmp_path / "converted.omx"
    db_path = tmp_path / ".consist" / "provenance.duckdb"

    _write_omx(base_path, zones=zones, matrices=_sample_baseline_matrices())
    _write_omx(
        overlay_path,
        zones=zones,
        matrices=_sample_drive_overlay_matrices(),
        modes_built="drive",
    )

    report = run_tracked_full_skim_merge(
        base_path,
        overlay_path,
        merged_path,
        converted_output_omx_path=converted_path,
        tracker_db_path=db_path,
        run_dir=tmp_path,
        run_id="test_merge_run_1",
        scenario="sfbay-drive-patch",
        region="sfbay",
        year=2019,
        iteration=0,
    )
    assert merged_path.is_file()
    assert converted_path.is_file()
    assert db_path.is_file()
    assert report.conversion_report is not None
    assert report.conversion_report.output_omx_path == converted_path.resolve()


def test_merge_rejects_mismatched_zones_and_conversion_state(tmp_path: Path) -> None:
    base_path = tmp_path / "base.omx"
    bad_zones_path = tmp_path / "bad_zones.omx"
    converted_path = tmp_path / "already_converted.omx"
    out_path = tmp_path / "out.omx"

    _write_omx(base_path, zones=[1, 2, 3], matrices=_sample_baseline_matrices())
    _write_omx(
        bad_zones_path,
        zones=[1, 2, 99],
        matrices=_sample_drive_overlay_matrices(),
        modes_built="drive",
    )
    _write_omx(
        converted_path,
        zones=[1, 2, 3],
        matrices=_sample_drive_overlay_matrices(),
        modes_built="drive",
        converted=True,
    )

    with pytest.raises(ValueError, match="Zone lookup mismatch"):
        merge_beam_full_skims_omx(base_path, bad_zones_path, out_path)

    with pytest.raises(ValueError, match="mismatched"):
        merge_beam_full_skims_omx(base_path, converted_path, out_path)


def test_merge_supports_prefix_filter_and_in_place_output(tmp_path: Path) -> None:
    zones = [1, 2, 3]
    base_path = tmp_path / "base.omx"
    overlay_path = tmp_path / "overlay.omx"

    _write_omx(base_path, zones=zones, matrices=_sample_baseline_matrices())
    _write_omx(
        overlay_path,
        zones=zones,
        matrices=_sample_drive_overlay_matrices(),
        modes_built="drive",
    )

    # Filter only SOVTOLL_ matrices, writing in-place to base_path
    report = merge_beam_full_skims_omx(
        base_path,
        overlay_path,
        base_path,
        config=FullSkimMergeConfig(matrix_prefixes=("SOVTOLL_",)),
    )
    assert report.overwritten_matrix_count == 20  # 4 SOVTOLL matrices * 5 periods
    with h5py.File(base_path, "r") as f:
        # SOVTOLL updated, SOV_TIME untouched
        assert float(f["/data/SOVTOLL_VTOLL__AM"][0, 1]) == pytest.approx(700.0)
        assert float(f["/data/SOV_TIME__AM"][0, 1]) == pytest.approx(12.0)
