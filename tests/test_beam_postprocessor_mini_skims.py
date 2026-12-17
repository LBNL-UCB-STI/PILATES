from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import xarray as xr
import pandas as pd

from pilates.beam import postprocessor as pp
from pilates.beam.postprocessor import copy_skims_for_unobserved_modes


def _copy_mini_skims(tmp_path: Path) -> Path:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "skims"
    source = fixtures_dir / "mini_skims.zarr"
    target = tmp_path / "mini_skims.zarr"
    shutil.copytree(source, target)
    return target


def _copy_expected_skims(tmp_path: Path) -> Path:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "skims"
    source = fixtures_dir / "mini_skims_expected.zarr"
    target = tmp_path / "mini_skims_expected.zarr"
    shutil.copytree(source, target)
    return target


def _write_zeroed_main_from_mini(tmp_path: Path, mini_path: Path) -> Path:
    main_path = tmp_path / "main_skims.zarr"
    src = xr.open_zarr(mini_path, consolidated=True)
    try:
        zero_vars = {}
        for name, da in src.data_vars.items():
            zero_vars[name] = (da.dims, np.zeros(da.shape, dtype=da.dtype))
        ds = xr.Dataset(zero_vars, coords=src.coords, attrs=src.attrs)
        for name in ds.variables:
            ds[name].encoding = {}
        ds.to_zarr(main_path, mode="w", consolidated=True, zarr_format=2)
    finally:
        src.close()
    return main_path


def test_mini_skims_fixture_shape(tmp_path) -> None:
    zarr_path = _copy_mini_skims(tmp_path)
    ds = xr.open_zarr(zarr_path, consolidated=True)
    try:
        assert ds.sizes["otaz"] == 5
        assert ds.sizes["dtaz"] == 5
        assert ds.sizes["time_period"] == 5
        assert "SOV_TRIPS" in ds.data_vars
        assert ds["SOV_TRIPS"].shape == (5, 5, 5)
        assert "DISTWALK" in ds.data_vars
        assert ds["DISTWALK"].shape == (5, 5)
    finally:
        ds.close()


def test_copy_skims_for_unobserved_modes_overwrites(tmp_path) -> None:
    zarr_path = _copy_mini_skims(tmp_path)
    ds = xr.open_zarr(zarr_path, consolidated=True)
    try:
        # Force a difference so we can verify overwrite behavior.
        ds["HOV2_TIME"].data[:] = 0.0
        before = ds["HOV2_TIME"].values.copy()
        copy_skims_for_unobserved_modes({"SOV": ["HOV2"]}, ds)
        after = ds["HOV2_TIME"].values
        assert not np.array_equal(before, after)
        assert np.array_equal(after, ds["SOV_TIME"].values)
    finally:
        ds.close()


def test_merge_mini_skims_matches_expected(tmp_path, monkeypatch) -> None:
    mini_path = _copy_mini_skims(tmp_path)
    expected_path = _copy_expected_skims(tmp_path)
    main_path = _write_zeroed_main_from_mini(tmp_path, mini_path)
    output_path = tmp_path / "merged_output_skims.zarr"

    monkeypatch.setattr(
        pp,
        "verify_skim_zone_order",
        lambda settings, skim_file_path, workspace: list(range(5)),
    )
    monkeypatch.setattr(
        pp.zone_utils,
        "load_canonical_zones",
        lambda settings, workspace: pd.DataFrame(index=range(5)),
    )

    def _get_setting(settings, key, default=None):
        if key == "shared.skims.periods":
            return ["EA", "AM", "MD", "PM", "EV"]
        if key == "consolidate_tnc_fleets":
            return True
        if key == "beam.skim_previous_weight":
            return 0.9
        if key == "beam.ridehail_path_map":
            return default
        return default

    monkeypatch.setattr(pp, "get_setting", _get_setting)

    pp._merge_beam_skims_to_zarr(
        all_skims_path=str(main_path),
        iteration_skims_path=str(mini_path),
        beam_output_dir="",
        settings=None,
        workspace=None,
        override=str(mini_path),
        output_skims_path=str(output_path),
    )

    expected = xr.open_zarr(expected_path, consolidated=True)
    actual = xr.open_zarr(output_path, consolidated=False)
    input_store = xr.open_zarr(main_path, consolidated=True)
    try:
        assert set(expected.data_vars) == set(actual.data_vars)
        for name in expected.data_vars:
            np.testing.assert_allclose(
                actual[name].values,
                expected[name].values,
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"Mismatch for {name}",
            )
            assert np.all(input_store[name].values == 0)
    finally:
        expected.close()
        actual.close()
        input_store.close()


def test_merge_mini_skims_normalizes_beam_time_period_labels(
    tmp_path, monkeypatch
) -> None:
    mini_path = _copy_mini_skims(tmp_path)
    main_path = _write_zeroed_main_from_mini(tmp_path, mini_path)
    output_path = tmp_path / "merged_output_skims.zarr"
    beam_like_path = tmp_path / "beam_like_skims.zarr"

    src = xr.open_zarr(mini_path, consolidated=True)
    try:
        beam_like = src.assign_coords(time_period=np.arange(src.sizes["time_period"]))
        beam_like["time_period"].attrs = {
            "_ARRAY_DIMENSIONS": ["time_period"],
            "labels": ["EA", "AM", "MD", "PM", "EV"],
        }
        for name in beam_like.variables:
            beam_like[name].encoding = {}
        beam_like.to_zarr(beam_like_path, mode="w", consolidated=True, zarr_format=2)
    finally:
        src.close()

    monkeypatch.setattr(
        pp,
        "verify_skim_zone_order",
        lambda settings, skim_file_path, workspace: list(range(5)),
    )
    monkeypatch.setattr(
        pp.zone_utils,
        "load_canonical_zones",
        lambda settings, workspace: pd.DataFrame(index=range(5)),
    )

    def _get_setting(settings, key, default=None):
        if key == "shared.skims.periods":
            return ["EA", "AM", "MD", "PM", "EV"]
        if key == "consolidate_tnc_fleets":
            return True
        if key == "beam.skim_previous_weight":
            return 0.9
        if key == "beam.ridehail_path_map":
            return default
        return default

    monkeypatch.setattr(pp, "get_setting", _get_setting)

    pp._merge_beam_skims_to_zarr(
        all_skims_path=str(main_path),
        iteration_skims_path=str(beam_like_path),
        beam_output_dir="",
        settings=SimpleNamespace(),
        workspace=None,
        override=str(beam_like_path),
        output_skims_path=str(output_path),
    )

    actual = xr.open_zarr(output_path, consolidated=False)
    try:
        assert [str(v) for v in actual.coords["time_period"].values] == [
            "EA",
            "AM",
            "MD",
            "PM",
            "EV",
        ]
    finally:
        actual.close()


def _make_toll_skim_dataset(
    path: Path,
    *,
    vars_data: dict[str, np.ndarray],
) -> Path:
    coords = {
        "otaz": np.arange(2),
        "dtaz": np.arange(2),
        "time_period": np.asarray(["EA", "AM"], dtype="<U2"),
    }
    ds = xr.Dataset(
        {
            name: xr.DataArray(
                arr.astype(np.float32),
                dims=("otaz", "dtaz", "time_period"),
            )
            for name, arr in vars_data.items()
        },
        coords=coords,
    )
    ds.to_zarr(path, mode="w", consolidated=True, zarr_format=2)
    ds.close()
    return path


def test_merge_zarr_skims_updates_sovtoll_without_trips_and_guards_zero_time(
    tmp_path, monkeypatch, caplog
) -> None:
    def _grid(val: float) -> np.ndarray:
        return np.full((2, 2, 2), val, dtype=np.float32)

    master_vars = {
        "SOV_TIME": _grid(20.0),
        "SOV_DIST": _grid(10.0),
        "SOV_BTOLL": _grid(500.0),
        "SOV_TRIPS": _grid(1.0),
        "SOV_FAILURES": _grid(0.0),
        "SOVTOLL_TIME": _grid(15.0),
        "SOVTOLL_DIST": _grid(10.0),
        "SOVTOLL_BTOLL": _grid(0.0),
        "SOVTOLL_VTOLL": _grid(700.0),
        "HOV2_TIME": _grid(20.0),
        "HOV2_DIST": _grid(10.0),
        "HOV2_BTOLL": _grid(500.0),
        "HOV2TOLL_TIME": _grid(15.0),
        "HOV2TOLL_DIST": _grid(10.0),
        "HOV2TOLL_VTOLL": _grid(700.0),
        "HOV3_TIME": _grid(20.0),
        "HOV3TOLL_TIME": _grid(15.0),
    }
    main_path = _make_toll_skim_dataset(
        tmp_path / "main_toll.zarr", vars_data=master_vars
    )

    sov_time = _grid(25.0)
    sov_time[0, 1, 0] = 0.0  # Invalid zero-time observation despite SOV_TRIPS > 0
    sov_dist = _grid(12.0)
    sov_dist[0, 1, 0] = 99.0  # Must NOT overwrite base SOV_DIST when SOV_TIME == 0
    sov_btoll = _grid(0.0)  # Valid zero bridge toll when SOV_TIME > 0
    sov_btoll[0, 1, 0] = 999.0  # Must NOT overwrite base SOV_BTOLL when SOV_TIME == 0

    sovtoll_time = _grid(0.0)
    sovtoll_time[1, 0, 1] = 11.0
    sovtoll_dist = _grid(0.0)
    sovtoll_dist[1, 0, 1] = 9.5
    sovtoll_vtoll = _grid(0.0)
    sovtoll_vtoll[1, 0, 1] = 850.0

    partial_vars = {
        "SOV_TRIPS": _grid(2.0),
        "SOV_FAILURES": _grid(0.0),
        "SOV_TIME": sov_time,
        "SOV_DIST": sov_dist,
        "SOV_BTOLL": sov_btoll,
        # Intentionally omit SOVTOLL_TRIPS and SOVTOLL_FAILURES (matches BEAM partial zarr)
        "SOVTOLL_TIME": sovtoll_time,
        "SOVTOLL_DIST": sovtoll_dist,
        "SOVTOLL_VTOLL": sovtoll_vtoll,
    }
    partial_path = _make_toll_skim_dataset(
        tmp_path / "partial_toll.zarr", vars_data=partial_vars
    )
    output_path = tmp_path / "merged_toll.zarr"

    monkeypatch.setattr(
        pp,
        "verify_skim_zone_order",
        lambda settings, skim_file_path, workspace: [0, 1],
    )
    monkeypatch.setattr(
        pp.zone_utils,
        "load_canonical_zones",
        lambda settings, workspace: pd.DataFrame(index=[0, 1]),
    )

    def _get_setting(settings, key, default=None):
        if key == "shared.skims.periods":
            return ["EA", "AM"]
        if key == "consolidate_tnc_fleets":
            return False
        if key == "beam.skim_previous_weight":
            return 0.9
        if key == "beam.ridehail_path_map":
            return {"RH_SOLO": "Solo", "RH_POOLED": "Pooled"}
        return default

    monkeypatch.setattr(pp, "get_setting", _get_setting)

    with caplog.at_level("WARNING"):
        pp._merge_beam_skims_to_zarr(
            all_skims_path=str(main_path),
            iteration_skims_path=str(partial_path),
            beam_output_dir="",
            settings=SimpleNamespace(),
            workspace=None,
            override=str(partial_path),
            output_skims_path=str(output_path),
        )

    assert any("missing SOVTOLL_TRIPS" in rec.message for rec in caplog.records)

    actual = xr.open_zarr(output_path, consolidated=False)
    try:
        # SOV_TIME==0 at (0,1,0) must not erase base SOV_TIME / SOV_DIST / SOV_BTOLL
        assert float(actual["SOV_TIME"].values[0, 1, 0]) == 20.0
        assert float(actual["SOV_DIST"].values[0, 1, 0]) == 10.0
        assert float(actual["SOV_BTOLL"].values[0, 1, 0]) == 500.0
        # Valid SOV_TIME>0 at (0,0,0) updates TIME/DIST and allows BTOLL=0.0
        assert float(actual["SOV_TIME"].values[0, 0, 0]) == 25.0
        assert float(actual["SOV_DIST"].values[0, 0, 0]) == 12.0
        assert float(actual["SOV_BTOLL"].values[0, 0, 0]) == 0.0
        # SOVTOLL merges at (1,0,1) without SOVTOLL_TRIPS and is not clobbered by SOV
        assert float(actual["SOVTOLL_TIME"].values[1, 0, 1]) == 11.0
        assert float(actual["SOVTOLL_DIST"].values[1, 0, 1]) == 9.5
        assert float(actual["SOVTOLL_VTOLL"].values[1, 0, 1]) == 850.0
        # Zero SOVTOLL_TIME at (0,0,0) preserves base SOVTOLL values
        assert float(actual["SOVTOLL_TIME"].values[0, 0, 0]) == 15.0
        assert float(actual["SOVTOLL_VTOLL"].values[0, 0, 0]) == 700.0
        # Unobserved highway copies: SOV -> HOV2/HOV3 and SOVTOLL -> HOV2TOLL/HOV3TOLL
        np.testing.assert_allclose(
            actual["HOV2_TIME"].values, actual["SOV_TIME"].values
        )
        np.testing.assert_allclose(
            actual["HOV3_TIME"].values, actual["SOV_TIME"].values
        )
        np.testing.assert_allclose(
            actual["HOV2TOLL_TIME"].values, actual["SOVTOLL_TIME"].values
        )
        np.testing.assert_allclose(
            actual["HOV2TOLL_VTOLL"].values, actual["SOVTOLL_VTOLL"].values
        )
        np.testing.assert_allclose(
            actual["HOV3TOLL_TIME"].values, actual["SOVTOLL_TIME"].values
        )
    finally:
        actual.close()
