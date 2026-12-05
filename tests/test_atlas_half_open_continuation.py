"""Tests for one-time init_vehicle_fleet, half-open ATLAS evolution, and AtlasContinuation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pilates.config.models import PilatesConfig
from pilates.workflows.dry_run import plan_pilates
from pilates.workflows.scope import StepScope
from pilates.workflows.sim_state import (
    AtlasContinuation,
    AtlasState,
    LandUseState,
    SimState,
)
from pilates.workflows.steps.atlas import (
    _resolve_atlas_datastore_target,
    _resolve_atlas_run_inputs,
    _stage_and_verify_prior_atlas_continuation,
)
from pilates.workspace import Workspace


from tests.conftest import make_conforming_settings


def _atlas_settings(tmp_path: Path, **run_overrides: Any) -> PilatesConfig:
    return make_conforming_settings(
        tmp_path,
        run={
            "start_year": 2017,
            "end_year": 2025,
            "travel_model_freq": 4,
            "vehicle_ownership_freq": 4,
            "models": {
                "land_use": "urbansim",
                "vehicle_ownership": "atlas",
                "activity_demand": "activitysim",
                "travel": None,
            },
            **run_overrides,
        },
    )


def test_dry_run_half_open_atlas_has_zero_duplicate_boundary_years(
    tmp_path: Path,
) -> None:
    settings = _atlas_settings(tmp_path, end_year=2025, travel_model_freq=4)
    plan = plan_pilates(settings, include_postprocessing=False)

    atlas_run_years = [
        step.year for step in plan.steps if step.step_name == "atlas_run"
    ]
    assert atlas_run_years == [2017, 2019, 2021, 2023, 2025]
    assert len(atlas_run_years) == len(set(atlas_run_years))

    usim_run_years = [
        step.year for step in plan.steps if step.step_name == "urbansim_run"
    ]
    assert usim_run_years == [2017, 2021]


def test_dry_run_no_land_use_runs_atlas_init_once_only(tmp_path: Path) -> None:
    settings = _atlas_settings(
        tmp_path,
        end_year=2017,
        models={
            "land_use": None,
            "vehicle_ownership": "atlas",
            "activity_demand": "activitysim",
            "travel": None,
        },
    )
    plan = plan_pilates(settings, include_postprocessing=False)
    atlas_run_years = [
        step.year for step in plan.steps if step.step_name == "atlas_run"
    ]
    assert atlas_run_years == [2017]


def test_resolve_atlas_run_inputs_requires_and_binds_continuation(
    tmp_path: Path,
) -> None:
    settings = _atlas_settings(tmp_path)
    workspace = Workspace(settings, output_path=str(tmp_path), folder_name="ws")
    scope = StepScope(
        start_year=2017,
        year=2019,
        forecast_year=2019,
        main_forecast_year=2021,
        interval_start_year=2017,
        iteration=0,
        full_settings=settings,
    )
    prepared = {
        "atlas_households_csv": tmp_path / "hh_2019.csv",
        "atlas_blocks_csv": tmp_path / "blocks_2019.csv",
        "atlas_persons_csv": tmp_path / "persons_2019.csv",
        "atlas_residential_csv": tmp_path / "res_2019.csv",
        "atlas_jobs_csv": tmp_path / "jobs_2019.csv",
        "atlas_grave_csv": tmp_path / "grave_2019.csv",
    }

    with pytest.raises(RuntimeError, match="SimState.atlas.continuation"):
        _resolve_atlas_run_inputs(
            settings=settings,
            state=scope,
            workspace=workspace,
            sim_state=SimState(),
            prior_outputs=prepared,
        )

    wrong_year_state = SimState(
        atlas=AtlasState(
            continuation=AtlasContinuation(
                year=2015,
                households_csv=tmp_path / "hh_2015.csv",
                rdata_bundle=tmp_path / "rdata_2015",
            )
        )
    )
    with pytest.raises(RuntimeError, match="continuation year mismatch"):
        _resolve_atlas_run_inputs(
            settings=settings,
            state=scope,
            workspace=workspace,
            sim_state=wrong_year_state,
            prior_outputs=prepared,
        )

    valid_hh = tmp_path / "hh_2017.csv"
    valid_rdata = tmp_path / "rdata_2017"
    valid_state = SimState(
        atlas=AtlasState(
            continuation=AtlasContinuation(
                year=2017,
                households_csv=valid_hh,
                rdata_bundle=valid_rdata,
            )
        )
    )
    call_inputs = _resolve_atlas_run_inputs(
        settings=settings,
        state=scope,
        workspace=workspace,
        sim_state=valid_state,
        prior_outputs=prepared,
    )
    assert "prior_atlas_households_csv" in call_inputs.required_keys
    assert "prior_atlas_rdata_bundle" in call_inputs.required_keys
    assert call_inputs.inputs["prior_atlas_households_csv"] == valid_hh
    assert call_inputs.inputs["prior_atlas_rdata_bundle"] == valid_rdata

    valid_blocks = tmp_path / "blocks_2017.csv"
    valid_persons = tmp_path / "persons_2017.csv"
    valid_res = tmp_path / "residential_2017.csv"
    valid_jobs = tmp_path / "jobs_2017.csv"
    full_state = SimState(
        atlas=AtlasState(
            continuation=AtlasContinuation(
                year=2017,
                households_csv=valid_hh,
                rdata_bundle=valid_rdata,
                prepared_inputs={
                    "atlas_households_csv": valid_hh,
                    "atlas_blocks_csv": valid_blocks,
                    "atlas_persons_csv": valid_persons,
                    "atlas_residential_csv": valid_res,
                    "atlas_jobs_csv": valid_jobs,
                },
            )
        )
    )
    full_inputs = _resolve_atlas_run_inputs(
        settings=settings,
        state=scope,
        workspace=workspace,
        sim_state=full_state,
        prior_outputs=prepared,
    )
    prev_dir = Path(workspace.get_atlas_mutable_input_dir()) / "year2017"
    assert full_inputs.inputs["prior_atlas_blocks_csv"] == valid_blocks
    assert full_inputs.logical_destinations["prior_atlas_blocks_csv"] == (
        prev_dir / "blocks.csv"
    )
    assert full_inputs.inputs["prior_atlas_persons_csv"] == valid_persons
    assert full_inputs.logical_destinations["prior_atlas_persons_csv"] == (
        prev_dir / "persons.csv"
    )
    assert full_inputs.inputs["prior_atlas_residential_csv"] == valid_res
    assert full_inputs.inputs["prior_atlas_jobs_csv"] == valid_jobs


def test_stage_and_verify_prior_atlas_continuation_copies_rdata_when_dir_exists(
    tmp_path: Path,
) -> None:
    settings = _atlas_settings(tmp_path)
    scope = StepScope(
        start_year=2017,
        year=2019,
        forecast_year=2019,
        main_forecast_year=2021,
        interval_start_year=2017,
        iteration=0,
        full_settings=settings,
    )
    input_root = tmp_path / "atlas_input"
    prev_dir = input_root / "year2017"
    prev_dir.mkdir(parents=True)
    # Simulate households.csv already staged in year2017/
    hh_csv = prev_dir / "households.csv"
    hh_csv.write_text("household_id\n1\n", encoding="utf-8")

    rdata_src = tmp_path / "archive" / "atlas_continuation_2017"
    rdata_src.mkdir(parents=True)
    (rdata_src / "vehicles_output.RData").write_bytes(b"veh")
    (rdata_src / "households_output.RData").write_bytes(b"hh")

    _stage_and_verify_prior_atlas_continuation(
        settings=settings,
        state=scope,
        input_root=input_root,
        prior_atlas_households_csv=hh_csv,
        prior_atlas_rdata_bundle=rdata_src,
    )
    assert (prev_dir / "vehicles_output.RData").read_bytes() == b"veh"
    assert (prev_dir / "households_output.RData").read_bytes() == b"hh"

    # Missing file raises RuntimeError
    (prev_dir / "vehicles_output.RData").unlink()
    with pytest.raises(RuntimeError, match="vehicles_output.RData"):
        _stage_and_verify_prior_atlas_continuation(
            settings=settings,
            state=scope,
            input_root=input_root,
            prior_atlas_households_csv=hh_csv,
            prior_atlas_rdata_bundle=None,
        )


def test_pre_population_state_hdf5_selection_rule(tmp_path: Path) -> None:
    settings = _atlas_settings(tmp_path)
    workspace = Workspace(settings, output_path=str(tmp_path), folder_name="ws")
    forecast_h5 = tmp_path / "model_data_2023.h5"
    merged_h5 = tmp_path / "custom_mpo_06197001_model_data.h5"
    sim_state = SimState(
        land_use=LandUseState(
            current_h5=merged_h5,
            merged_h5=merged_h5,
            forecast_output=forecast_h5,
        )
    )

    mid_scope = StepScope(
        start_year=2017,
        year=2019,
        forecast_year=2019,
        main_forecast_year=2023,
        interval_start_year=2017,
        iteration=0,
        full_settings=settings,
    )
    end_scope = StepScope(
        start_year=2017,
        year=2023,
        forecast_year=2023,
        main_forecast_year=2023,
        interval_start_year=2017,
        iteration=0,
        full_settings=settings,
    )

    _, _, mid_prep_h5 = _resolve_atlas_datastore_target(
        settings=settings,
        state=mid_scope,
        workspace=workspace,
        sim_state=sim_state,
        for_postprocess=False,
    )
    _, _, end_prep_h5 = _resolve_atlas_datastore_target(
        settings=settings,
        state=end_scope,
        workspace=workspace,
        sim_state=sim_state,
        for_postprocess=False,
    )
    _, _, mid_post_h5 = _resolve_atlas_datastore_target(
        settings=settings,
        state=mid_scope,
        workspace=workspace,
        sim_state=sim_state,
        for_postprocess=True,
    )
    _, _, end_post_h5 = _resolve_atlas_datastore_target(
        settings=settings,
        state=end_scope,
        workspace=workspace,
        sim_state=sim_state,
        for_postprocess=True,
    )

    assert mid_prep_h5 == forecast_h5
    assert end_prep_h5 == forecast_h5
    assert mid_post_h5 == forecast_h5
    assert end_post_h5 == merged_h5
