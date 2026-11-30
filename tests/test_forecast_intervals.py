"""Tests for PilatesConfig.forecast_intervals(), ATLAS step alignment, and StepScope."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from pilates.config.models import PilatesConfig, load_config
from pilates.workflows.scope import (
    ForecastInterval,
    StepScope,
    requires_prior_beam_linkstats_handoff,
    requires_prior_beam_skim_handoff,
)


from tests.conftest import make_conforming_settings


def _make_cfg(tmp_path: Path, **overrides: Any) -> PilatesConfig:
    return make_conforming_settings(
        tmp_path,
        **{
            "run": {
                "start_year": 2017,
                "end_year": 2023,
                "travel_model_freq": 6,
                "vehicle_ownership_freq": 6,
                "models": {
                    "land_use": "urbansim",
                    "vehicle_ownership": "atlas",
                    "activity_demand": "activitysim",
                    "travel": "beam",
                },
                **overrides.pop("run", {}),
            },
            "atlas": {
                "enforce_step_alignment": True,
                **overrides.pop("atlas", {}),
            },
            **overrides,
        },
    )


def test_forecast_intervals_urbansim_2017_to_2051_has_no_trailing_degenerate(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, run={"end_year": 2051})
    assert cfg.forecast_intervals() == (
        ForecastInterval(2017, 2023),
        ForecastInterval(2023, 2029),
        ForecastInterval(2029, 2035),
        ForecastInterval(2035, 2041),
        ForecastInterval(2041, 2047),
        ForecastInterval(2047, 2051),
    )


def test_forecast_intervals_single_year_when_land_use_disabled(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        run={
            "end_year": 2023,
            "models": {
                "land_use": None,
                "vehicle_ownership": "atlas",
                "activity_demand": "activitysim",
                "travel": "beam",
            },
        },
    )
    assert cfg.forecast_intervals() == (ForecastInterval(2017, 2017),)


def test_forecast_intervals_2010_bridge_and_max_year_intervals(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        run={
            "start_year": 2010,
            "end_year": 2029,
            "max_year_intervals": 2,
        },
        atlas={"enforce_step_alignment": False},
    )
    assert cfg.forecast_intervals() == (
        ForecastInterval(2010, 2017),
        ForecastInterval(2017, 2023),
    )


def test_atlas_step_alignment_validator_rejects_2050_and_suggests_2051(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="2047 -> 2050") as exc_info:
        _make_cfg(tmp_path, run={"end_year": 2050})
    assert "2051" in str(exc_info.value)


def test_atlas_step_alignment_2010_bridge_suggests_base_bridge_end_year(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="base_bridge_end_year"):
        _make_cfg(tmp_path, run={"start_year": 2010, "end_year": 2023})


def test_atlas_rejects_unimplemented_exogenous_fleet_init_mode(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError, match="fleet_init_mode='exogenous' is not yet implemented"
    ):
        _make_cfg(tmp_path, atlas={"fleet_init_mode": "exogenous"})


def test_atlas_step_alignment_can_be_disabled(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        run={"end_year": 2050},
        atlas={"enforce_step_alignment": False},
    )
    assert cfg.forecast_intervals()[-1] == ForecastInterval(2047, 2050)


def test_fc07_scenario_yaml_loads_with_2051_and_six_intervals() -> None:
    cfg = load_config(
        "scenarios/sfbay/settings-sfbay-consist-usim-atlas-2050-fc07.yaml"
    )
    assert cfg.run.end_year == 2051
    assert len(cfg.forecast_intervals()) == 6
    assert cfg.forecast_intervals()[-1] == ForecastInterval(2047, 2051)


def test_step_scope_immutability_and_beam_handoff_predicates(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, run={"end_year": 2029})
    scope = StepScope(
        start_year=2017,
        year=2019,
        forecast_year=2019,
        main_forecast_year=2023,
        interval_start_year=2017,
        iteration=0,
    )
    assert scope.current_year == 2019
    assert scope.current_inner_iter == 0
    assert not scope.is_start_year()

    with pytest.raises(FrozenInstanceError):
        scope.year = 2021  # type: ignore[misc]

    # First interval ATLAS subyear (2019 in 2017->2023): BEAM has not run yet.
    assert not requires_prior_beam_skim_handoff(settings=cfg, state=scope)
    assert not requires_prior_beam_linkstats_handoff(settings=cfg, state=scope)

    # Second interval ATLAS subyear (2025 in 2023->2029): BEAM ran in 2017->2023.
    later_atlas_scope = StepScope(
        start_year=2017,
        year=2025,
        forecast_year=2025,
        main_forecast_year=2029,
        interval_start_year=2023,
        iteration=0,
    )
    assert requires_prior_beam_skim_handoff(settings=cfg, state=later_atlas_scope)
    assert requires_prior_beam_linkstats_handoff(settings=cfg, state=later_atlas_scope)
