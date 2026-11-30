"""Immutable step execution scope, forecast intervals, and handoff predicates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from pilates.config.models import SettingsLike


@dataclass(frozen=True, slots=True)
class ForecastInterval:
    """Half-open ``(start_year, forecast_year]`` simulation interval."""

    start_year: int
    forecast_year: int


@dataclass(frozen=True, slots=True)
class StepScope:
    """Immutable execution scope passed to Consist step resolvers and domain runners."""

    start_year: int
    year: int
    forecast_year: int
    main_forecast_year: int | None = None
    interval_start_year: int | None = None
    iteration: int | None = None
    archive_run_dir: str | Path | None = None
    full_settings: Any = None

    @property
    def current_year(self) -> int:
        return self.year

    @property
    def current_inner_iter(self) -> int | None:
        return self.iteration

    def is_start_year(self) -> bool:
        return self.year == self.start_year

    def set_sub_stage_progress(self, sub_stage_progress: str | None) -> None:
        """No-op compatibility hook for domain runner/pre/postprocessor progress."""
        del sub_stage_progress

    @classmethod
    def from_settings(cls, settings: Any) -> "StepScope":
        intervals = settings.forecast_intervals()
        first_fy = intervals[0].forecast_year if intervals else settings.run.start_year
        return cls(
            start_year=settings.run.start_year,
            year=settings.run.start_year,
            forecast_year=first_fy,
            iteration=0,
            full_settings=settings,
        )


def resolve_forecast_year(state: object) -> Optional[int]:
    """Return ``state.forecast_year``, falling back to ``state.year``."""
    if isinstance(state, StepScope):
        return state.forecast_year
    try:
        forecast_year = state.forecast_year  # type: ignore[attr-defined]
        if forecast_year is not None:
            return forecast_year
    except AttributeError:
        pass
    try:
        return state.year  # type: ignore[attr-defined]
    except AttributeError:
        return None


def _frontier_year(state: object) -> int | None:
    if isinstance(state, StepScope):
        return (
            state.interval_start_year
            if state.interval_start_year is not None
            else state.year
        )
    for attr in (
        "interval_start_year",
        "atlas_interval_start_year",
        "current_year",
        "year",
    ):
        try:
            value = state.__getattribute__(attr)
        except AttributeError:
            continue
        if value is not None:
            return value
    return None


def _iteration_value(state: object) -> int:
    if isinstance(state, StepScope):
        return int(state.iteration) if state.iteration is not None else 0
    for attr in ("iteration", "current_inner_iter"):
        try:
            value = state.__getattribute__(attr)
        except AttributeError:
            continue
        if value is not None:
            return int(value)
    return 0


def effective_supply_demand_iterations(
    settings: SettingsLike, iteration: int = 0
) -> int:
    """Return supply-demand iteration count after applying BEAM-only clamping."""
    from pilates.utils.settings_helper import get as get_setting

    raw_iters = get_setting(settings, "run.supply_demand_iters", 1)
    configured_iters = int(raw_iters) if raw_iters is not None else 1
    run_models = get_setting(settings, "run.models", None)
    if (
        run_models is not None
        and run_models.activity_demand is None
        and configured_iters > 1
    ):
        return max(1, int(iteration) + 1)
    return configured_iters


def _is_past_bootstrap_frontier(settings: SettingsLike, state: object) -> bool:
    from pilates.utils.settings_helper import get as get_setting

    frontier_year = _frontier_year(state)
    start_year = get_setting(settings, "run.start_year")
    iteration = _iteration_value(state)
    if (
        start_year is not None
        and frontier_year is not None
        and frontier_year > start_year
    ):
        return True
    return iteration > 0


def requires_prior_beam_skim_handoff(*, settings: SettingsLike, state: object) -> bool:
    """Whether this invocation must consume a prior BEAM-produced OMX skim.

    The start-year, first-iteration invocation is bootstrap: it may use the
    configured initial skim. Every later BEAM frontier instead requires the
    explicit producer handoff, including restart hydration.
    """
    from pilates.utils.io import get_traffic_assignment_model

    if get_traffic_assignment_model(settings) != "beam":
        return False
    return _is_past_bootstrap_frontier(settings, state)


def requires_prior_beam_linkstats_handoff(
    *, settings: SettingsLike, state: object
) -> bool:
    """Whether this invocation must consume a prior BEAM-produced linkstats handoff.

    The start-year, first-iteration invocation is bootstrap: it may use the
    configured initial linkstats file. Every later BEAM iteration or year
    instead requires the explicit producer handoff from a previous BEAM run.
    """
    from pilates.utils.io import get_traffic_assignment_model
    from pilates.utils.settings_helper import get as get_setting

    model = get_traffic_assignment_model(settings)
    if model is not None and model != "beam":
        return False
    if model is None and get_setting(settings, "beam") is None:
        return False
    return _is_past_bootstrap_frontier(settings, state)
