"""Imperative PILATES workflow orchestrator over typed ``SimState``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from consist import Artifact

from pilates.beam import beam_exchange
from pilates.config.models import PilatesConfig
from pilates.urbansim.preprocessor import resolve_urbansim_initial_datastore_source_path
from pilates.utils import consist_runtime as cr
from pilates.utils.beam_warmstart import resolve_initial_linkstats_path
from pilates.utils.consist_types import ScenarioWithCoupler
from pilates.utils.formatting import formatted_print
from pilates.utils.io import (
    get_activity_demand_model,
    get_land_use_model,
    get_traffic_assignment_model,
    get_vehicle_ownership_model,
)
from pilates.utils.settings_helper import get as get_setting
from pilates.utils.state_access import (
    current_year,
    uses_input_datastore,
)
from pilates.utils.usim_h5 import resolve_usim_population_table_paths
from pilates.workflows.artifact_keys import (
    ASIM_HOUSEHOLDS_IN,
    ASIM_LAND_USE_IN,
    ASIM_MAPPED_BLOCKS,
    ASIM_MAPPED_JOBS,
    ASIM_OMX_SKIMS,
    ASIM_PERSONS_IN,
    ATLAS_VEHICLES2_OUTPUT,
    BEAM_EXPERIENCED_PLANS_XML,
    BEAM_FULL_SKIMS,
    BEAM_HOUSEHOLDS_IN,
    BEAM_NETWORK_FINAL,
    BEAM_PERSONS_IN,
    BEAM_PLANS_IN,
    BEAM_PLANS_OUT,
    BEAM_VEHICLES_IN,
    FINAL_SKIMS_OMX,
    LINKSTATS,
    LINKSTATS_WARMSTART,
    USIM_DATASTORE_BASE_H5,
    USIM_DATASTORE_CURRENT_H5,
    USIM_DATASTORE_H5,
    USIM_INPUT_ARCHIVE_PREFIX,
    USIM_POPULATION_SOURCE_H5,
    ZARR_SKIMS,
)
from pilates.workflows.scope import (
    StepScope,
    effective_supply_demand_iterations,
    requires_prior_beam_linkstats_handoff,
    requires_prior_beam_skim_handoff,
    resolve_forecast_year,
)
from pilates.workflows.sim_state import (
    ArtifactRef,
    AsimZoneState,
    AtlasContinuation,
    DemandState,
    LandUseState,
    NetworkState,
    SimState,
)
from pilates.workflows.step_execution import execute_step
from pilates.workflows.steps import (
    activitysim_postprocess,
    activitysim_run,
    asim_align_zones,
    asim_stage_pop,
    atlas_postprocess,
    atlas_preprocess,
    atlas_run,
    beam_full_skim,
    beam_postprocess,
    beam_preprocess,
    beam_run,
    urbansim_postprocess,
    urbansim_run,
)
from pilates.workflows.steps.postprocessing import (
    postprocessing as postprocessing_step,
)
from pilates.workspace import Workspace

if TYPE_CHECKING:
    from pilates.utils.consist_db_snapshot import ConsistDbSnapshotManager
    from pilates.workflows.dry_run import DryRunRecorder

logger = logging.getLogger(__name__)

_FAIL_AFTER_BEAM_RUN_ENV = "PILATES_FAIL_AFTER_BEAM_RUN"


@dataclass(slots=True)
class _OrchestratorEnv:
    """Shared execution environment threaded through ``run_pilates()``."""

    scenario: ScenarioWithCoupler
    settings: PilatesConfig
    state: StepScope
    workspace: Workspace
    snapshot_manager: ConsistDbSnapshotManager | None = None
    on_activity_demand_boundary: Optional[Callable[[int, int], None]] = None
    plan_recorder: DryRunRecorder | None = None
    last_synced: dict[str, ArtifactRef] = field(default_factory=dict)
    last_snapshotted_seq: int = 0

    def maybe_on_activity_demand_boundary(self, *, year: int, iteration: int) -> None:
        if self.on_activity_demand_boundary is None:
            return
        seq = getattr(self.workspace, "db_mutation_seq", None)
        if isinstance(seq, int):
            if seq == self.last_snapshotted_seq:
                return
            self.on_activity_demand_boundary(year, iteration)
            self.last_snapshotted_seq = seq
            return
        self.on_activity_demand_boundary(year, iteration)

    def maybe_on_outer_iteration_boundary(self, *, year: int, iteration: int) -> None:
        if self.snapshot_manager is None:
            return
        seq = getattr(self.workspace, "db_mutation_seq", None)
        if isinstance(seq, int):
            if seq == self.last_snapshotted_seq:
                return
            self.snapshot_manager.on_outer_iteration_boundary(
                year=year,
                iteration=iteration,
            )
            self.last_snapshotted_seq = seq
            return
        self.snapshot_manager.on_outer_iteration_boundary(
            year=year,
            iteration=iteration,
        )


def _sync_coupler(
    scenario: Any,
    sim_state: SimState,
    last_synced: dict[str, ArtifactRef] | None = None,
) -> None:
    coupler = getattr(scenario, "coupler", None)
    if coupler is not None:
        role_map = sim_state.to_role_map()
        if last_synced is not None:
            changed = {
                key: value
                for key, value in role_map.items()
                if last_synced.get(key) is not value
            }
            if changed:
                coupler.update(changed)
                last_synced.update(changed)
        elif role_map:
            coupler.update(role_map)


def _admit_bootstrap_input(
    scenario: Any,
    *,
    key: str,
    path: str,
    admitted_cache: dict[str, ArtifactRef] | None = None,
) -> ArtifactRef:
    if admitted_cache is not None and path in admitted_cache:
        return admitted_cache[path]
    try:
        first_step_started = bool(scenario._first_step_started)
    except AttributeError:
        first_step_started = False
    if not first_step_started:
        try:
            try:
                artifact = scenario.add_input(path, key=key, reuse_if_unchanged=True)
            except TypeError:
                artifact = scenario.add_input(path, key=key)
            if isinstance(artifact, Artifact):
                if admitted_cache is not None:
                    admitted_cache[path] = artifact
                return artifact
        except AttributeError:
            pass
    ref = Path(path)
    if admitted_cache is not None:
        admitted_cache[path] = ref
    return ref


def _stage_banner(message: str, plan_recorder: DryRunRecorder | None) -> None:
    if plan_recorder is None:
        formatted_print(message)


def bootstrap_initial_state(
    *,
    scenario: Any,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Resolve initial exogenous artifacts into a typed ``SimState`` and sync coupler."""
    land_use = LandUseState()
    demand = DemandState()
    network = NetworkState()
    extras: dict[str, ArtifactRef] = {}
    admitted_cache: dict[str, ArtifactRef] = {}
    raw_full_path = getattr(workspace, "full_path", None)
    workspace_root = Path(str(raw_full_path)) if raw_full_path is not None else None

    if plan_recorder is not None:
        from pilates.workflows.dry_run import SymbolicArtifact

    # 1. UrbanSim initial datastore
    requires_usim = (
        get_land_use_model(settings) == "urbansim"
        or get_activity_demand_model(settings) == "activitysim"
        or get_vehicle_ownership_model(settings) == "atlas"
    )
    if (
        uses_input_datastore(state)
        and requires_usim
        and get_setting(settings, "urbansim") is not None
    ):
        if plan_recorder is not None:
            land_use = replace(
                land_use,
                prior_h5=SymbolicArtifact(
                    key=USIM_DATASTORE_BASE_H5, producer_step="bootstrap"
                ),
                current_h5=SymbolicArtifact(
                    key=USIM_DATASTORE_CURRENT_H5, producer_step="bootstrap"
                ),
                population_source=(
                    SymbolicArtifact(
                        key=USIM_POPULATION_SOURCE_H5, producer_step="bootstrap"
                    )
                    if get_land_use_model(settings) != "urbansim"
                    else None
                ),
            )
        else:
            static_source = resolve_urbansim_initial_datastore_source_path(settings)
            if static_source is not None and static_source.exists():
                h5_path = str(static_source)
                base_ref = _admit_bootstrap_input(
                    scenario,
                    key=USIM_DATASTORE_BASE_H5,
                    path=h5_path,
                    admitted_cache=admitted_cache,
                )
                curr_ref = _admit_bootstrap_input(
                    scenario,
                    key=USIM_DATASTORE_CURRENT_H5,
                    path=h5_path,
                    admitted_cache=admitted_cache,
                )
                pop_ref = (
                    _admit_bootstrap_input(
                        scenario,
                        key=USIM_POPULATION_SOURCE_H5,
                        path=h5_path,
                        admitted_cache=admitted_cache,
                    )
                    if get_land_use_model(settings) != "urbansim"
                    else None
                )
                land_use = replace(
                    land_use,
                    prior_h5=base_ref,
                    current_h5=curr_ref,
                    population_source=pop_ref,
                )

    # 2. Initial skims
    has_skim_consumer = (
        get_activity_demand_model(settings) == "activitysim"
        or get_land_use_model(settings) == "urbansim"
        or get_vehicle_ownership_model(settings) == "atlas"
        or get_traffic_assignment_model(settings) == "beam"
    )
    if has_skim_consumer and not requires_prior_beam_skim_handoff(
        settings=settings, state=state
    ):
        if plan_recorder is not None:
            demand = replace(
                demand,
                skims_omx_in=SymbolicArtifact(
                    key=ASIM_OMX_SKIMS, producer_step="bootstrap"
                ),
            )
            if get_traffic_assignment_model(settings) is None:
                network = replace(
                    network,
                    skims_omx=SymbolicArtifact(
                        key=FINAL_SKIMS_OMX, producer_step="bootstrap"
                    ),
                )
        else:
            from pilates.activitysim.admission import (
                resolve_bootstrap_activitysim_skims_path,
            )

            if workspace_root is not None:
                try:
                    candidate = resolve_bootstrap_activitysim_skims_path(
                        settings=settings,
                        workspace_path=workspace_root,
                    )
                except Exception:
                    candidate = None
                if candidate is not None and candidate.is_file():
                    omx_ref = _admit_bootstrap_input(
                        scenario,
                        key=ASIM_OMX_SKIMS,
                        path=str(candidate),
                        admitted_cache=admitted_cache,
                    )
                    demand = replace(demand, skims_omx_in=omx_ref)
                    if get_traffic_assignment_model(settings) is None:
                        final_ref = _admit_bootstrap_input(
                            scenario,
                            key=FINAL_SKIMS_OMX,
                            path=str(candidate),
                            admitted_cache=admitted_cache,
                        )
                        network = replace(network, skims_omx=final_ref)

    # 3. BEAM exchange inputs (when ActivitySim is disabled)
    if (
        get_traffic_assignment_model(settings) == "beam"
        and get_activity_demand_model(settings) is None
    ):
        if plan_recorder is not None:
            for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
                extras[key] = SymbolicArtifact(key=key, producer_step="bootstrap")
        else:
            try:
                record_store = beam_exchange.register_existing_beam_exchange_inputs(
                    settings=settings,
                    state=state,
                    workspace=workspace,
                )
            except FileNotFoundError as exc:
                logger.warning(
                    "Bootstrap could not seed default BEAM inputs: %s",
                    exc,
                )
                record_store = None
            allowed_keys = {BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN}
            base_path = str(workspace_root) if workspace_root is not None else None
            if record_store is not None:
                for record in record_store.all_records():
                    key = record.short_name
                    if key not in allowed_keys:
                        continue
                    path = record.get_absolute_path(base_path=base_path)
                    if not path or not os.path.exists(path):
                        continue
                    ref = _admit_bootstrap_input(
                        scenario,
                        key=key,
                        path=path,
                        admitted_cache=admitted_cache,
                    )
                    extras[key] = ref

    # 4. BEAM warmstart linkstats
    if get_traffic_assignment_model(
        settings
    ) == "beam" and not requires_prior_beam_linkstats_handoff(
        settings=settings, state=state
    ):
        if plan_recorder is not None:
            network = replace(
                network,
                linkstats_warmstart=SymbolicArtifact(
                    key=LINKSTATS_WARMSTART, producer_step="bootstrap"
                ),
            )
        else:
            warmstart_path = resolve_initial_linkstats_path(settings, workspace)
            if warmstart_path and os.path.exists(warmstart_path):
                ws_ref = _admit_bootstrap_input(
                    scenario,
                    key=LINKSTATS_WARMSTART,
                    path=warmstart_path,
                    admitted_cache=admitted_cache,
                )
                network = replace(network, linkstats_warmstart=ws_ref)

    sim_state = SimState(
        land_use=land_use,
        demand=demand,
        network=network,
        extras=extras,
    )
    if plan_recorder is None:
        _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def run_land_use_stage(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute UrbanSim run + postprocess and return updated ``SimState``."""
    _stage_banner(f"LAND USE MODEL FOR YEAR {year}", plan_recorder)
    logger.info("[land_use] year=%s run_id=%s", year, cr.current_run_id())

    prior_h5 = sim_state.land_use.current_h5
    run_result, run_outputs = execute_step(
        scenario=scenario,
        definition=urbansim_run,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="land_use",
        year=year,
        phase="run",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    forecast_h5: ArtifactRef = run_result.outputs.get(
        USIM_DATASTORE_H5, run_outputs.usim_datastore_h5
    )
    sim_state = replace(
        sim_state,
        land_use=replace(
            sim_state.land_use,
            current_h5=forecast_h5,
            forecast_output=forecast_h5,
            prior_h5=prior_h5,
        ),
    )

    post_result, post_outputs = execute_step(
        scenario=scenario,
        definition=urbansim_postprocess,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="land_use",
        year=year,
        phase="postprocess",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    archive_key = f"{USIM_INPUT_ARCHIVE_PREFIX}{resolve_forecast_year(state) or year}"
    archived_base = post_result.outputs.get(archive_key, sim_state.land_use.prior_h5)
    population_source = post_result.outputs.get(
        USIM_POPULATION_SOURCE_H5,
        post_outputs.processed_outputs.get(USIM_POPULATION_SOURCE_H5),
    )
    if population_source is None:
        raise RuntimeError(
            "UrbanSim postprocess did not produce the population-source snapshot"
        )
    curr_ref: ArtifactRef = post_result.outputs.get(
        USIM_DATASTORE_H5, post_outputs.usim_datastore_h5
    )
    sim_state = replace(
        sim_state,
        land_use=replace(
            sim_state.land_use,
            current_h5=curr_ref,
            merged_h5=curr_ref,
            prior_h5=archived_base,
            population_source=population_source,
        ),
    )
    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def _execute_atlas_subyear(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    scope: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    atlas_year: int,
    forecast_year: int,
    is_init: bool = False,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute one ATLAS ``(preprocess -> run -> postprocess)`` sub-year."""
    prep_result, _ = execute_step(
        scenario=scenario,
        definition=atlas_preprocess,
        settings=settings,
        state=scope,
        workspace=workspace,
        stage="vehicle_ownership",
        year=atlas_year,
        iteration=scope.iteration,
        phase="preprocess",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    run_result, _ = execute_step(
        scenario=scenario,
        definition=atlas_run,
        settings=settings,
        state=scope,
        workspace=workspace,
        stage="vehicle_ownership",
        year=atlas_year,
        iteration=scope.iteration,
        phase="run",
        sim_state=sim_state,
        prior_outputs=prep_result.outputs,
        plan_recorder=plan_recorder,
    )
    continuation = AtlasContinuation(
        year=atlas_year,
        households_csv=prep_result.outputs["atlas_households_csv"],
        rdata_bundle=run_result.outputs[f"atlas_continuation_{atlas_year}"],
        prepared_inputs=dict(prep_result.outputs),
    )
    sim_state = replace(
        sim_state,
        atlas=replace(
            sim_state.atlas,
            vehicles=run_result.outputs.get(f"vehicles_{atlas_year}"),
            households_with_cars=run_result.outputs.get(f"householdv_{atlas_year}"),
            continuation=continuation,
            last_simulated_year=atlas_year,
        ),
    )
    post_result, post_outputs = execute_step(
        scenario=scenario,
        definition=atlas_postprocess,
        settings=settings,
        state=scope,
        workspace=workspace,
        stage="vehicle_ownership",
        year=atlas_year,
        iteration=scope.iteration,
        phase="postprocess",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    hh_cars_ref = post_result.outputs.get(ATLAS_VEHICLES2_OUTPUT)
    pop_ref: ArtifactRef | None = post_result.outputs.get(
        USIM_POPULATION_SOURCE_H5,
        post_outputs.usim_datastore_h5,
    )
    updated_land_use = sim_state.land_use
    if pop_ref is not None:
        if is_init:
            updated_land_use = replace(
                updated_land_use,
                current_h5=pop_ref,
                population_source=pop_ref,
            )
        elif atlas_year < forecast_year:
            updated_land_use = replace(
                updated_land_use,
                population_source=pop_ref,
            )
        else:
            updated_land_use = replace(
                updated_land_use,
                population_source=pop_ref,
                current_h5=pop_ref,
                merged_h5=pop_ref,
            )
    return replace(
        sim_state,
        land_use=updated_land_use,
        atlas=replace(sim_state.atlas, hh_cars=hh_cars_ref),
    )


def init_vehicle_fleet(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Run one-time ``start_year`` ATLAS fleet synthesis before the interval loop."""
    start_year = settings.run.start_year
    fleet_mode = (
        settings.atlas.fleet_init_mode
        if settings.atlas is not None
        else "atlas_synthesize"
    )
    if fleet_mode != "atlas_synthesize":
        return sim_state

    _stage_banner(
        f"VEHICLE FLEET INITIALIZATION (ATLAS) FOR YEAR {start_year}",
        plan_recorder,
    )
    logger.info(
        "[vehicle_ownership] init_vehicle_fleet year=%s run_id=%s",
        start_year,
        cr.current_run_id(),
    )
    init_scope = StepScope(
        start_year=start_year,
        year=start_year,
        forecast_year=start_year,
        iteration=0,
        archive_run_dir=state.archive_run_dir,
        full_settings=settings,
    )
    sim_state = _execute_atlas_subyear(
        scenario=scenario,
        settings=settings,
        scope=init_scope,
        workspace=workspace,
        sim_state=sim_state,
        atlas_year=start_year,
        forecast_year=start_year,
        is_init=True,
        plan_recorder=plan_recorder,
    )
    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def _validate_population_h5_for_activitysim_year(
    *,
    path: str | os.PathLike[str],
    year: int,
    context: str,
) -> None:
    resolved = resolve_usim_population_table_paths(
        h5_path=os.fspath(path),
        year=year,
        require_exact_year=True,
    )
    logger.info(
        "Validated ActivitySim population H5 for %s: path=%s year=%s tables=%s",
        context,
        os.fspath(path),
        year,
        resolved,
    )


def run_vehicle_ownership_stage(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute half-open ``(year, forecast_year]`` ATLAS sub-years and return updated ``SimState``."""
    logger.info(
        "[vehicle_ownership] year=%s forecast_year=%s run_id=%s",
        year,
        state.forecast_year,
        cr.current_run_id(),
    )
    forecast_year = state.forecast_year
    if settings.urbansim is None:
        raise RuntimeError(
            "UrbanSim config is required for the vehicle ownership stage."
        )

    step_years = settings.atlas.step_years if settings.atlas is not None else 2
    sub_years = range(year + step_years, forecast_year + 1, step_years)

    for atlas_year in sub_years:
        if atlas_year <= settings.run.start_year:
            raise RuntimeError(
                f"Half-open ATLAS subyear {atlas_year} must be > start_year "
                f"{settings.run.start_year}."
            )
        continuation = sim_state.atlas.continuation
        expected_prev_year = atlas_year - step_years
        if continuation is None or continuation.year != expected_prev_year:
            raise RuntimeError(
                f"ATLAS subyear {atlas_year} requires continuation from "
                f"{expected_prev_year}, got {continuation}."
            )

        atlas_scope = StepScope(
            start_year=settings.run.start_year,
            year=atlas_year,
            forecast_year=atlas_year,
            main_forecast_year=forecast_year,
            interval_start_year=year,
            iteration=state.iteration or 0,
            archive_run_dir=state.archive_run_dir,
            full_settings=settings,
        )
        sim_state = _execute_atlas_subyear(
            scenario=scenario,
            settings=settings,
            scope=atlas_scope,
            workspace=workspace,
            sim_state=sim_state,
            atlas_year=atlas_year,
            forecast_year=forecast_year,
            is_init=False,
            plan_recorder=plan_recorder,
        )

    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def _activitysim_population_year(state: StepScope) -> int:
    forecast_year = resolve_forecast_year(state)
    if forecast_year is None:
        forecast_year = current_year(state)
    if forecast_year is None:
        raise RuntimeError(
            "StepScope.forecast_year or StepScope.year must be set before "
            "ActivitySim execution."
        )
    return int(forecast_year)


def run_asim_align_zones(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute once-per-forecast-year ActivitySim zone alignment and land-use prep."""
    population_year = _activitysim_population_year(state)
    _stage_banner("ACTIVITYSIM ZONE ALIGNMENT", plan_recorder)
    logger.info("[asim_align_zones] year=%s", year)

    align_result, _ = execute_step(
        scenario=scenario,
        definition=asim_align_zones,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=population_year,
        iteration=None,
        phase="align_zones",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    land_use_csv = align_result.outputs.get(ASIM_LAND_USE_IN)
    mapped_jobs = align_result.outputs.get(ASIM_MAPPED_JOBS)
    mapped_blocks = align_result.outputs.get(ASIM_MAPPED_BLOCKS)
    skims_omx_in = align_result.outputs.get(
        ASIM_OMX_SKIMS, sim_state.demand.skims_omx_in
    )
    if (
        land_use_csv is not None
        and mapped_jobs is not None
        and mapped_blocks is not None
    ):
        asim_zone: AsimZoneState | None = AsimZoneState(
            land_use_csv=land_use_csv,
            mapped_jobs=mapped_jobs,
            mapped_blocks=mapped_blocks,
            skims_omx_in=skims_omx_in,
        )
    else:
        asim_zone = sim_state.asim_zone
    sim_state = replace(
        sim_state,
        asim_zone=asim_zone,
        demand=replace(
            sim_state.demand,
            land_use_csv=land_use_csv
            if land_use_csv is not None
            else sim_state.demand.land_use_csv,
            skims_omx_in=skims_omx_in,
        ),
    )
    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def run_activity_demand_phase(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    iteration: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute ActivitySim population staging, run, and postprocess for one iteration."""
    population_year = _activitysim_population_year(state)
    _stage_banner("ACTIVITY DEMAND MODEL", plan_recorder)
    logger.info("[activity_demand] year=%s iteration=%s", year, iteration)

    stage_result, _ = execute_step(
        scenario=scenario,
        definition=asim_stage_pop,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=population_year,
        iteration=iteration,
        phase="stage_pop",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    sim_state = replace(
        sim_state,
        demand=replace(
            sim_state.demand,
            land_use_csv=(
                sim_state.asim_zone.land_use_csv
                if sim_state.asim_zone is not None
                else sim_state.demand.land_use_csv
            ),
            households_in=stage_result.outputs.get(ASIM_HOUSEHOLDS_IN),
            persons_in=stage_result.outputs.get(ASIM_PERSONS_IN),
            skims_omx_in=(
                sim_state.demand.skims_omx_in
                if sim_state.demand.skims_omx_in is not None
                else (
                    sim_state.asim_zone.skims_omx_in
                    if sim_state.asim_zone is not None
                    else None
                )
            ),
        ),
    )

    run_result, run_outputs = execute_step(
        scenario=scenario,
        definition=activitysim_run,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=population_year,
        iteration=iteration,
        phase="run",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    zarr_ref = run_result.outputs.get(ZARR_SKIMS, run_outputs.zarr_skims)
    sim_state = replace(
        sim_state,
        demand=replace(
            sim_state.demand,
            households=run_result.outputs.get("households_asim_out"),
            persons=run_result.outputs.get("persons_asim_out"),
            tours=run_result.outputs.get("tours_asim_out"),
            trips=run_result.outputs.get("trips_asim_out"),
            plans=run_result.outputs.get("beam_plans_asim_out"),
            skims_zarr=zarr_ref
            if zarr_ref is not None
            else sim_state.demand.skims_zarr,
        ),
    )

    post_result, _ = execute_step(
        scenario=scenario,
        definition=activitysim_postprocess,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=population_year,
        iteration=iteration,
        phase="postprocess",
        sim_state=sim_state,
        prior_outputs=run_result.outputs,
        plan_recorder=plan_recorder,
    )
    next_h5 = post_result.outputs.get(USIM_DATASTORE_H5)
    updated_land_use = (
        replace(sim_state.land_use, current_h5=next_h5)
        if next_h5 is not None
        else sim_state.land_use
    )
    sim_state = replace(
        sim_state,
        land_use=updated_land_use,
        demand=replace(
            sim_state.demand,
            households=post_result.outputs.get(
                "households_asim_out", sim_state.demand.households
            ),
            persons=post_result.outputs.get(
                "persons_asim_out", sim_state.demand.persons
            ),
            tours=post_result.outputs.get("tours_asim_out", sim_state.demand.tours),
            trips=post_result.outputs.get("trips_asim_out", sim_state.demand.trips),
            plans=post_result.outputs.get(
                "beam_plans_asim_out", sim_state.demand.plans
            ),
        ),
    )
    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def _full_skim_run_schedule(settings: PilatesConfig) -> str:
    beam_cfg = settings.beam
    skim_cfg = beam_cfg.full_skim if beam_cfg is not None else None
    if skim_cfg is None:
        return "disabled"
    return skim_cfg.run_schedule


def _effective_supply_demand_iterations(
    settings: PilatesConfig,
    state: Optional[StepScope],
    iteration: int,
) -> int:
    del state
    return effective_supply_demand_iterations(settings, iteration)


def _should_run_full_skim(
    settings: PilatesConfig,
    iteration: int,
    *,
    state: Optional[StepScope] = None,
) -> bool:
    schedule = _full_skim_run_schedule(settings)
    if schedule in ("standalone", "after_each_iteration"):
        return True
    if schedule == "after_final_iteration":
        total_iters = _effective_supply_demand_iterations(settings, state, iteration)
        return iteration == total_iters - 1
    return False


def _run_beam_full_skim(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    beam_year: int,
    iteration: int,
    prior_outputs: Mapping[str, ArtifactRef] | None = None,
    clear_zarr_on_omx: bool = False,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    skim_result, skim_outputs = execute_step(
        scenario=scenario,
        definition=beam_full_skim,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=beam_year,
        iteration=iteration,
        phase="full_skim",
        sim_state=sim_state,
        prior_outputs=prior_outputs,
        plan_recorder=plan_recorder,
    )
    new_skims_omx = skim_result.outputs.get(
        FINAL_SKIMS_OMX, skim_outputs.final_skims_omx
    )
    next_demand = (
        replace(sim_state.demand, skims_zarr=None)
        if clear_zarr_on_omx and new_skims_omx is not None
        else sim_state.demand
    )
    next_network = replace(
        sim_state.network,
        full_skims=skim_result.outputs.get(BEAM_FULL_SKIMS, skim_outputs.full_skims),
        skims_omx=(
            new_skims_omx if new_skims_omx is not None else sim_state.network.skims_omx
        ),
        skims_zarr=(
            None
            if clear_zarr_on_omx and new_skims_omx is not None
            else sim_state.network.skims_zarr
        ),
    )
    return replace(
        sim_state,
        demand=next_demand,
        network=next_network,
    )


def _maybe_fail_after_beam_run_for_canary(*, year: int, iteration: int) -> None:
    if os.environ.get(_FAIL_AFTER_BEAM_RUN_ENV) != "1":
        return
    message = (
        "Injected failure after completed beam_run for restart canary "
        f"({_FAIL_AFTER_BEAM_RUN_ENV}=1, year={year}, iteration={iteration}). "
        "Unset the environment variable before resuming."
    )
    logger.error(message)
    raise RuntimeError(message)


def run_traffic_assignment_phase(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    iteration: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute BEAM (or standalone full skim) for one iteration."""
    traffic_model = get_traffic_assignment_model(settings)
    if traffic_model is not None and traffic_model != "beam":
        raise NotImplementedError(
            f"Runtime traffic_assignment execution for model {traffic_model!r} "
            "is not yet wired in orchestrator."
        )

    _stage_banner("TRAFFIC ASSIGNMENT MODEL", plan_recorder)
    forecast_year = resolve_forecast_year(state)
    beam_year = int(forecast_year) if forecast_year is not None else year

    schedule = _full_skim_run_schedule(settings)
    if schedule == "standalone":
        if (
            plan_recorder is None
            and sim_state.network.linkstats_warmstart is None
            and sim_state.network.linkstats is None
        ):
            resolved_ws = resolve_initial_linkstats_path(settings, workspace)
            if resolved_ws is not None:
                sim_state = replace(
                    sim_state,
                    network=replace(
                        sim_state.network, linkstats_warmstart=Path(resolved_ws)
                    ),
                )
        sim_state = _run_beam_full_skim(
            scenario=scenario,
            settings=settings,
            state=state,
            workspace=workspace,
            sim_state=sim_state,
            beam_year=beam_year,
            iteration=iteration,
            clear_zarr_on_omx=True,
            plan_recorder=plan_recorder,
        )
        _sync_coupler(scenario, sim_state, last_synced=last_synced)
        return sim_state

    prep_result, _ = execute_step(
        scenario=scenario,
        definition=beam_preprocess,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=beam_year,
        iteration=iteration,
        phase="preprocess",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    sim_for_beam = replace(
        sim_state,
        network=replace(
            sim_state.network,
            linkstats_warmstart=prep_result.outputs.get(
                LINKSTATS_WARMSTART, sim_state.network.linkstats_warmstart
            ),
            vehicles_in=prep_result.outputs.get(
                BEAM_VEHICLES_IN, sim_state.network.vehicles_in
            ),
        ),
    )

    run_result, _ = execute_step(
        scenario=scenario,
        definition=beam_run,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=beam_year,
        iteration=iteration,
        phase="run",
        sim_state=sim_for_beam,
        prior_outputs=prep_result.outputs,
        plan_recorder=plan_recorder,
    )
    logger.info("[beam] completed native beam_run run_id=%s", run_result.run.id)
    if plan_recorder is None:
        _maybe_fail_after_beam_run_for_canary(year=beam_year, iteration=iteration)

    post_result, post_outputs = execute_step(
        scenario=scenario,
        definition=beam_postprocess,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=beam_year,
        iteration=iteration,
        phase="postprocess",
        sim_state=sim_for_beam,
        prior_outputs=run_result.outputs,
        plan_recorder=plan_recorder,
    )

    events_key = f"events_parquet_{beam_year}_{iteration}"
    events_pq = run_result.outputs.get(events_key)
    sim_state = replace(
        sim_state,
        network=replace(
            sim_state.network,
            plans=run_result.outputs.get(BEAM_PLANS_OUT),
            experienced_plans=run_result.outputs.get(BEAM_EXPERIENCED_PLANS_XML),
            network_csv=post_result.outputs.get(
                BEAM_NETWORK_FINAL,
                run_result.outputs.get(
                    BEAM_NETWORK_FINAL, sim_state.network.network_csv
                ),
            ),
            linkstats=post_result.outputs.get(
                LINKSTATS,
                run_result.outputs.get(LINKSTATS, sim_state.network.linkstats),
            ),
            vehicles_in=sim_for_beam.network.vehicles_in,
            skims_omx=post_result.outputs.get(
                FINAL_SKIMS_OMX,
                post_outputs.final_skims_omx or sim_state.network.skims_omx,
            ),
            skims_zarr=post_result.outputs.get(
                ZARR_SKIMS,
                post_outputs.zarr_skims or sim_state.network.skims_zarr,
            ),
            events_parquet=events_pq,
        ),
    )

    if _should_run_full_skim(settings, iteration, state=state):
        sim_state = _run_beam_full_skim(
            scenario=scenario,
            settings=settings,
            state=state,
            workspace=workspace,
            sim_state=sim_state,
            beam_year=beam_year,
            iteration=iteration,
            prior_outputs=prep_result.outputs,
            plan_recorder=plan_recorder,
        )

    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def _run_supply_demand_loop(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    on_activity_demand_boundary: Optional[Callable[[int], None]] = None,
    on_iteration_boundary: Optional[Callable[[int], None]] = None,
    env: _OrchestratorEnv | None = None,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Run the supply-demand loop (ActivitySim + optional pre/post-BEAM + BEAM)."""
    logger.info("[supply_demand] year=%s run_id=%s", year, cr.current_run_id())

    active_recorder = env.plan_recorder if env is not None else plan_recorder
    active_last_synced = env.last_synced if env is not None else last_synced
    configured_iters = settings.run.supply_demand_iters
    resumed_iteration = int(state.iteration or 0)
    total_iters = _effective_supply_demand_iterations(
        settings, state, resumed_iteration
    )

    if total_iters != configured_iters:
        logger.warning(
            "BEAM-only supply_demand_iters=%d. Clamping outer supply-demand "
            "iterations to %d because BEAM already manages its own internal "
            "iterations.",
            configured_iters,
            total_iters,
        )

    if get_activity_demand_model(settings) is not None:
        sim_state = run_asim_align_zones(
            scenario=scenario,
            settings=settings,
            state=state,
            workspace=workspace,
            sim_state=sim_state,
            year=year,
            last_synced=active_last_synced,
            plan_recorder=active_recorder,
        )

    start_it = int(state.iteration or 0)
    for it in range(start_it, total_iters):
        iter_scope = (
            replace(state, iteration=it) if isinstance(state, StepScope) else state
        )
        _stage_banner(
            f"SUPPLY/DEMAND ITERATION {it + 1}/{total_iters}", active_recorder
        )

        if get_activity_demand_model(settings) is not None:
            sim_state = run_activity_demand_phase(
                scenario=scenario,
                settings=settings,
                state=iter_scope,
                workspace=workspace,
                sim_state=sim_state,
                year=year,
                iteration=it,
                last_synced=active_last_synced,
                plan_recorder=active_recorder,
            )
            if env is not None:
                env.maybe_on_activity_demand_boundary(year=year, iteration=it)
            elif on_activity_demand_boundary is not None:
                on_activity_demand_boundary(it)

        # Optional pre-BEAM extension point:
        # if settings.my_model is not None and settings.my_model.enabled:
        #     sim_state = run_my_model_pre_beam(...)

        if get_traffic_assignment_model(settings) is not None:
            sim_state = run_traffic_assignment_phase(
                scenario=scenario,
                settings=settings,
                state=iter_scope,
                workspace=workspace,
                sim_state=sim_state,
                year=year,
                iteration=it,
                last_synced=active_last_synced,
                plan_recorder=active_recorder,
            )

        # Optional post-BEAM extension point:
        # if settings.my_model is not None and settings.my_model.enabled:
        #     sim_state = run_my_model_post_beam(...)

        if env is not None:
            env.maybe_on_outer_iteration_boundary(year=year, iteration=it)
        elif on_iteration_boundary is not None:
            on_iteration_boundary(it)

    return sim_state


def run_postprocessing_stage(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    year: int,
    last_synced: dict[str, ArtifactRef] | None = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Execute global postprocessing and return updated ``SimState``."""
    post_year = resolve_forecast_year(state) or year
    logger.info("[postprocessing] year=%s run_id=%s", post_year, cr.current_run_id())
    post_result, post_outputs = execute_step(
        scenario=scenario,
        definition=postprocessing_step,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="postprocessing",
        year=post_year,
        phase="postprocess",
        sim_state=sim_state,
        plan_recorder=plan_recorder,
    )
    inexus_ref = post_result.outputs.get(
        "inexus_output", post_outputs.get("inexus_output")
    )
    if inexus_ref is not None:
        sim_state = replace(sim_state, inexus_outputs=inexus_ref)
    _sync_coupler(scenario, sim_state, last_synced=last_synced)
    return sim_state


def run_pilates(
    *,
    scenario: ScenarioWithCoupler,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    snapshot_manager: ConsistDbSnapshotManager | None = None,
    on_activity_demand_boundary: Optional[Callable[[int, int], None]] = None,
    plan_recorder: DryRunRecorder | None = None,
) -> SimState:
    """Run the full PILATES forecast-year loop over typed ``SimState``."""
    env = _OrchestratorEnv(
        scenario=scenario,
        settings=settings,
        state=state,
        workspace=workspace,
        snapshot_manager=snapshot_manager,
        on_activity_demand_boundary=on_activity_demand_boundary,
        plan_recorder=plan_recorder,
    )
    sim_state = bootstrap_initial_state(
        scenario=env.scenario,
        settings=env.settings,
        state=env.state,
        workspace=env.workspace,
        last_synced=env.last_synced,
        plan_recorder=env.plan_recorder,
    )

    if get_vehicle_ownership_model(env.settings) == "atlas":
        sim_state = init_vehicle_fleet(
            scenario=env.scenario,
            settings=env.settings,
            state=env.state,
            workspace=env.workspace,
            sim_state=sim_state,
            last_synced=env.last_synced,
            plan_recorder=env.plan_recorder,
        )

    last_scope: StepScope | None = None
    for interval in env.settings.forecast_intervals():
        year = interval.start_year
        interval_scope = StepScope(
            start_year=env.settings.run.start_year,
            year=interval.start_year,
            forecast_year=interval.forecast_year,
            iteration=0,
            archive_run_dir=env.state.archive_run_dir,
            full_settings=env.settings,
        )
        last_scope = interval_scope
        _stage_banner(f"STARTING YEAR {year}", env.plan_recorder)
        logger.info(
            "[launcher] starting year=%s forecast_year=%s run_id=%s",
            year,
            interval.forecast_year,
            cr.current_run_id(),
        )
        if get_land_use_model(env.settings) is not None:
            sim_state = run_land_use_stage(
                scenario=env.scenario,
                settings=env.settings,
                state=interval_scope,
                workspace=env.workspace,
                sim_state=sim_state,
                year=year,
                last_synced=env.last_synced,
                plan_recorder=env.plan_recorder,
            )
            if env.snapshot_manager is not None:
                env.snapshot_manager.maybe_snapshot_interval(
                    reason=f"after_land_use_y{year}"
                )

        if (
            get_land_use_model(env.settings) == "urbansim"
            and get_vehicle_ownership_model(env.settings) == "atlas"
        ):
            _stage_banner(
                f"VEHICLE OWNERSHIP MODEL (ATLAS) FOR YEAR {interval.forecast_year}",
                env.plan_recorder,
            )
            sim_state = run_vehicle_ownership_stage(
                scenario=env.scenario,
                settings=env.settings,
                state=interval_scope,
                workspace=env.workspace,
                sim_state=sim_state,
                year=year,
                last_synced=env.last_synced,
                plan_recorder=env.plan_recorder,
            )
            if env.snapshot_manager is not None:
                env.snapshot_manager.maybe_snapshot_interval(
                    reason=f"after_vehicle_ownership_y{year}"
                )

        if (
            get_activity_demand_model(env.settings) is not None
            or get_traffic_assignment_model(env.settings) is not None
        ):
            sim_state = _run_supply_demand_loop(
                scenario=env.scenario,
                settings=env.settings,
                state=interval_scope,
                workspace=env.workspace,
                sim_state=sim_state,
                year=year,
                env=env,
            )
            if env.snapshot_manager is not None:
                env.snapshot_manager.maybe_snapshot_interval(
                    reason=f"after_supply_demand_y{year}"
                )

        if env.snapshot_manager is not None:
            env.snapshot_manager.maybe_snapshot_interval(
                reason=f"year_boundary_y{year}"
            )

    if (
        last_scope is not None
        and env.settings.postprocessing is not None
        and env.settings.postprocessing.enabled
    ):
        _stage_banner("POST-PROCESSING", env.plan_recorder)
        sim_state = run_postprocessing_stage(
            scenario=env.scenario,
            settings=env.settings,
            state=last_scope,
            workspace=env.workspace,
            sim_state=sim_state,
            year=last_scope.forecast_year,
            last_synced=env.last_synced,
            plan_recorder=env.plan_recorder,
        )
        if env.snapshot_manager is not None:
            env.snapshot_manager.maybe_snapshot_interval(
                reason=f"after_postprocessing_y{last_scope.forecast_year}"
            )

    return sim_state
