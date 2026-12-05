from __future__ import annotations

import logging
from pathlib import Path
import shutil
from typing import Any, Dict, Mapping

from consist import (
    ExecutionOptions,
    OutputSet,
    define_step,
)

from pilates.atlas.outputs import (
    AtlasPostprocessOutputs,
    AtlasPreprocessOutputs,
    AtlasRunOutputs,
)
from pilates.atlas.postprocessor import AtlasPostprocessor
from pilates.atlas.preprocessor import AtlasPreprocessor
from pilates.atlas.runner import AtlasLaunchContext, AtlasRunner
from pilates.config.models import PilatesConfig
from pilates.urbansim.postprocessor import get_usim_datastore_fname
from pilates.utils.consist_runtime import require_runtime_kwargs
from pilates.utils.io import get_land_use_model
from pilates.utils.settings_helper import get as get_setting
from pilates.utils.state_access import is_start_year
from pilates.utils.usim_h5 import create_usim_population_source_snapshot
from pilates.workflows.artifact_keys import (
    ATLAS_VEHICLES2_OUTPUT,
    FINAL_SKIMS_OMX,
    USIM_DATASTORE_H5,
    USIM_POPULATION_SOURCE_H5,
)
from pilates.workflows.consist_metadata import consist_step_meta
from pilates.workflows.contracts import (
    ConfigContract,
    InputContract,
    StepCallInputs,
    StepDefinition,
)
from pilates.workflows.scope import StepScope, requires_prior_beam_skim_handoff
from pilates.workflows.sim_state import ArtifactRef, SimState
from pilates.workspace import Workspace

from .shared import (
    _build_step_call_inputs,
    _execution_options_with_launch_context,
    _metadata_cache_options,
    _native_contract_output_paths,
    _native_execution_options,
    _persisted_output_path,
)
from .urbansim import (
    _urbansim_population_source_path,
)

logger = logging.getLogger(__name__)

# Native Consist step definitions.

_ATLAS_HOUSEHOLDV_CSV_INPUT = "atlas_householdv_csv"
_ATLAS_VEHICLES_CSV_INPUT = "atlas_vehicles_csv"
_PRIOR_ATLAS_PREPARED_PARAMS: tuple[tuple[str, str], ...] = (
    ("atlas_blocks_csv", "prior_atlas_blocks_csv"),
    ("atlas_persons_csv", "prior_atlas_persons_csv"),
    ("atlas_residential_csv", "prior_atlas_residential_csv"),
    ("atlas_jobs_csv", "prior_atlas_jobs_csv"),
    ("atlas_grave_csv", "prior_atlas_grave_csv"),
    ("atlas_accessibility_csv", "prior_atlas_accessibility_csv"),
)


def _atlas_run_execution_options(
    *,
    step_inputs: StepCallInputs | None = None,
    **_: Any,
) -> ExecutionOptions:
    """Pass the resolver-owned ATLAS launch context through runtime kwargs."""

    return _execution_options_with_launch_context(
        step_inputs=step_inputs,
        step_name="atlas_run",
        context_key="atlas_launch_context",
        expected_type=AtlasLaunchContext,
    )


def _atlas_preprocess_native_output_paths(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> Dict[str, Any]:
    del step_inputs
    return dict(
        _atlas_preprocess_prepared_input_paths(
            settings=settings,
            state=state,
            workspace=workspace,
        )
    )


def _atlas_prepared_input_paths_for_year(
    *,
    settings: PilatesConfig,
    workspace: Workspace,
    year: int,
    start_year: int,
) -> dict[str, Path]:
    """Project the known prepared CSV members from the declared year root."""
    root = Path(workspace.get_atlas_mutable_input_dir()) / f"year{year}"
    paths: dict[str, Path] = {
        "atlas_households_csv": root / "households.csv",
        "atlas_blocks_csv": root / "blocks.csv",
        "atlas_persons_csv": root / "persons.csv",
        "atlas_residential_csv": root / "residential.csv",
        "atlas_jobs_csv": root / "jobs.csv",
    }
    if year > start_year:
        paths["atlas_grave_csv"] = root / "grave.csv"
    if settings.atlas.beamac > 0:
        paths["atlas_accessibility_csv"] = root / f"accessibility_{year}_tract.csv"
    return paths


def _atlas_preprocess_prepared_input_paths(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
) -> Mapping[str, Path]:
    """Project the known prepared CSV members from the declared year root."""
    return _atlas_prepared_input_paths_for_year(
        settings=settings,
        workspace=workspace,
        year=int(state.forecast_year),
        start_year=int(state.start_year),
    )


def _atlas_run_native_output_paths(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> Dict[str, Any]:
    del settings, step_inputs
    output_dir = Path(workspace.get_atlas_output_dir())
    forecast_year = state.forecast_year
    return {
        f"householdv_{forecast_year}": output_dir / f"householdv_{forecast_year}.csv",
        f"vehicles_{forecast_year}": output_dir / f"vehicles_{forecast_year}.csv",
    }


def _atlas_run_output_sets(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> Mapping[str, OutputSet]:
    """Declare the ATLAS continuation surface exactly."""

    del settings, step_inputs
    forecast_year = state.forecast_year
    continuation_members = ("vehicles_output.RData", "households_output.RData")
    return {
        f"atlas_continuation_{forecast_year}": OutputSet(
            root=Path(workspace.get_atlas_mutable_input_dir()) / f"year{forecast_year}",
            include=continuation_members,
            expected_members=continuation_members,
        ),
    }


def _atlas_postprocess_native_output_paths(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> Dict[str, Any]:
    """
    Declare output paths for ``atlas_postprocess``.

    Publishes ``USIM_POPULATION_SOURCE_H5`` as a distinct post-mutation snapshot
    for downstream ActivitySim runs and, when ``year`` or ``forecast_year`` is
    set on ``state``, ``ATLAS_VEHICLES2_OUTPUT`` for BEAM.
    """
    del step_inputs
    output_year = state.year if state.year is not None else state.forecast_year
    vehicles2_path = (
        Path(workspace.get_atlas_output_dir()) / f"vehicles2_{output_year}.csv"
        if output_year is not None
        else None
    )
    outputs: Dict[str, Any] = {
        USIM_POPULATION_SOURCE_H5: _urbansim_population_source_path(
            settings=settings,
            state=state,
            workspace=workspace,
        ),
    }
    if vehicles2_path is not None:
        outputs[ATLAS_VEHICLES2_OUTPUT] = vehicles2_path
    return outputs


def _resolve_atlas_datastore_target(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState,
    for_postprocess: bool = False,
) -> tuple[bool, Path, ArtifactRef | None]:
    land_use_enabled = bool(
        get_setting(
            settings,
            "land_use_enabled",
            get_land_use_model(settings) is not None
            or get_setting(settings, "urbansim") is not None,
        )
    )
    use_base_datastore = is_start_year(state, settings) or not land_use_enabled
    mutable_dir = Path(workspace.get_usim_mutable_data_dir())
    if use_base_datastore:
        selected_datastore = (
            sim_state.land_use.current_h5 or sim_state.land_use.prior_h5
        )
        usim_input_fname = get_usim_datastore_fname(
            settings,
            io="input",
            year=state.forecast_year,
        )
        datastore_dest = mutable_dir / usim_input_fname
        return True, datastore_dest, selected_datastore

    try:
        main_forecast_year = state.main_forecast_year
    except AttributeError:
        main_forecast_year = None

    if not for_postprocess:
        selected_datastore = (
            sim_state.land_use.forecast_output
            or sim_state.land_use.current_h5
            or sim_state.land_use.merged_h5
            or sim_state.land_use.prior_h5
        )
        target_year = (
            int(main_forecast_year)
            if main_forecast_year is not None
            else int(state.forecast_year)
        )
        datastore_dest = mutable_dir / get_usim_datastore_fname(
            settings,
            io="output",
            year=target_year,
        )
    elif main_forecast_year is not None and int(state.forecast_year) < int(
        main_forecast_year
    ):
        selected_datastore = (
            sim_state.land_use.forecast_output
            or sim_state.land_use.current_h5
            or sim_state.land_use.prior_h5
        )
        datastore_dest = mutable_dir / get_usim_datastore_fname(
            settings,
            io="output",
            year=state.forecast_year,
        )
    else:
        selected_datastore = (
            sim_state.land_use.merged_h5
            or sim_state.land_use.current_h5
            or sim_state.land_use.forecast_output
        )
        datastore_dest = mutable_dir / get_usim_datastore_fname(
            settings,
            io="input",
            year=state.forecast_year,
        )
    return False, datastore_dest, selected_datastore


def _resolve_atlas_preprocess_inputs(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState | None = None,
    **_: Any,
) -> StepCallInputs:
    active_sim_state = sim_state if sim_state is not None else SimState()
    requires_beam_skim = requires_prior_beam_skim_handoff(
        settings=settings,
        state=state,
    )
    _, atlas_input, selected_datastore = _resolve_atlas_datastore_target(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=active_sim_state,
    )
    return _build_step_call_inputs(
        candidates={
            USIM_DATASTORE_H5: selected_datastore,
            FINAL_SKIMS_OMX: active_sim_state.network.skims_omx,
        },
        required_roles=(
            USIM_DATASTORE_H5,
            *((FINAL_SKIMS_OMX,) if requires_beam_skim else ()),
        ),
        optional_roles=(() if requires_beam_skim else (FINAL_SKIMS_OMX,)),
        logical_destinations={
            USIM_DATASTORE_H5: Path(atlas_input),
            FINAL_SKIMS_OMX: Path(workspace.get_atlas_mutable_input_dir())
            / "final_skims.omx",
        },
    )


def _resolve_atlas_run_inputs(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState | None = None,
    prior_outputs: Mapping[str, ArtifactRef] | None = None,
    **_: Any,
) -> StepCallInputs:
    active_sim_state = sim_state if sim_state is not None else SimState()
    prepared_inputs = _atlas_preprocess_prepared_input_paths(
        settings=settings,
        state=state,
        workspace=workspace,
    )
    candidates: dict[str, ArtifactRef | None] = {
        key: (
            prior_outputs.get(key)
            if prior_outputs is not None
            else active_sim_state.extras.get(key)
        )
        for key in prepared_inputs
    }
    logical_destinations = dict(prepared_inputs)
    required_roles = list(prepared_inputs)
    optional_roles: list[str] = []

    if not is_start_year(state, settings):
        continuation = active_sim_state.atlas.continuation
        step_years = int(get_setting(settings, "atlas.step_years", 2) or 2)
        prev_year = int(state.forecast_year) - step_years
        if continuation is None:
            raise RuntimeError(
                f"ATLAS run for year {state.forecast_year} requires "
                f"SimState.atlas.continuation from year {prev_year}."
            )
        if continuation.year != prev_year:
            raise RuntimeError(
                f"ATLAS continuation year mismatch for year {state.forecast_year}: "
                f"expected {prev_year}, got {continuation.year}."
            )
        prev_dir = Path(workspace.get_atlas_mutable_input_dir()) / f"year{prev_year}"
        candidates["prior_atlas_households_csv"] = continuation.households_csv
        candidates["prior_atlas_rdata_bundle"] = continuation.rdata_bundle
        logical_destinations["prior_atlas_households_csv"] = prev_dir / "households.csv"
        logical_destinations["prior_atlas_rdata_bundle"] = prev_dir
        required_roles.extend(
            ("prior_atlas_households_csv", "prior_atlas_rdata_bundle")
        )
        prev_prepared_paths = _atlas_prepared_input_paths_for_year(
            settings=settings,
            workspace=workspace,
            year=prev_year,
            start_year=int(state.start_year),
        )
        for prep_key, param_name in _PRIOR_ATLAS_PREPARED_PARAMS:
            artifact_ref = continuation.prepared_inputs.get(prep_key)
            dest_path = prev_prepared_paths.get(prep_key)
            if artifact_ref is not None and dest_path is not None:
                candidates[param_name] = artifact_ref
                logical_destinations[param_name] = dest_path
                optional_roles.append(param_name)

    launch_context = AtlasLaunchContext(
        input_root=Path(workspace.get_atlas_mutable_input_dir()),
        output_root=Path(workspace.get_atlas_output_dir()),
    )
    return _build_step_call_inputs(
        candidates=candidates,
        required_roles=tuple(required_roles),
        optional_roles=tuple(optional_roles),
        logical_destinations=logical_destinations,
        metadata={"atlas_launch_context": launch_context},
    )


def _resolve_atlas_postprocess_inputs(
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    sim_state: SimState | None = None,
    **_: Any,
) -> StepCallInputs:
    active_sim_state = sim_state if sim_state is not None else SimState()
    forecast_year = state.forecast_year
    _, datastore_dest, selected_datastore = _resolve_atlas_datastore_target(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=active_sim_state,
        for_postprocess=True,
    )
    semantic_roles = {
        _ATLAS_HOUSEHOLDV_CSV_INPUT: f"householdv_{forecast_year}",
        _ATLAS_VEHICLES_CSV_INPUT: f"vehicles_{forecast_year}",
        USIM_DATASTORE_H5: USIM_DATASTORE_H5,
    }
    logical_destinations = {
        _ATLAS_HOUSEHOLDV_CSV_INPUT: Path(workspace.get_atlas_output_dir())
        / f"householdv_{forecast_year}.csv",
        _ATLAS_VEHICLES_CSV_INPUT: Path(workspace.get_atlas_output_dir())
        / f"vehicles_{forecast_year}.csv",
        USIM_DATASTORE_H5: datastore_dest,
    }
    candidates: dict[str, ArtifactRef | None] = {
        _ATLAS_HOUSEHOLDV_CSV_INPUT: active_sim_state.atlas.households_with_cars,
        _ATLAS_VEHICLES_CSV_INPUT: active_sim_state.atlas.vehicles,
        USIM_DATASTORE_H5: selected_datastore,
    }
    return _build_step_call_inputs(
        candidates=candidates,
        required_roles=tuple(semantic_roles),
        optional_roles=(),
        logical_destinations=logical_destinations,
        metadata={"semantic_role_by_parameter": semantic_roles},
    )


_ATLAS_PREPROCESS_INPUT_CONTRACT = InputContract(
    status="incomplete",
    reason="conditional workspace skim fallback remains available",
    config_contract=ConfigContract.payload(),
)
_ATLAS_RUN_INPUT_CONTRACT = InputContract(
    status="incomplete",
    reason="static inputs are identity-only model-root reads",
    config_contract=ConfigContract.payload(),
)
_ATLAS_POSTPROCESS_INPUT_CONTRACT = InputContract(
    status="incomplete",
    reason="vehicle mapping is discovered in the mutable ATLAS root",
    config_contract=ConfigContract.payload(),
)


@define_step(
    model="atlas_preprocess",
    name_template="atlas_preprocess__y{year}__i{iteration}__phase_{phase}",
    inputs={USIM_DATASTORE_H5: None},
    optional_input_keys=(FINAL_SKIMS_OMX,),
    schema_outputs=[
        "atlas_households_csv",
        "atlas_blocks_csv",
        "atlas_persons_csv",
        "atlas_residential_csv",
        "atlas_jobs_csv",
        "atlas_grave_csv",
        "atlas_accessibility_csv",
    ],
    outputs=_native_contract_output_paths(_atlas_preprocess_native_output_paths),
    input_binding="paths",
    **consist_step_meta(
        "atlas_preprocess", input_contract=_ATLAS_PREPROCESS_INPUT_CONTRACT
    ),
)
@require_runtime_kwargs("settings", "state", "workspace")
def _native_atlas_preprocess(
    usim_datastore_h5: Path,
    final_skims_omx: Path | None = None,
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
) -> None:
    AtlasPreprocessor("atlas", state).preprocess(
        workspace,
        usim_datastore_h5=usim_datastore_h5,
        final_skims_omx=final_skims_omx,
        allow_workspace_skim_fallback=not requires_prior_beam_skim_handoff(
            settings=settings,
            state=state,
        ),
    )


def _stage_and_verify_prior_atlas_continuation(
    *,
    settings: PilatesConfig,
    state: StepScope,
    input_root: Path,
    prior_atlas_households_csv: Path | None,
    prior_atlas_rdata_bundle: Path | None,
    prior_prepared_csvs: Mapping[str, Path | None] | None = None,
) -> None:
    """Stage prior subyear continuation files into ``input_root/year{prev}`` and assert."""
    if is_start_year(state, settings):
        return
    step_years = int(get_setting(settings, "atlas.step_years", 2) or 2)
    prev_year = int(state.forecast_year) - step_years
    prev_dir = Path(input_root) / f"year{prev_year}"
    prev_dir.mkdir(parents=True, exist_ok=True)
    if prior_atlas_households_csv is not None:
        dst_hh = prev_dir / "households.csv"
        if prior_atlas_households_csv.is_file() and (
            not dst_hh.exists()
            or prior_atlas_households_csv.resolve() != dst_hh.resolve()
        ):
            shutil.copy2(prior_atlas_households_csv, dst_hh)
    if prior_prepared_csvs:
        for filename, src_path in prior_prepared_csvs.items():
            if src_path is None or not src_path.is_file():
                continue
            dst_path = prev_dir / filename
            if not dst_path.exists() or src_path.resolve() != dst_path.resolve():
                shutil.copy2(src_path, dst_path)
    if prior_atlas_rdata_bundle is not None:
        for fname in ("vehicles_output.RData", "households_output.RData"):
            src = prior_atlas_rdata_bundle / fname
            dst = prev_dir / fname
            if src.is_file() and (not dst.exists() or src.resolve() != dst.resolve()):
                shutil.copy2(src, dst)
    missing = [
        fname
        for fname in (
            "households.csv",
            "vehicles_output.RData",
            "households_output.RData",
        )
        if not (prev_dir / fname).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Cannot start ATLAS for forecast year {state.forecast_year}: "
            f"prior subyear {prev_year} continuation input(s) missing in {prev_dir}: "
            f"{', '.join(missing)}"
        )


@define_step(
    model="atlas_run",
    name_template="atlas_run__y{year}__i{iteration}__phase_{phase}",
    inputs={
        "atlas_households_csv": None,
        "atlas_blocks_csv": None,
        "atlas_persons_csv": None,
        "atlas_residential_csv": None,
        "atlas_jobs_csv": None,
        "atlas_grave_csv": None,
        "atlas_accessibility_csv": None,
        "prior_atlas_households_csv": None,
        "prior_atlas_rdata_bundle": None,
        "prior_atlas_blocks_csv": None,
        "prior_atlas_persons_csv": None,
        "prior_atlas_residential_csv": None,
        "prior_atlas_jobs_csv": None,
        "prior_atlas_grave_csv": None,
        "prior_atlas_accessibility_csv": None,
    },
    optional_input_keys=(
        "prior_atlas_blocks_csv",
        "prior_atlas_persons_csv",
        "prior_atlas_residential_csv",
        "prior_atlas_jobs_csv",
        "prior_atlas_grave_csv",
        "prior_atlas_accessibility_csv",
    ),
    schema_outputs=[],
    output_paths=_native_contract_output_paths(_atlas_run_native_output_paths),
    input_binding="paths",
    **consist_step_meta("atlas_run", input_contract=_ATLAS_RUN_INPUT_CONTRACT),
)
@require_runtime_kwargs("settings", "state", "workspace", "atlas_launch_context")
def _native_atlas_run(
    atlas_households_csv: Path,
    atlas_blocks_csv: Path,
    atlas_persons_csv: Path,
    atlas_residential_csv: Path,
    atlas_jobs_csv: Path,
    atlas_grave_csv: Path | None = None,
    atlas_accessibility_csv: Path | None = None,
    prior_atlas_households_csv: Path | None = None,
    prior_atlas_rdata_bundle: Path | None = None,
    prior_atlas_blocks_csv: Path | None = None,
    prior_atlas_persons_csv: Path | None = None,
    prior_atlas_residential_csv: Path | None = None,
    prior_atlas_jobs_csv: Path | None = None,
    prior_atlas_grave_csv: Path | None = None,
    prior_atlas_accessibility_csv: Path | None = None,
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    atlas_launch_context: AtlasLaunchContext,
) -> None:
    step_years = int(get_setting(settings, "atlas.step_years", 2) or 2)
    prev_year = int(state.forecast_year) - step_years
    _stage_and_verify_prior_atlas_continuation(
        settings=settings,
        state=state,
        input_root=atlas_launch_context.input_root,
        prior_atlas_households_csv=prior_atlas_households_csv,
        prior_atlas_rdata_bundle=prior_atlas_rdata_bundle,
        prior_prepared_csvs={
            "blocks.csv": prior_atlas_blocks_csv,
            "persons.csv": prior_atlas_persons_csv,
            "residential.csv": prior_atlas_residential_csv,
            "jobs.csv": prior_atlas_jobs_csv,
            "grave.csv": prior_atlas_grave_csv,
            f"accessibility_{prev_year}_tract.csv": prior_atlas_accessibility_csv,
        },
    )
    received_inputs = {
        "atlas_households_csv": atlas_households_csv,
        "atlas_blocks_csv": atlas_blocks_csv,
        "atlas_persons_csv": atlas_persons_csv,
        "atlas_residential_csv": atlas_residential_csv,
        "atlas_jobs_csv": atlas_jobs_csv,
        **({"atlas_grave_csv": atlas_grave_csv} if atlas_grave_csv is not None else {}),
        **(
            {"atlas_accessibility_csv": atlas_accessibility_csv}
            if atlas_accessibility_csv is not None
            else {}
        ),
    }
    expected_inputs = _atlas_preprocess_prepared_input_paths(
        settings=settings,
        state=state,
        workspace=workspace,
    )
    if received_inputs != expected_inputs:
        raise RuntimeError(
            "ATLAS run received prepared inputs at unexpected destinations: "
            f"expected {expected_inputs}, got {received_inputs}"
        )
    AtlasRunner("atlas", state).run(
        AtlasPreprocessOutputs(
            atlas_mutable_input_dir=atlas_launch_context.input_root,
            prepared_inputs=received_inputs,
        ),
        atlas_launch_context,
    )


@define_step(
    model="atlas_postprocess",
    name_template="atlas_postprocess__y{year}__i{iteration}__phase_{phase}",
    inputs={
        _ATLAS_HOUSEHOLDV_CSV_INPUT: None,
        _ATLAS_VEHICLES_CSV_INPUT: None,
        USIM_DATASTORE_H5: None,
    },
    schema_outputs=[USIM_POPULATION_SOURCE_H5, ATLAS_VEHICLES2_OUTPUT],
    outputs=_native_contract_output_paths(_atlas_postprocess_native_output_paths),
    input_binding="paths",
    **consist_step_meta(
        "atlas_postprocess", input_contract=_ATLAS_POSTPROCESS_INPUT_CONTRACT
    ),
)
@require_runtime_kwargs("settings", "state", "workspace")
def _native_atlas_postprocess(
    atlas_householdv_csv: Path,
    atlas_vehicles_csv: Path,
    usim_datastore_h5: Path,
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
) -> None:
    forecast_year = state.forecast_year
    atlas_output_dir = Path(workspace.get_atlas_output_dir())
    expected_raw_outputs = {
        f"householdv_{forecast_year}": atlas_output_dir
        / f"householdv_{forecast_year}.csv",
        f"vehicles_{forecast_year}": atlas_output_dir / f"vehicles_{forecast_year}.csv",
    }
    received_raw_outputs = {
        f"householdv_{forecast_year}": atlas_householdv_csv,
        f"vehicles_{forecast_year}": atlas_vehicles_csv,
    }
    for key, expected_path in expected_raw_outputs.items():
        received_path = received_raw_outputs[key]
        if received_path != expected_path:
            raise RuntimeError(
                "ATLAS postprocess received raw output at an unexpected destination: "
                f"expected {expected_path}, got {received_path}"
            )
    AtlasPostprocessor("atlas", state).postprocess(
        AtlasRunOutputs(
            atlas_output_dir=atlas_output_dir,
            raw_outputs=received_raw_outputs,
        ),
        workspace,
        usim_datastore_h5=usim_datastore_h5,
    )
    destination_h5 = Path(
        _atlas_postprocess_native_output_paths(
            settings=settings, state=state, workspace=workspace
        )[USIM_POPULATION_SOURCE_H5]
    )
    create_usim_population_source_snapshot(
        source_h5=usim_datastore_h5,
        destination_h5=destination_h5,
        year=state.forecast_year,
    )
    if not state.is_start_year():
        from pilates.workflows.orchestrator import (
            _validate_population_h5_for_activitysim_year,
        )

        _validate_population_h5_for_activitysim_year(
            path=destination_h5,
            year=state.forecast_year,
            context=f"ATLAS postprocess local output y{state.forecast_year}",
        )


def _project_atlas_preprocess(
    outputs: Mapping[str, Any],
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> AtlasPreprocessOutputs:
    del step_inputs
    declared_outputs = _atlas_preprocess_native_output_paths(
        settings=settings, state=state, workspace=workspace
    )
    prepared_inputs = {
        key: _persisted_output_path(
            outputs,
            step_name="atlas_preprocess",
            key=key,
            declared_outputs=declared_outputs,
            workspace=workspace,
        )
        for key in declared_outputs
    }
    projected = AtlasPreprocessOutputs(
        atlas_mutable_input_dir=Path(workspace.get_atlas_mutable_input_dir()),
        prepared_inputs=prepared_inputs,
    )
    return projected


def _project_atlas_run(
    outputs: Mapping[str, Any],
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> AtlasRunOutputs:
    del step_inputs
    declared_outputs = _atlas_run_native_output_paths(
        settings=settings, state=state, workspace=workspace
    )
    projected = AtlasRunOutputs(
        atlas_output_dir=Path(workspace.get_atlas_output_dir()),
        raw_outputs={
            key: _persisted_output_path(
                outputs,
                step_name="atlas_run",
                key=key,
                declared_outputs=declared_outputs,
                workspace=workspace,
            )
            for key in declared_outputs
        },
    )
    return projected


def _project_atlas_postprocess(
    outputs: Mapping[str, Any],
    *,
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
    step_inputs: StepCallInputs | None = None,
) -> AtlasPostprocessOutputs:
    del step_inputs
    declared_outputs = _atlas_postprocess_native_output_paths(
        settings=settings, state=state, workspace=workspace
    )
    projected = AtlasPostprocessOutputs(
        atlas_output_dir=Path(workspace.get_atlas_output_dir()),
        usim_datastore_h5=_persisted_output_path(
            outputs,
            step_name="atlas_postprocess",
            key=USIM_POPULATION_SOURCE_H5,
            declared_outputs=declared_outputs,
            workspace=workspace,
        ),
        processed_outputs={
            ATLAS_VEHICLES2_OUTPUT: _persisted_output_path(
                outputs,
                step_name="atlas_postprocess",
                key=ATLAS_VEHICLES2_OUTPUT,
                declared_outputs=declared_outputs,
                workspace=workspace,
            )
        },
    )
    return projected


ATLAS_PREPROCESS = StepDefinition(
    name="atlas_preprocess",
    function=_native_atlas_preprocess,
    resolve_inputs=_resolve_atlas_preprocess_inputs,
    project_outputs=_project_atlas_preprocess,
    input_contract=_ATLAS_PREPROCESS_INPUT_CONTRACT,
    outputs=_atlas_preprocess_native_output_paths,
    execution_options=_native_execution_options,
    cache_options=_metadata_cache_options(),
    optional_output_keys=("atlas_accessibility_csv",),
)

ATLAS_RUN = StepDefinition(
    name="atlas_run",
    function=_native_atlas_run,
    resolve_inputs=_resolve_atlas_run_inputs,
    project_outputs=_project_atlas_run,
    input_contract=_ATLAS_RUN_INPUT_CONTRACT,
    output_paths=_atlas_run_native_output_paths,
    output_sets=_atlas_run_output_sets,
    execution_options=_atlas_run_execution_options,
    cache_options=_metadata_cache_options(),
)

ATLAS_POSTPROCESS = StepDefinition(
    name="atlas_postprocess",
    function=_native_atlas_postprocess,
    resolve_inputs=_resolve_atlas_postprocess_inputs,
    project_outputs=_project_atlas_postprocess,
    input_contract=_ATLAS_POSTPROCESS_INPUT_CONTRACT,
    outputs=_atlas_postprocess_native_output_paths,
    execution_options=_native_execution_options,
    cache_options=_metadata_cache_options(),
)

# Canonical registry members use the workflow step names. Uppercase aliases keep
# the definitions convenient to import in focused model tests.
atlas_preprocess = ATLAS_PREPROCESS
atlas_run = ATLAS_RUN
atlas_postprocess = ATLAS_POSTPROCESS
