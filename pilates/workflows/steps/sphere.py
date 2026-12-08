from __future__ import annotations

from pathlib import Path

import pandas as pd
from consist import Artifact, OutputArtifactSpec, define_step, require_runtime_kwargs

from pilates.config.models import PilatesConfig
from pilates.generic.runner import GenericRunner
from pilates.sphere.runner import SphereRunner
from pilates.workflows.artifact_keys import (
    IMPACTS_DELTA_BASELINE,
    IMPACTS_EXPOSURE_TABLE,
    IMPACTS_POPULATION_TABLE,
    SPHERE_DIR,
    SPHERE_MANIFEST,
    SPHERE_TOTALS,
    USIM_FORECAST_OUTPUT,
    USIM_POPULATION_SOURCE_H5,
)
from pilates.workflows.consist_metadata import consist_step_meta
from pilates.workflows.contracts import ConfigContract, InputContract, StepDefinition
from pilates.workflows.sim_state import SimState
from pilates.workflows.state import WorkflowState
from pilates.workflows.state_helpers import resolve_forecast_year
from pilates.workflows.steps.impacts import (
    _exposure_population_source,
    _impacts_cache,
    _postsim_source_path,
)
from pilates.workflows.steps.shared import (
    _build_step_call_inputs,
    _native_contract_output_paths,
    _native_execution_options,
)
from pilates.workspace import Workspace

_SPHERE_INPUT_CONTRACT = InputContract(
    status="incomplete",
    reason="SPHERE reads the health rates file outside the Consist inputs",
    config_contract=ConfigContract.payload(),
)
_BASELINE_OUTCOME_COLUMNS = {
    "geoid", "geolevl", "age_grp", "sex_grp", "race_grp", "otcm_nm",
    "year", "source", "mx", "mx_lower", "mx_upper", "q_flag",
}  # fmt: skip


def validate_sphere(settings: PilatesConfig) -> None:
    """Catch a missing image or rates file before BEAM starts."""
    GenericRunner.get_model_and_image(settings, "sphere")
    path = Path(settings.sphere.baseline_outcomes_file)
    if not path.is_file():
        raise FileNotFoundError(f"SPHERE baseline outcomes file not found: {path}")
    missing = _BASELINE_OUTCOME_COLUMNS - set(pd.read_csv(path, nrows=0).columns)
    if missing:
        raise ValueError(
            f"SPHERE baseline outcomes are missing columns {sorted(missing)}: {path}"
        )


def _sphere_paths(*, settings, state, workspace, **_):
    if getattr(settings, "sphere", None) is None:
        return {}
    year = resolve_forecast_year(state) or settings.run.start_year
    root = Path(workspace.get_sphere_output_dir(year))
    return {
        SPHERE_DIR: OutputArtifactSpec(path=root, meta={"directory_artifact": True}),
        SPHERE_MANIFEST: root / "sphere_manifest.yaml",
        SPHERE_TOTALS: root / "totals_all.csv",
    }


def _sphere_inputs(*, settings, state, sim_state: SimState, **_):
    year = resolve_forecast_year(state) or settings.run.start_year
    population_key, population_h5 = _exposure_population_source(
        settings, sim_state, year
    )
    required = [IMPACTS_EXPOSURE_TABLE, IMPACTS_POPULATION_TABLE]
    if settings.impacts.delta_baseline:
        required.append(IMPACTS_DELTA_BASELINE)
    return _build_step_call_inputs(
        candidates={
            **{key: sim_state.extras.get(key) for key in required},
            population_key: population_h5,
        },
        required_roles=(*required, population_key),
        optional_roles=(),
        logical_destinations={},
    )


@define_step(
    model="sphere_run",
    name_template="sphere_run__y{year}__i{iteration}__phase_{phase}",
    inputs={IMPACTS_EXPOSURE_TABLE: None, IMPACTS_POPULATION_TABLE: None},
    optional_input_keys=(
        IMPACTS_DELTA_BASELINE,
        USIM_FORECAST_OUTPUT,
        USIM_POPULATION_SOURCE_H5,
    ),
    schema_outputs=[SPHERE_MANIFEST, SPHERE_TOTALS],
    outputs=_native_contract_output_paths(_sphere_paths),
    input_binding="paths",
    **consist_step_meta("sphere_run", input_contract=_SPHERE_INPUT_CONTRACT),
)
@require_runtime_kwargs("settings", "state", "workspace")
def _native_sphere_run(
    impacts_exposure_table: Artifact,
    impacts_population_table: Artifact,
    *,
    settings: PilatesConfig,
    state: WorkflowState,
    workspace: Workspace,
    usim_forecast_output: Artifact | None = None,
    usim_population_source_h5: Artifact | None = None,
    impacts_delta_baseline: Artifact | None = None,
) -> None:
    SphereRunner("sphere_run", state).run(
        {
            "concentrations": _postsim_source_path(impacts_exposure_table),
            "population": _postsim_source_path(impacts_population_table),
            "urbansim_h5": _postsim_source_path(
                usim_forecast_output or usim_population_source_h5
            ),
            "baseline_outcomes": Path(settings.sphere.baseline_outcomes_file),
            "reference_concentrations": _postsim_source_path(impacts_delta_baseline),
        },
        workspace,
    )


sphere_run = StepDefinition(
    name="sphere_run",
    function=_native_sphere_run,
    resolve_inputs=_sphere_inputs,
    project_outputs=lambda outputs, **_: outputs,
    input_contract=_SPHERE_INPUT_CONTRACT,
    outputs=_sphere_paths,
    execution_options=_native_execution_options,
    cache_options=_impacts_cache,
)
