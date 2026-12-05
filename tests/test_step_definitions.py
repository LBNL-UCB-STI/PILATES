from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pandas as pd
import pytest

from consist import resolve_step_contract
from consist.core.step_context import StepContext

from pilates.activitysim.outputs import (
    ASIM_OPTIONAL_RUN_OUTPUT_KEYS,
    ASIM_REQUIRED_RUN_OUTPUT_KEYS,
)
from pilates.config.models import BeamArtifactFormatsConfig
from pilates.workflows.artifact_keys import (
    ASIM_HOUSEHOLDS_IN,
    ASIM_LAND_USE_IN,
    ASIM_OMX_SKIMS,
    ASIM_PERSONS_IN,
    ATLAS_VEHICLES2_OUTPUT,
    BEAM_HOUSEHOLDS_IN,
    BEAM_PERSONS_IN,
    BEAM_PLANS_IN,
    BEAM_PLANS_OUT,
    FINAL_SKIMS_OMX,
    LINKSTATS,
    LINKSTATS_WARMSTART,
    USIM_DATASTORE_BASE_H5,
    USIM_DATASTORE_CURRENT_H5,
    USIM_DATASTORE_H5,
    USIM_POPULATION_SOURCE_H5,
    ZARR_SKIMS,
)
from pilates.workflows.contracts import ConfigContract, InputContract, StepCallInputs
from pilates.workflows.sim_state import SimState
from pilates.workflows.consist_metadata import (
    activitysim_config_root_dirs,
    consist_step_meta,
)
from pilates.workflows.steps import (
    STEP_DEFINITIONS,
    activitysim_preprocess,
    atlas_postprocess,
    beam_postprocess,
    postprocessing_definition,
    urbansim_run,
)


_DEFAULT_ACTIVITYSIM = object()


def _settings(*, activitysim: object | None = _DEFAULT_ACTIVITYSIM) -> SimpleNamespace:
    if activitysim is _DEFAULT_ACTIVITYSIM:
        activitysim = SimpleNamespace(
            file_format="csv",
            main_configs_dir="configs",
            output_tables={
                "tables": [
                    "accessibility",
                    "beam_plans",
                    "disaggregate_accessibility",
                    "households",
                    "joint_tour_participants",
                    "land_use",
                    "non_mandatory_tour_destination_accessibility",
                    "persons",
                    "tours",
                    "trips",
                ]
            },
        )
    return SimpleNamespace(
        run=SimpleNamespace(
            region="test",
            models=SimpleNamespace(land_use=None),
        ),
        urbansim=SimpleNamespace(
            command_template="urbansim {0}",
            input_file_template="input_{region_id}.h5",
            input_file_template_year=None,
            output_file_template="output_{year}.h5",
            region_id="001",
            region_mappings={"region_to_region_id": {"test": "001"}},
        ),
        atlas=SimpleNamespace(beamac=0),
        activitysim=activitysim,
        beam=SimpleNamespace(
            config="beam.conf",
            full_skim=None,
            artifact_formats=BeamArtifactFormatsConfig(),
        ),
        write_skims_to_omx=False,
    )


def _state() -> SimpleNamespace:
    return SimpleNamespace(
        year=2030,
        current_year=2030,
        forecast_year=2030,
        iteration=1,
        current_inner_iter=1,
        start_year=2020,
        is_start_year=lambda: False,
    )


def _workspace(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        full_path=str(tmp_path),
        get_usim_mutable_data_dir=lambda: str(tmp_path / "urbansim" / "data"),
        get_atlas_mutable_input_dir=lambda: str(tmp_path / "atlas" / "input"),
        get_atlas_output_dir=lambda: str(tmp_path / "atlas" / "output"),
        get_asim_mutable_data_dir=lambda: str(tmp_path / "activitysim" / "data"),
        get_asim_mutable_configs_dir=lambda: str(tmp_path / "activitysim" / "configs"),
        get_asim_output_dir=lambda: str(tmp_path / "activitysim" / "output"),
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam" / "input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam" / "output"),
    )


def _path(value: Any) -> Path:
    return Path(getattr(value, "path", value))


def _write_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(path.name, encoding="utf-8")


def _configure_urbansim_static_sources(
    settings: SimpleNamespace, tmp_path: Path
) -> None:
    """Provide the configured files fingerprinted by the UrbanSim run contract."""

    source_root = tmp_path / "urbansim-source"
    beam_root = tmp_path / "beam-source"
    zone_source = tmp_path / "geography" / "zones.geojson"
    settings.urbansim.local_data_input_folder = str(source_root)
    settings.beam.local_input_folder = str(beam_root)
    settings.shared = SimpleNamespace(
        skims=SimpleNamespace(fname="skims.omx"),
        geography=SimpleNamespace(
            zones=SimpleNamespace(
                zone_type="taz",
                source_file=str(zone_source),
                canonical_id_col="TAZ",
            ),
            alternative_zones=None,
        ),
    )
    region = settings.run.region
    region_id = settings.urbansim.region_mappings["region_to_region_id"][region]
    for source in (
        beam_root / region / "skims.omx",
        source_root / f"hsize_ct_{region_id}.csv",
        source_root / f"income_rates_{region_id}.csv",
        source_root / f"relmap_{region_id}.csv",
        source_root / "schools_2010.csv",
        source_root / "blocks_school_districts_2010.csv",
        zone_source,
    ):
        _write_file(source)


def _contract_output_paths(
    output_paths: Mapping[str, Any],
) -> dict[str, Path]:
    return {key: _path(value) for key, value in output_paths.items()}


def test_native_step_definition_registry_is_complete_and_consist_resolvable(
    monkeypatch, tmp_path: Path
) -> None:
    expected = {
        "urbansim_run",
        "urbansim_postprocess",
        "atlas_preprocess",
        "atlas_run",
        "atlas_postprocess",
        "activitysim_preprocess",
        "asim_align_zones",
        "asim_stage_pop",
        "activitysim_run",
        "activitysim_postprocess",
        "beam_preprocess",
        "beam_run",
        "beam_postprocess",
        "beam_full_skim",
        "postprocessing",
    }
    settings = _settings()
    state = _state()
    workspace = _workspace(tmp_path)
    _configure_urbansim_static_sources(settings, tmp_path)
    for config_root in activitysim_config_root_dirs(
        settings.activitysim,
        Path(workspace.get_asim_mutable_configs_dir()),
    ):
        config_root.mkdir(parents=True)
        _write_file(config_root / "settings.yaml")
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda *_args, **_kwargs: {},
    )

    assert set(STEP_DEFINITIONS) == expected
    for step_name in (
        "atlas_preprocess",
        "atlas_postprocess",
        "activitysim_preprocess",
        "asim_align_zones",
        "asim_stage_pop",
        "beam_preprocess",
        "beam_full_skim",
    ):
        step = STEP_DEFINITIONS[step_name]
        assert step.outputs is not None, f"{step_name} must define outputs"
        assert step.output_paths is None, f"{step_name} must not define output_paths"

    for name, definition in STEP_DEFINITIONS.items():
        contract = resolve_step_contract(
            definition.function,
            year=2030,
            iteration=1,
            phase="run",
            stage="test",
            runtime_kwargs={
                "settings": settings,
                "state": state,
                "workspace": workspace,
            },
        )

        expected_contract_name = (
            "asim_align_zones__y2030__phase_run"
            if name == "asim_align_zones"
            else f"{name}__y2030__i1__phase_run"
        )
        assert contract.name == expected_contract_name
        assert contract.model == (
            "activitysim" if name.startswith(("activitysim_", "asim_")) else name
        )
        assert contract.input_binding == "paths"

        declared_fn = definition.outputs or definition.output_paths
        if declared_fn is None:
            assert contract.outputs is None
            assert contract.output_paths is None
            continue

        step_inputs = (
            StepCallInputs(
                metadata={"activitysim_produces_zarr": True},
            )
            if name == "activitysim_run"
            else None
        )
        declared_paths = declared_fn(
            settings=settings,
            state=state,
            workspace=workspace,
            step_inputs=step_inputs,
        )
        if contract.output_paths is None:
            assert contract.outputs is not None
            assert set(contract.outputs).issubset(declared_paths)
        else:
            assert _contract_output_paths(
                contract.output_paths
            ) == _contract_output_paths(declared_paths)


def test_activitysim_preprocess_adapter_tolerates_partial_legacy_config_tree(
    monkeypatch, tmp_path: Path
) -> None:
    """Only the run boundary requires the complete staged launch-tree roots."""

    settings = _settings()
    workspace = _workspace(tmp_path)
    main_root = Path(workspace.get_asim_mutable_configs_dir()) / "configs"
    _write_file(main_root / "settings.yaml")
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda *_args, **_kwargs: {},
    )

    adapter = consist_step_meta("activitysim_preprocess")["adapter"](
        StepContext(
            func_name="activitysim_preprocess",
            model="activitysim_preprocess",
            runtime_kwargs={"settings": settings, "workspace": workspace},
        )
    )

    assert adapter is not None


def test_native_step_definitions_classify_every_executable_input_contract() -> None:
    """Only the proven BEAM-preprocess boundary is cacheable."""

    expected_config_kinds = {
        "beam_preprocess": "adapter",
        "beam_run": "adapter",
        "beam_postprocess": "adapter",
        "beam_full_skim": "adapter",
        "activitysim_preprocess": "adapter",
        "asim_align_zones": "adapter",
        "asim_stage_pop": "adapter",
        "activitysim_run": "adapter",
        "activitysim_postprocess": "adapter",
        "urbansim_run": "payload",
        "urbansim_postprocess": "payload",
        "atlas_preprocess": "payload",
        "atlas_run": "payload",
        "atlas_postprocess": "payload",
        "postprocessing": "payload",
    }

    assert set(STEP_DEFINITIONS) == set(expected_config_kinds)
    for name, definition in STEP_DEFINITIONS.items():
        contract = definition.input_contract

        if name in {"beam_preprocess", "urbansim_postprocess", "postprocessing"}:
            assert contract.status == "complete"
            assert contract.reason is None
        else:
            assert contract.status == "incomplete"
            assert contract.reason
        assert contract.config_contract is not None
        assert contract.config_contract.kind == expected_config_kinds[name]


def test_input_contract_requires_the_status_specific_fields() -> None:
    with pytest.raises(ValueError, match="require a reason"):
        InputContract(status="incomplete")
    with pytest.raises(ValueError, match="require a configuration contract"):
        InputContract(status="complete")
    with pytest.raises(ValueError, match="cannot include a reason"):
        InputContract(
            status="complete",
            reason="not allowed",
            config_contract=ConfigContract.payload(),
        )


def test_report_mode_records_contract_without_changing_decorated_config(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda model, settings, workspace_path=None: {
            "config": {"model": model},
            "facet": {"existing": True},
        },
    )
    settings = _settings()
    state = _state()
    workspace = _workspace(tmp_path)

    contract = resolve_step_contract(
        beam_postprocess.function,
        year=2030,
        iteration=1,
        phase="run",
        stage="test",
        runtime_kwargs={
            "settings": settings,
            "state": state,
            "workspace": workspace,
        },
    )

    assert contract.config == {"model": "beam_postprocess"}
    assert contract.facet == {
        "existing": True,
        "native_input_contract": {
            "status": "incomplete",
            "reason": beam_postprocess.input_contract.reason,
            "configuration": {
                "kind": "adapter",
                "available": False,
            },
        },
    }


def test_beam_preprocess_merges_only_its_resolver_owned_identity_closure(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda *_args, **_kwargs: {"config": {"existing": "adapter-input"}},
    )
    closure = {
        "schema_version": "beam_preprocess_identity_v1",
        "selected_roles": (BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN, BEAM_PLANS_IN),
        "launch": {"activitysim_file_format": "parquet"},
    }

    config = consist_step_meta("beam_preprocess")["config"](
        StepContext(
            func_name="beam_preprocess",
            model="beam_preprocess",
            runtime_kwargs={
                "settings": _settings(),
                "workspace": _workspace(tmp_path / "different-workspace"),
                "beam_preprocess_identity_closure": closure,
                "scheduler_allocation": "12345",
                "output_destination": str(tmp_path / "different-workspace" / "out"),
            },
        )
    )

    assert config == {
        "existing": "adapter-input",
        "beam_preprocess_identity": closure,
    }


def test_report_mode_records_unavailable_payload_contract(
    monkeypatch, tmp_path: Path
) -> None:
    payload_contract = InputContract(
        status="incomplete",
        reason="payload resolver has not been closed",
        config_contract=ConfigContract.payload(),
    )
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda *_args, **_kwargs: {"facet": {"existing": True}},
    )

    class Context:
        def get_runtime(self, name: str, default: object = None) -> object:
            return {
                "settings": _settings(),
                "state": _state(),
                "workspace": _workspace(tmp_path),
            }.get(name, default)

    facet = consist_step_meta("postprocessing", input_contract=payload_contract)[
        "facet"
    ](Context())

    assert facet == {
        "existing": True,
        "native_input_contract": {
            "status": "incomplete",
            "reason": "payload resolver has not been closed",
            "configuration": {"kind": "payload", "available": False},
        },
    }


def test_native_steps_declare_static_consist_metadata() -> None:
    expected = {
        "urbansim_run": {
            "inputs": {USIM_DATASTORE_H5},
            "optional": {FINAL_SKIMS_OMX},
            "schema_outputs": {USIM_DATASTORE_H5, "usim_forecast_output"},
        },
        "urbansim_postprocess": {
            "inputs": {USIM_DATASTORE_H5},
            "optional": {USIM_DATASTORE_BASE_H5},
            "schema_outputs": {USIM_DATASTORE_H5, USIM_POPULATION_SOURCE_H5},
        },
        "atlas_preprocess": {
            "inputs": {USIM_DATASTORE_H5},
            "optional": {FINAL_SKIMS_OMX},
            "schema_outputs": {
                "atlas_households_csv",
                "atlas_blocks_csv",
                "atlas_persons_csv",
                "atlas_residential_csv",
                "atlas_jobs_csv",
                "atlas_grave_csv",
                "atlas_accessibility_csv",
            },
        },
        "atlas_run": {
            "inputs": {
                "atlas_households_csv",
                "atlas_blocks_csv",
                "atlas_persons_csv",
                "atlas_residential_csv",
                "atlas_jobs_csv",
                "atlas_grave_csv",
                "atlas_accessibility_csv",
                "prior_atlas_households_csv",
                "prior_atlas_rdata_bundle",
                "prior_atlas_blocks_csv",
                "prior_atlas_persons_csv",
                "prior_atlas_residential_csv",
                "prior_atlas_jobs_csv",
                "prior_atlas_grave_csv",
                "prior_atlas_accessibility_csv",
            },
            "optional": {
                "prior_atlas_blocks_csv",
                "prior_atlas_persons_csv",
                "prior_atlas_residential_csv",
                "prior_atlas_jobs_csv",
                "prior_atlas_grave_csv",
                "prior_atlas_accessibility_csv",
            },
            "schema_outputs": set(),
        },
        "atlas_postprocess": {
            "inputs": {
                "atlas_householdv_csv",
                "atlas_vehicles_csv",
                USIM_DATASTORE_H5,
            },
            "optional": set(),
            "schema_outputs": {USIM_POPULATION_SOURCE_H5, ATLAS_VEHICLES2_OUTPUT},
        },
        "activitysim_preprocess": {
            "inputs": {USIM_POPULATION_SOURCE_H5},
            "optional": {FINAL_SKIMS_OMX},
            "schema_outputs": {
                ASIM_LAND_USE_IN,
                ASIM_HOUSEHOLDS_IN,
                ASIM_PERSONS_IN,
                ASIM_OMX_SKIMS,
            },
        },
        "activitysim_run": {
            "inputs": {
                ASIM_LAND_USE_IN,
                ASIM_HOUSEHOLDS_IN,
                ASIM_PERSONS_IN,
            },
            "optional": {ZARR_SKIMS, ASIM_OMX_SKIMS},
            "schema_outputs": {
                ZARR_SKIMS,
                *ASIM_REQUIRED_RUN_OUTPUT_KEYS,
                *ASIM_OPTIONAL_RUN_OUTPUT_KEYS,
            },
        },
        "activitysim_postprocess": {
            "inputs": {
                ASIM_HOUSEHOLDS_IN,
                ASIM_PERSONS_IN,
                ASIM_LAND_USE_IN,
                ASIM_OMX_SKIMS,
                ZARR_SKIMS,
            },
            "optional": {
                *ASIM_REQUIRED_RUN_OUTPUT_KEYS,
                *ASIM_OPTIONAL_RUN_OUTPUT_KEYS,
                USIM_POPULATION_SOURCE_H5,
                USIM_DATASTORE_CURRENT_H5,
                USIM_DATASTORE_BASE_H5,
                "prior_households_asim_out",
                "prior_persons_asim_out",
                "prior_tours_asim_out",
                "prior_trips_asim_out",
            },
            "schema_outputs": {
                USIM_DATASTORE_H5,
                *ASIM_REQUIRED_RUN_OUTPUT_KEYS,
                *ASIM_OPTIONAL_RUN_OUTPUT_KEYS,
            },
        },
        "beam_preprocess": {
            "inputs": {
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
            },
            "optional": {
                LINKSTATS_WARMSTART,
                ATLAS_VEHICLES2_OUTPUT,
                BEAM_PLANS_OUT,
            },
            "schema_outputs": {
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
                LINKSTATS_WARMSTART,
                "vehicles_beam_in",
            },
        },
        "beam_run": {
            "inputs": {
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
            },
            "optional": {LINKSTATS_WARMSTART, "vehicles_beam_in"},
            "schema_outputs": {LINKSTATS, "beam_plans_out"},
        },
        "beam_postprocess": {
            "inputs": set(),
            "optional": {ZARR_SKIMS},
            "schema_outputs": {ZARR_SKIMS, "final_skims_omx"},
        },
        "beam_full_skim": {
            "inputs": set(),
            "optional": {
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
                LINKSTATS_WARMSTART,
                LINKSTATS,
            },
            "schema_outputs": {"beam_full_skims", "final_skims_omx"},
        },
    }

    for name, expected_metadata in expected.items():
        metadata = STEP_DEFINITIONS[name].function.__consist_step__
        assert set(metadata.inputs or ()) == expected_metadata["inputs"]
        assert set(metadata.optional_input_keys or ()) == expected_metadata["optional"]
        assert set(metadata.schema_outputs or ()) == expected_metadata["schema_outputs"]


def test_native_model_family_projectors_agree_with_declared_destinations(
    tmp_path: Path,
) -> None:
    settings = _settings()
    state = _state()
    workspace = _workspace(tmp_path)

    activitysim_paths = activitysim_preprocess.outputs(
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=None,
    )
    activitysim_outputs = {
        key: _path(activitysim_paths[key])
        for key in (ASIM_LAND_USE_IN, ASIM_HOUSEHOLDS_IN, ASIM_PERSONS_IN)
    }
    for path in activitysim_outputs.values():
        _write_file(path)
    activitysim_projected = activitysim_preprocess.project_outputs(
        {
            key: SimpleNamespace(uri=f"archive://prior/{path.name}")
            for key, path in activitysim_outputs.items()
        },
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )
    assert activitysim_projected.land_use_table == activitysim_outputs[ASIM_LAND_USE_IN]
    assert (
        activitysim_projected.households_table
        == activitysim_outputs[ASIM_HOUSEHOLDS_IN]
    )
    assert activitysim_projected.persons_table == activitysim_outputs[ASIM_PERSONS_IN]

    urbansim_paths = urbansim_run.output_paths(
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=None,
    )
    urbansim_datastore = _path(urbansim_paths[USIM_DATASTORE_H5])
    _write_file(urbansim_datastore)
    urbansim_projected = urbansim_run.project_outputs(
        {USIM_DATASTORE_H5: SimpleNamespace(uri="archive://prior/store.h5")},
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )
    assert urbansim_projected.usim_datastore_h5 == urbansim_datastore

    atlas_paths = atlas_postprocess.outputs(
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=None,
    )
    atlas_output_dir = Path(workspace.get_atlas_output_dir())
    atlas_population = _path(atlas_paths[USIM_POPULATION_SOURCE_H5])
    atlas_vehicles = _path(atlas_paths[ATLAS_VEHICLES2_OUTPUT])
    _write_file(atlas_population)
    _write_file(atlas_vehicles)
    atlas_projected = atlas_postprocess.project_outputs(
        {
            key: SimpleNamespace(uri=f"archive://prior/{key}")
            for key in (
                USIM_POPULATION_SOURCE_H5,
                ATLAS_VEHICLES2_OUTPUT,
            )
        },
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )
    assert atlas_projected.atlas_output_dir == atlas_output_dir
    assert atlas_projected.usim_datastore_h5 == atlas_population
    assert atlas_projected.processed_outputs == {ATLAS_VEHICLES2_OUTPUT: atlas_vehicles}


def test_beam_postprocess_dynamic_output_map_is_resolved_once_for_contract_and_projection(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "source-events.parquet"
    pd.DataFrame({"type": ["Event A", "PathTraversal"]}).to_parquet(
        events_path, index=False
    )
    settings = _settings(activitysim=None)
    state = _state()
    workspace = _workspace(tmp_path)

    resolved = beam_postprocess.resolve_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=SimState(
            extras={
                "events_parquet_2030_1": events_path,
                "raw_od_skims_2030_1": tmp_path / "source-skims.omx",
            }
        ),
    )
    dynamic_paths = resolved.metadata["beam_postprocess_output_paths"]
    assert isinstance(dynamic_paths, Mapping)
    declared_paths = beam_postprocess.output_paths(
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )
    assert {
        key: _path(declared_paths[key]) for key in dynamic_paths
    } == _contract_output_paths(dynamic_paths)
    for path in dynamic_paths.values():
        _write_file(_path(path))

    projected = beam_postprocess.project_outputs(
        {
            key: SimpleNamespace(uri=f"archive://prior/{_path(path).name}")
            for key, path in dynamic_paths.items()
        },
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )
    assert projected.split_events == {
        key: _path(path)
        for key, path in dynamic_paths.items()
        if key.startswith("events_parquet_")
    }
    assert projected.split_event_links == {
        key: _path(path)
        for key, path in dynamic_paths.items()
        if key.startswith("path_traversal_links_")
    }


def test_native_postprocessing_definition_uses_metadata_cache_and_tracked_outputs() -> (
    None
):
    options = postprocessing_definition.cache_options()

    assert options.cache_hydration == "metadata"
    assert options.cache_mode != "overwrite"
    assert postprocessing_definition.archive_outputs is True
    assert postprocessing_definition.project_outputs(
        {"inexus_output": "artifact"},
        settings=object(),
        state=object(),
        workspace=object(),
    ) == {"inexus_output": "artifact"}
