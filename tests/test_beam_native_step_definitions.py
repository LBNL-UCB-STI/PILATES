import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from consist import (
    Artifact,
    Tracker,
    resolve_step_contract,
)
from pilates.config.models import BeamArtifactFormatsConfig
from pilates.utils.archive_paths import resolve_workspace_uri_path

from pilates.workflows.artifact_keys import (
    ATLAS_VEHICLES2_OUTPUT,
    BEAM_HOUSEHOLDS_IN,
    BEAM_PERSONS_IN,
    BEAM_PLANS_IN,
    BEAM_PLANS_OUT,
    LINKSTATS_WARMSTART,
    ZARR_SKIMS,
)
from pilates.workflows.steps.beam import (
    _beam_preprocess_identity_payload,
    _beam_preprocess_native_output_paths,
    _beam_run_native_output_paths,
    _materialize_native_outputs,
    _native_beam_preprocess,
    _native_beam_run,
    _project_beam_run_outputs,
    _resolve_beam_preprocess_inputs,
    _native_beam_postprocess,
    beam_full_skim,
    beam_postprocess,
    beam_preprocess,
    beam_run,
)
from pilates.workflows.contracts import StepCallInputs
from pilates.workflows.sim_state import AtlasState, NetworkState, SimState
from pilates.workflows.step_execution import execute_step
from pilates.workflows.steps import beam as beam_steps
from pilates.beam import beam_exchange
from pilates.beam.launch_config import BeamLaunchConfig
from pilates.beam.outputs import BeamPreprocessOutputs, BeamRunOutputs
from pilates.beam.preprocessor import BeamPreprocessor


def _empty_resolved_inputs() -> StepCallInputs:
    return StepCallInputs()


def test_beam_preprocess_identity_payload_is_portable_and_role_sensitive() -> None:
    """The closure names material choices, never run-local destinations."""

    settings = SimpleNamespace(
        activitysim=SimpleNamespace(file_format="parquet"),
        beam=SimpleNamespace(skim_zone_geoid_col="TAZ"),
    )
    base = StepCallInputs(
        inputs={
            BEAM_PLANS_IN: Path("/workspace-a/plans.parquet"),
            BEAM_HOUSEHOLDS_IN: Path("/workspace-a/households.parquet"),
            BEAM_PERSONS_IN: Path("/workspace-a/persons.parquet"),
        },
        logical_destinations={BEAM_PLANS_IN: Path("/workspace-a/output/plans.parquet")},
        metadata={
            "beam_preprocess_context": {
                "primary_config": Path("/workspace-a/beam.conf"),
                "exchange_scenario_folder": Path("/workspace-a/scenario"),
            }
        },
    )
    equivalent_other_workspace = StepCallInputs(
        inputs={
            BEAM_PLANS_IN: Path("/workspace-b/plans.parquet"),
            BEAM_HOUSEHOLDS_IN: Path("/workspace-b/households.parquet"),
            BEAM_PERSONS_IN: Path("/workspace-b/persons.parquet"),
        },
        logical_destinations={
            BEAM_PLANS_IN: Path("/workspace-b/other-output/plans.parquet")
        },
        metadata={
            "beam_preprocess_context": {
                "primary_config": Path("/workspace-b/beam.conf"),
                "exchange_scenario_folder": Path("/workspace-b/scenario"),
            }
        },
    )
    with_warmstart = StepCallInputs(
        inputs={
            **dict(base.inputs),
            LINKSTATS_WARMSTART: Path("/workspace-a/linkstats.parquet"),
        },
    )

    payload = _beam_preprocess_identity_payload(settings=settings, step_inputs=base)

    assert payload == _beam_preprocess_identity_payload(
        settings=settings, step_inputs=equivalent_other_workspace
    )
    assert payload != _beam_preprocess_identity_payload(
        settings=settings, step_inputs=with_warmstart
    )
    assert payload != _beam_preprocess_identity_payload(
        settings=SimpleNamespace(
            activitysim=SimpleNamespace(file_format="csv"),
            beam=SimpleNamespace(skim_zone_geoid_col="TAZ"),
        ),
        step_inputs=base,
    )
    assert "/workspace-a" not in repr(payload)
    assert payload == {
        "schema_version": "beam_preprocess_identity_v1",
        "input_contract": {"status": "complete", "config_contract": "adapter:beam"},
        "selected_roles": (
            BEAM_HOUSEHOLDS_IN,
            BEAM_PERSONS_IN,
            BEAM_PLANS_IN,
        ),
        "launch": {
            "activitysim_file_format": "parquet",
            "zone_preparation": {
                "enabled": False,
                "canonical_id_column": None,
                "canonical_index_column": None,
                "beam_sort_column": "TAZ",
            },
            "plan_memory": {
                "max_plans_memory": 5,
                "discard_plans_every_year": False,
                "plan_memory_beta": 1.0,
                "new_plan_selection_policy": "force_new",
                "new_plan_initial_score": 0.0,
                "new_plan_adoption_rate": 1.0,
                "plan_selection_random_seed": 42,
                "plan_memory_unit": "person",
            },
        },
    }


def test_beam_preprocess_caches_across_workspaces_and_misses_on_material_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent native preprocessing hydrates outputs into a fresh workspace."""

    local_root = tmp_path / "local"
    archive_root = tmp_path / "archive"
    tracker = Tracker(
        run_dir=local_root / "consist-runs",
        db_path=str(local_root / "provenance.duckdb"),
        hashing_strategy="full",
        mounts={"workspace": str(tmp_path)},
    )
    monkeypatch.setenv("PILATES_DISABLE_BEAM_CONFIG_ADAPTER", "1")
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda **_kwargs: {"config": {"model": "beam"}, "identity_inputs": []},
    )

    artifacts: dict[str, object] = {}
    with tracker.start_run("seed_beam_preprocess_inputs", "test"):
        for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
            source = tmp_path / "sources" / f"{key}.parquet"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(f"{key}\n", encoding="utf-8")
            artifacts[key] = tracker.log_artifact(source, key=key, direction="input")
        warmstart = tmp_path / "sources" / "linkstats_warmstart.parquet"
        warmstart.write_text("warmstart\n", encoding="utf-8")
        artifacts[LINKSTATS_WARMSTART] = tracker.log_artifact(
            warmstart, key=LINKSTATS_WARMSTART, direction="input"
        )

    calls: list[Path] = []

    def _preprocess(
        _self: BeamPreprocessor,
        run_workspace: object,
        *,
        beam_preprocess_inputs: dict[str, Path],
        beam_preprocess_context: object,
    ) -> BeamPreprocessOutputs:
        del beam_preprocess_context
        mutable_data_dir = Path(run_workspace.get_beam_mutable_data_dir())
        calls.append(mutable_data_dir)
        prepared: dict[str, Path] = {}
        for key, source in beam_preprocess_inputs.items():
            destination = mutable_data_dir / "prepared" / Path(source).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            prepared[key] = destination
        return BeamPreprocessOutputs(
            beam_mutable_data_dir=mutable_data_dir,
            prepared_inputs=prepared,
        )

    monkeypatch.setattr(BeamPreprocessor, "preprocess", _preprocess)

    def _settings(*, file_format: str = "parquet") -> SimpleNamespace:
        return SimpleNamespace(
            run=SimpleNamespace(
                region="test-region",
                enable_archive_copy=True,
                models=SimpleNamespace(traffic_assignment=None, travel=None),
            ),
            beam=SimpleNamespace(
                config="beam.conf",
                scenario_folder="",
                skim_zone_geoid_col="TAZ",
                admission=None,
            ),
            activitysim=SimpleNamespace(file_format=file_format),
            shared=SimpleNamespace(geography=SimpleNamespace(zones=None)),
            vehicle_ownership_model_enabled=False,
        )

    def _workspace(root: Path) -> SimpleNamespace:
        mutable_data_dir = root / "beam-input"
        config = mutable_data_dir / "test-region" / "beam.conf"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text("beam {}\n", encoding="utf-8")
        return SimpleNamespace(
            full_path=str(root),
            archive_run_dir=str(archive_root),
            get_beam_mutable_data_dir=lambda: str(mutable_data_dir),
        )

    def _execute(
        *,
        scenario_name: str,
        workspace: SimpleNamespace,
        settings: SimpleNamespace,
        include_warmstart: bool = False,
    ) -> tuple[object, BeamPreprocessOutputs]:
        with tracker.scenario(scenario_name) as scenario:
            for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
                scenario.coupler.set_from_artifact(key, artifacts[key])
            if include_warmstart:
                scenario.coupler.set_from_artifact(
                    LINKSTATS_WARMSTART, artifacts[LINKSTATS_WARMSTART]
                )
            return execute_step(
                scenario=scenario,
                definition=beam_preprocess,
                settings=settings,
                state=SimpleNamespace(
                    year=2030,
                    current_inner_iter=0,
                    full_settings=settings,
                ),
                workspace=workspace,
                stage="traffic_assignment",
                year=2030,
                iteration=0,
                phase="preprocess",
                sim_state=SimState(
                    network=NetworkState(
                        linkstats_warmstart=(
                            artifacts[LINKSTATS_WARMSTART]
                            if include_warmstart
                            else None
                        )
                    ),
                    extras={
                        key: artifacts[key]
                        for key in (
                            BEAM_PLANS_IN,
                            BEAM_HOUSEHOLDS_IN,
                            BEAM_PERSONS_IN,
                        )
                    },
                ),
            )

    cold_workspace = _workspace(tmp_path / "cold-workspace")
    cold_result, cold_outputs = _execute(
        scenario_name="beam-preprocess-cold",
        workspace=cold_workspace,
        settings=_settings(),
    )
    assert not cold_result.cache_hit
    assert calls == [Path(cold_workspace.get_beam_mutable_data_dir())]

    hit_workspace = _workspace(tmp_path / "fresh-workspace")
    hit_result, hit_outputs = _execute(
        scenario_name="beam-preprocess-hit",
        workspace=hit_workspace,
        settings=_settings(),
    )
    assert hit_result.cache_hit
    assert calls == [Path(cold_workspace.get_beam_mutable_data_dir())]
    assert set(hit_result.outputs) == set(cold_result.outputs)
    assert set(hit_outputs.prepared_inputs) == set(cold_outputs.prepared_inputs)
    assert all(
        path.is_relative_to(Path(hit_workspace.full_path))
        for path in hit_outputs.prepared_inputs.values()
    )

    optional_role_workspace = _workspace(tmp_path / "optional-role-workspace")
    optional_role_result, _ = _execute(
        scenario_name="beam-preprocess-optional-role-miss",
        workspace=optional_role_workspace,
        settings=_settings(),
        include_warmstart=True,
    )
    assert not optional_role_result.cache_hit
    assert calls[-1] == Path(optional_role_workspace.get_beam_mutable_data_dir())

    launch_change_workspace = _workspace(tmp_path / "launch-change-workspace")
    launch_change_result, _ = _execute(
        scenario_name="beam-preprocess-launch-change-miss",
        workspace=launch_change_workspace,
        settings=_settings(file_format="csv"),
    )
    assert not launch_change_result.cache_hit
    assert calls == [
        Path(cold_workspace.get_beam_mutable_data_dir()),
        Path(optional_role_workspace.get_beam_mutable_data_dir()),
        Path(launch_change_workspace.get_beam_mutable_data_dir()),
    ]


def _beam_settings(
    *,
    skim_format: str = "zarr",
    linkstats_format: str = "parquet",
) -> SimpleNamespace:
    return SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            start_year=2030,
            models=SimpleNamespace(traffic_assignment="beam"),
        ),
        beam=SimpleNamespace(
            artifact_formats=BeamArtifactFormatsConfig(
                activitysim_skims=skim_format,
                linkstats=linkstats_format,
            ),
            admission=None,
        ),
    )


def _write_event_types(path: Path, event_types: list[str]) -> None:
    import pandas as pd

    pd.DataFrame({"type": event_types}).to_parquet(path, index=False)


def test_materialize_native_outputs_preserves_same_directory_source(
    tmp_path: Path,
) -> None:
    skims = tmp_path / "skims.zarr"
    marker = skims / ".zgroup"
    marker.parent.mkdir()
    marker.write_text('{"zarr_format": 2}\n', encoding="utf-8")

    _materialize_native_outputs(
        source_paths={ZARR_SKIMS: skims},
        declared_outputs={ZARR_SKIMS: skims},
    )

    assert marker.read_text(encoding="utf-8") == '{"zarr_format": 2}\n'


def test_beam_preprocess_output_paths_preserve_parquet_warmstart_suffix(
    tmp_path: Path,
) -> None:
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    step_inputs = StepCallInputs(
        inputs={LINKSTATS_WARMSTART: tmp_path / "linkstats.parquet"},
        metadata={"native_output_keys": (LINKSTATS_WARMSTART,)},
    )

    outputs = _beam_preprocess_native_output_paths(
        settings=SimpleNamespace(),
        state=SimpleNamespace(),
        workspace=workspace,
        step_inputs=step_inputs,
    )

    assert outputs[LINKSTATS_WARMSTART] == (
        tmp_path
        / "beam-input"
        / ".pilates-consist-outputs"
        / "beam_preprocess"
        / "linkstats_warmstart.parquet"
    )


@pytest.mark.parametrize(
    ("file_format", "expected_suffix"),
    (("parquet", ".parquet"), ("csv", ".csv.gz")),
)
def test_beam_preprocess_output_paths_match_population_file_format(
    tmp_path: Path,
    file_format: str,
    expected_suffix: str,
) -> None:
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    settings = SimpleNamespace(activitysim=SimpleNamespace(file_format=file_format))
    step_inputs = StepCallInputs(
        inputs={},
        metadata={
            "native_output_keys": (
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
                "vehicles_beam_in",
            )
        },
    )

    outputs = _beam_preprocess_native_output_paths(
        settings=settings,
        state=SimpleNamespace(),
        workspace=workspace,
        step_inputs=step_inputs,
    )

    assert all(
        str(outputs[key]).endswith(expected_suffix)
        for key in (
            BEAM_PLANS_IN,
            BEAM_HOUSEHOLDS_IN,
            BEAM_PERSONS_IN,
            "vehicles_beam_in",
        )
    )


@pytest.mark.parametrize(
    ("linkstats_format", "expected_filename"),
    (
        ("parquet", "linkstats.parquet"),
        ("csv.gz", "linkstats.csv.gz"),
    ),
)
def test_beam_run_output_paths_use_configured_linkstats_suffix(
    tmp_path: Path,
    linkstats_format: str,
    expected_filename: str,
) -> None:
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )

    outputs = _beam_run_native_output_paths(
        settings=_beam_settings(linkstats_format=linkstats_format),
        state=SimpleNamespace(forecast_year=2030, iteration=1),
        workspace=workspace,
    )

    assert outputs["linkstats"] == (
        tmp_path
        / "beam-output"
        / "test-region"
        / "year-2030-iteration-1"
        / ".pilates-consist-outputs"
        / "beam_run"
        / expected_filename
    )


@pytest.mark.parametrize(
    ("skim_format", "expected_key", "expected_suffix"),
    (
        ("zarr", None, None),
        ("omx", "raw_od_skims_2030_2", ".omx"),
    ),
)
def test_beam_run_output_paths_declare_only_configured_activitysim_skim_format(
    tmp_path: Path,
    skim_format: str,
    expected_key: str | None,
    expected_suffix: str | None,
) -> None:
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )

    outputs = _beam_run_native_output_paths(
        settings=_beam_settings(skim_format=skim_format),
        state=SimpleNamespace(forecast_year=2030, iteration=2),
        workspace=workspace,
    )

    skim_keys = {key for key in outputs if key.startswith("raw_od_skims")}
    if expected_key is None:
        assert skim_keys == set()
    else:
        assert skim_keys == {expected_key}
        assert outputs[expected_key].suffix == expected_suffix


def test_beam_run_declares_only_exact_region_year_iteration_output_set(
    tmp_path: Path,
) -> None:
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )

    assert beam_run.output_sets is None
    scalar_paths = beam_run.output_paths(
        settings=_beam_settings(),
        state=SimpleNamespace(forecast_year=2030, iteration=2),
        workspace=workspace,
        step_inputs=None,
    )
    expected_root = tmp_path / "beam-output" / "test-region" / "year-2030-iteration-2"
    assert all(
        Path(path).is_relative_to(expected_root) for path in scalar_paths.values()
    )
    assert not any(key.startswith("raw_od_skims_zarr_") for key in scalar_paths)


def test_native_beam_run_does_not_enqueue_declared_tree_members() -> None:
    assert "enqueue_archive_copy" not in inspect.getsource(beam_steps._native_beam_run)


def test_archive_paths_leaves_legacy_beam_input_uri_unrewritten() -> None:
    assert resolve_workspace_uri_path("beam_input://test-region/beam.conf") == (
        "beam_input://test-region/beam.conf"
    )


def test_beam_output_layout_cache_versions_reject_pre_migration_artifacts() -> None:
    options_kwargs = {
        "settings": SimpleNamespace(),
        "state": SimpleNamespace(),
        "workspace": SimpleNamespace(),
    }

    assert beam_preprocess.cache_options(**options_kwargs).cache_version == 3
    assert beam_run.cache_options(**options_kwargs).cache_version == 1


def test_native_beam_definitions_resolve_consist_contracts(
    tmp_path: Path, monkeypatch
) -> None:
    definitions = (
        beam_preprocess,
        beam_run,
        beam_postprocess,
        beam_full_skim,
    )

    mutable_data_dir = tmp_path / "beam-input"
    output_dir = tmp_path / "beam-output"
    mutable_data_dir.mkdir()
    output_dir.mkdir()
    workspace = SimpleNamespace(
        full_path=str(tmp_path),
        get_beam_mutable_data_dir=lambda: str(mutable_data_dir),
        get_beam_output_dir=lambda: str(output_dir),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )
    settings = SimpleNamespace(
        activitysim=None,
        beam=SimpleNamespace(
            config="beam.conf",
            full_skim=None,
            artifact_formats=BeamArtifactFormatsConfig(),
        ),
        run=SimpleNamespace(
            region="test-region",
            models=SimpleNamespace(land_use=None),
        ),
        write_skims_to_omx=False,
    )
    state = SimpleNamespace(
        year=2030, current_year=2030, iteration=2, current_inner_iter=2
    )
    monkeypatch.setenv("PILATES_DISABLE_BEAM_CONFIG_ADAPTER", "1")
    monkeypatch.setattr(
        "pilates.workflows.consist_metadata.build_step_consist_kwargs",
        lambda *_args, **_kwargs: {},
    )

    contracts = {
        definition.name: resolve_step_contract(
            definition.function,
            year=2030,
            iteration=2,
            phase="run",
            stage="traffic_assignment",
            runtime_kwargs={
                "settings": settings,
                "state": state,
                "workspace": workspace,
            },
        )
        for definition in definitions
    }

    assert set(contracts) == {
        "beam_preprocess",
        "beam_run",
        "beam_postprocess",
        "beam_full_skim",
    }
    assert {name: contract.model for name, contract in contracts.items()} == {
        name: name for name in contracts
    }
    assert {name: contract.name for name, contract in contracts.items()} == {
        "beam_preprocess": "beam_preprocess__y2030__i2__phase_run",
        "beam_run": "beam_run__y2030__i2__phase_run",
        "beam_postprocess": "beam_postprocess__y2030__i2__phase_run",
        "beam_full_skim": "beam_full_skim__y2030__i2__phase_run",
    }
    assert all(contract.input_binding == "paths" for contract in contracts.values())
    assert contracts["beam_preprocess"].output_paths
    assert contracts["beam_run"].output_paths
    assert contracts["beam_full_skim"].output_paths


def test_native_beam_artifact_inputs_match_callable_parameter_names() -> None:
    for definition in (beam_preprocess, beam_run, beam_full_skim):
        declared = definition.function.__consist_step__
        declared_artifact_inputs = set(declared.inputs or {})
        declared_artifact_inputs.update(declared.input_keys or ())
        declared_artifact_inputs.update(declared.optional_input_keys or ())

        assert declared_artifact_inputs <= set(
            inspect.signature(definition.function).parameters
        )


def test_native_beam_run_admits_final_linkstats_before_runner_for_linkstats_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "beam.conf"
    config.write_text("beam {}\n", encoding="utf-8")
    inputs = {}
    for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
        path = tmp_path / f"{key}.csv"
        path.write_text(f"{key}\n", encoding="utf-8")
        inputs[key] = path
    mutable_data_dir = tmp_path / "beam-input"
    mutable_data_dir.mkdir()
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(mutable_data_dir),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        archive_run_dir=str(tmp_path / "archive-run"),
    )
    context = SimpleNamespace(
        canonicalization=object(), log_meta=lambda **_kwargs: None
    )
    tracker = object()
    events: list[str] = []

    launch_config = BeamLaunchConfig(root=tmp_path, primary_config=config)

    def validate_linkstats(*, settings, workspace, run_context, config_root) -> object:
        assert workspace is not None
        assert config_root == launch_config.root
        assert run_context is context
        events.append("validate")
        return object()

    def admit_linkstats(
        *,
        tracker: object,
        metadata_logger: object,
        existing_admission_reports: dict[str, object],
        settings: object,
        launch_reference: object,
        report_dir: Path,
    ) -> None:
        assert tracker is active_tracker
        assert metadata_logger is context
        assert existing_admission_reports == {"other_input": {"outcome": "verified"}}
        assert launch_reference is not None
        assert report_dir == tmp_path / "archive-run"
        events.append("admit")

    def validate_r5(*, settings, workspace, run_context, config_root) -> None:
        assert workspace is not None
        assert config_root == launch_config.root
        assert run_context is context
        events.append("r5")

    class Runner:
        def __init__(self, name: str, state: object) -> None:
            assert name == "beam_run"

        def run(self, *_args, **_kwargs) -> object:
            events.append("runner")
            return BeamRunOutputs(
                beam_output_dir=tmp_path / "beam-output",
                raw_outputs={},
            )

    monkeypatch.setattr(
        beam_steps,
        "validate_staged_linkstats_reference",
        validate_linkstats,
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps,
        "preflight_staged_linkstats_admission",
        admit_linkstats,
        raising=False,
    )
    active_tracker = tracker
    monkeypatch.setattr(
        beam_steps,
        "cr",
        SimpleNamespace(
            current_tracker=lambda: active_tracker,
            current_run=lambda: SimpleNamespace(
                meta={"admission_reports": {"other_input": {"outcome": "verified"}}}
            ),
        ),
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps,
        "validate_r5_execution_reference",
        validate_r5,
        raising=False,
    )
    monkeypatch.setattr(beam_steps, "BeamRunner", Runner)
    monkeypatch.setattr(
        beam_steps, "_validate_native_outputs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        beam_steps, "_materialize_native_outputs", lambda **_kwargs: None
    )

    settings = _beam_settings()
    settings.beam.admission = SimpleNamespace(linkstats=SimpleNamespace(mode="warn"))

    beam_steps._native_beam_run(
        inputs[BEAM_PLANS_IN],
        inputs[BEAM_HOUSEHOLDS_IN],
        inputs[BEAM_PERSONS_IN],
        settings=settings,
        state=SimpleNamespace(
            year=2030,
            iteration=0,
        ),
        workspace=workspace,
        beam_launch_config=launch_config,
        _consist_ctx=context,
    )

    assert events == ["validate", "admit", "r5", "runner"]


def test_native_beam_run_blocks_runner_on_linkstats_admission_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "beam.conf"
    config.write_text("beam {}\n", encoding="utf-8")
    inputs = []
    for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
        path = tmp_path / f"{key}.csv"
        path.write_text(f"{key}\n", encoding="utf-8")
        inputs.append(path)
    workspace = SimpleNamespace(
        archive_run_dir=None,
        full_path=".",
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )

    def validate_linkstats(**_kwargs) -> object:
        return object()

    def reject_linkstats_admission(**_kwargs) -> None:
        from pilates.beam.admission import BeamInputAdmissionError

        raise BeamInputAdmissionError("mismatched")

    class Runner:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError("BeamRunner must not start after admission rejection")

    monkeypatch.setattr(
        beam_steps, "validate_staged_linkstats_reference", validate_linkstats
    )
    monkeypatch.setattr(
        beam_steps,
        "preflight_staged_linkstats_admission",
        reject_linkstats_admission,
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps,
        "cr",
        SimpleNamespace(
            current_tracker=lambda: object(),
            current_run=lambda: SimpleNamespace(meta={}),
        ),
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps, "validate_r5_execution_reference", lambda **_kwargs: None
    )
    monkeypatch.setattr(beam_steps, "BeamRunner", Runner)

    from pilates.beam.admission import BeamInputAdmissionError

    settings = _beam_settings()
    settings.beam.admission = SimpleNamespace(linkstats=SimpleNamespace(mode="strict"))

    with pytest.raises(BeamInputAdmissionError, match="mismatched"):
        beam_steps._native_beam_run(
            *inputs,
            settings=settings,
            state=SimpleNamespace(
                year=2030,
                iteration=0,
            ),
            workspace=workspace,
            beam_launch_config=BeamLaunchConfig(root=tmp_path, primary_config=config),
            _consist_ctx=SimpleNamespace(canonicalization=object()),
        )


def test_native_beam_run_skips_initial_linkstats_admission_on_subsequent_iterations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "beam.conf"
    config.write_text("beam {}\n", encoding="utf-8")
    inputs = {}
    for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
        path = tmp_path / f"{key}.csv"
        path.write_text(f"{key}\n", encoding="utf-8")
        inputs[key] = path
    mutable_data_dir = tmp_path / "beam-input"
    mutable_data_dir.mkdir()
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(mutable_data_dir),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        archive_run_dir=str(tmp_path / "archive-run"),
    )
    context = SimpleNamespace(
        canonicalization=object(), log_meta=lambda **_kwargs: None
    )
    events: list[str] = []

    launch_config = BeamLaunchConfig(root=tmp_path, primary_config=config)

    def validate_linkstats(*, settings, workspace, run_context, config_root) -> object:
        events.append("validate")
        return object()

    def admit_linkstats(**kwargs) -> None:
        events.append("admit")

    def validate_r5(*, settings, workspace, run_context, config_root) -> None:
        events.append("r5")

    class Runner:
        def __init__(self, name: str, state: object) -> None:
            pass

        def run(self, *_args, **_kwargs) -> object:
            events.append("runner")
            return BeamRunOutputs(
                beam_output_dir=tmp_path / "beam-output",
                raw_outputs={},
            )

    monkeypatch.setattr(
        beam_steps,
        "validate_staged_linkstats_reference",
        validate_linkstats,
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps,
        "preflight_staged_linkstats_admission",
        admit_linkstats,
        raising=False,
    )
    monkeypatch.setattr(
        beam_steps,
        "validate_r5_execution_reference",
        validate_r5,
        raising=False,
    )
    monkeypatch.setattr(beam_steps, "BeamRunner", Runner)
    monkeypatch.setattr(
        beam_steps, "_validate_native_outputs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        beam_steps, "_materialize_native_outputs", lambda **_kwargs: None
    )

    settings = _beam_settings()
    settings.beam.admission = SimpleNamespace(linkstats=SimpleNamespace(mode="strict"))

    beam_steps._native_beam_run(
        inputs[BEAM_PLANS_IN],
        inputs[BEAM_HOUSEHOLDS_IN],
        inputs[BEAM_PERSONS_IN],
        settings=settings,
        state=SimpleNamespace(
            year=2030,
            iteration=1,
        ),
        workspace=workspace,
        beam_launch_config=launch_config,
        _consist_ctx=context,
    )

    # Note that 'admit' is absent because iteration=1 is a handoff, not bootstrap
    assert events == ["validate", "r5", "runner"]


def test_beam_full_skim_resolver_keeps_ordinary_binding_for_workspace_runner(
    tmp_path: Path,
) -> None:
    tracker = Tracker(
        run_dir=tmp_path / "consist-runs",
        db_path=str(tmp_path / "provenance.duckdb"),
    )
    values = {}
    with tracker.start_run("seed", "test"):
        for key in (
            BEAM_PLANS_IN,
            BEAM_HOUSEHOLDS_IN,
            BEAM_PERSONS_IN,
            "linkstats_warmstart",
        ):
            source = tmp_path / f"{key}.csv"
            source.write_text(f"{key}\n", encoding="utf-8")
            values[key] = tracker.log_artifact(source, key=key, direction="input")

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return values.get(key, default)

    settings = object()
    state = SimpleNamespace()
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input")
    )
    resolved = beam_full_skim.resolve_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=SimState(
            network=NetworkState(linkstats_warmstart=values["linkstats_warmstart"]),
            extras={
                key: values[key]
                for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN)
            },
        ),
    )

    assert isinstance(resolved, StepCallInputs)
    assert dict(resolved.inputs) == values
    assert set(resolved.logical_destinations) == set(values)


def test_beam_preprocess_binds_activitysim_outputs_without_duplicate_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    activitysim_outputs = {
        "beam_plans_asim_out": tmp_path / "beam_plans.parquet",
        "households_asim_out": tmp_path / "households.parquet",
        "persons_asim_out": tmp_path / "persons.parquet",
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return activitysim_outputs.get(key, default)

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
    )
    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    from pilates.workflows.sim_state import DemandState

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2030),
        workspace=workspace,
        sim_state=SimState(
            demand=DemandState(
                plans=activitysim_outputs["beam_plans_asim_out"],
                households=activitysim_outputs["households_asim_out"],
                persons=activitysim_outputs["persons_asim_out"],
            )
        ),
    )

    inputs = resolved.inputs
    assert inputs[BEAM_PLANS_IN] is activitysim_outputs["beam_plans_asim_out"]
    assert inputs[BEAM_HOUSEHOLDS_IN] is activitysim_outputs["households_asim_out"]
    assert inputs[BEAM_PERSONS_IN] is activitysim_outputs["persons_asim_out"]
    assert set(inputs) == {
        BEAM_PLANS_IN,
        BEAM_HOUSEHOLDS_IN,
        BEAM_PERSONS_IN,
    }


def test_beam_preprocess_ignores_beam_plans_out_in_start_year_iteration_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    activitysim_outputs = {
        "beam_plans_asim_out": tmp_path / "beam_plans.parquet",
        "households_asim_out": tmp_path / "households.parquet",
        "persons_asim_out": tmp_path / "persons.parquet",
        "beam_plans_out": tmp_path / "nonexistent_prior_plans.csv.gz",
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return activitysim_outputs.get(key, default)

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            start_year=2017,
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(
            config="beam.conf", scenario_folder="", discard_plans_every_year=False
        ),
    )
    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    from pilates.workflows.sim_state import DemandState

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2017, start_year=2017, current_inner_iter=0),
        workspace=workspace,
        sim_state=SimState(
            demand=DemandState(
                plans=activitysim_outputs["beam_plans_asim_out"],
                households=activitysim_outputs["households_asim_out"],
                persons=activitysim_outputs["persons_asim_out"],
            ),
            network=NetworkState(plans=activitysim_outputs["beam_plans_out"]),
        ),
    )

    inputs = resolved.inputs
    assert BEAM_PLANS_OUT not in inputs
    assert BEAM_PLANS_IN in inputs


def test_beam_preprocess_binds_beam_plans_out_in_iteration_1_when_file_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    existing_plans = tmp_path / "prior_plans.csv.gz"
    existing_plans.write_text("dummy plans content\n", encoding="utf-8")
    activitysim_outputs = {
        "beam_plans_asim_out": tmp_path / "beam_plans.parquet",
        "households_asim_out": tmp_path / "households.parquet",
        "persons_asim_out": tmp_path / "persons.parquet",
        "beam_plans_out": existing_plans,
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return activitysim_outputs.get(key, default)

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            start_year=2017,
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
    )
    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    from pilates.workflows.sim_state import DemandState

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2017, start_year=2017, current_inner_iter=1),
        workspace=workspace,
        sim_state=SimState(
            demand=DemandState(
                plans=activitysim_outputs["beam_plans_asim_out"],
                households=activitysim_outputs["households_asim_out"],
                persons=activitysim_outputs["persons_asim_out"],
            ),
            network=NetworkState(plans=existing_plans),
        ),
    )

    inputs = resolved.inputs
    assert BEAM_PLANS_OUT in inputs
    assert inputs[BEAM_PLANS_OUT] == existing_plans


def test_beam_preprocess_omits_pruned_beam_plans_out_in_iteration_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    activitysim_outputs = {
        "beam_plans_asim_out": tmp_path / "beam_plans.parquet",
        "households_asim_out": tmp_path / "households.parquet",
        "persons_asim_out": tmp_path / "persons.parquet",
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return activitysim_outputs.get(key, default)

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            start_year=2017,
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
    )
    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    from pilates.workflows.sim_state import DemandState

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2017, start_year=2017, current_inner_iter=1),
        workspace=workspace,
        sim_state=SimState(
            demand=DemandState(
                plans=activitysim_outputs["beam_plans_asim_out"],
                households=activitysim_outputs["households_asim_out"],
                persons=activitysim_outputs["persons_asim_out"],
            )
        ),
    )

    inputs = resolved.inputs
    assert BEAM_PLANS_OUT not in inputs
    assert BEAM_PLANS_OUT not in resolved.logical_destinations


def test_beam_preprocess_preserves_atlas_vehicles_producer_basename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    inputs = {
        "beam_plans_asim_out": tmp_path / "beam_plans.parquet",
        "households_asim_out": tmp_path / "households.parquet",
        "persons_asim_out": tmp_path / "persons.parquet",
        ATLAS_VEHICLES2_OUTPUT: tmp_path / "vehicles2_2019.csv",
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return inputs.get(key, default)

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    from pilates.workflows.sim_state import DemandState

    resolved = _resolve_beam_preprocess_inputs(
        settings=SimpleNamespace(
            run=SimpleNamespace(
                region="test-region",
                models=SimpleNamespace(
                    traffic_assignment=None, travel=None, vehicle_ownership="atlas"
                ),
            ),
            beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
        ),
        state=SimpleNamespace(year=2017, forecast_year=2019, current_inner_iter=0),
        workspace=workspace,
        sim_state=SimState(
            atlas=AtlasState(hh_cars=inputs[ATLAS_VEHICLES2_OUTPUT]),
            demand=DemandState(
                plans=inputs["beam_plans_asim_out"],
                households=inputs["households_asim_out"],
                persons=inputs["persons_asim_out"],
            ),
        ),
    )

    assert resolved.logical_destinations[ATLAS_VEHICLES2_OUTPUT] == (
        tmp_path / "beam-input" / ".consist-inputs" / "vehicles2_2019.csv"
    )
    assert resolved.logical_destinations[BEAM_PLANS_IN] == (
        tmp_path / "beam-input" / ".consist-inputs" / "plans_beam_in.parquet"
    )


def test_beam_preprocess_rejects_unqualified_atlas_vehicles_basename(
    tmp_path: Path,
) -> None:
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )

    with pytest.raises(ValueError, match="year-qualified ATLAS vehicles2"):
        beam_steps._input_destination(
            workspace=workspace,
            key=ATLAS_VEHICLES2_OUTPUT,
            source=tmp_path / "atlas_vehicles2_output.csv",
        )


def test_beam_preprocess_requires_atlas_vehicles_when_vehicle_ownership_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "beam.conf"
    config_path.write_text("beam {}\n", encoding="utf-8")
    inputs = {
        BEAM_PLANS_IN: tmp_path / "plans.parquet",
        BEAM_HOUSEHOLDS_IN: tmp_path / "households.parquet",
        BEAM_PERSONS_IN: tmp_path / "persons.parquet",
    }

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return inputs.get(key, default)

    monkeypatch.setattr(
        beam_steps,
        "_require_primary_beam_config",
        lambda _settings, _workspace: config_path,
    )

    resolved = _resolve_beam_preprocess_inputs(
        settings=SimpleNamespace(
            run=SimpleNamespace(
                region="test-region",
                models=SimpleNamespace(
                    traffic_assignment=None, travel=None, vehicle_ownership="atlas"
                ),
            ),
            beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
        ),
        state=SimpleNamespace(year=2030, current_inner_iter=0),
        workspace=SimpleNamespace(
            get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        ),
        sim_state=SimState(
            extras={
                BEAM_PLANS_IN: inputs[BEAM_PLANS_IN],
                BEAM_HOUSEHOLDS_IN: inputs[BEAM_HOUSEHOLDS_IN],
                BEAM_PERSONS_IN: inputs[BEAM_PERSONS_IN],
            }
        ),
    )

    with pytest.raises(RuntimeError, match="atlas_vehicles2_output"):
        resolved.require_complete("beam_preprocess")


@pytest.mark.parametrize(
    ("include_warmstart", "include_atlas_vehicles"),
    (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ),
)
def test_beam_preprocess_uses_resolver_owned_context_after_workspace_is_poisoned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_warmstart: bool,
    include_atlas_vehicles: bool,
) -> None:
    """Execution uses the frozen resolver context across optional input surfaces."""

    inputs = {
        BEAM_PLANS_IN: tmp_path / "plans.parquet",
        BEAM_HOUSEHOLDS_IN: tmp_path / "households.parquet",
        BEAM_PERSONS_IN: tmp_path / "persons.parquet",
    }
    if include_warmstart:
        inputs[LINKSTATS_WARMSTART] = tmp_path / "linkstats.parquet"
    if include_atlas_vehicles:
        inputs[ATLAS_VEHICLES2_OUTPUT] = tmp_path / "vehicles2_2030.csv"
    for path in inputs.values():
        path.write_text(path.name, encoding="utf-8")

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return inputs.get(key, default)

    resolved_mutable_root = tmp_path / "resolved-beam-input"
    (resolved_mutable_root / "test-region").mkdir(parents=True)
    primary_config = resolved_mutable_root / "test-region" / "beam.conf"
    primary_config.write_text("beam {}\n", encoding="utf-8")
    active_mutable_root = resolved_mutable_root
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(active_mutable_root),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(config="beam.conf", scenario_folder=""),
        activitysim=SimpleNamespace(file_format="parquet"),
    )
    observed_context: dict[str, object] = {}

    def _capture_preprocess(*_args, **kwargs):
        observed_context.update(kwargs["beam_preprocess_context"])
        return SimpleNamespace(prepared_inputs={})

    monkeypatch.setattr(BeamPreprocessor, "preprocess", _capture_preprocess)
    monkeypatch.setattr(
        beam_steps, "_validate_native_outputs", lambda *_args, **_kwargs: None
    )

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2030, current_inner_iter=0),
        workspace=workspace,
        sim_state=SimState(
            atlas=AtlasState(hh_cars=inputs.get(ATLAS_VEHICLES2_OUTPUT)),
            network=NetworkState(linkstats_warmstart=inputs.get(LINKSTATS_WARMSTART)),
            extras={
                BEAM_PLANS_IN: inputs[BEAM_PLANS_IN],
                BEAM_HOUSEHOLDS_IN: inputs[BEAM_HOUSEHOLDS_IN],
                BEAM_PERSONS_IN: inputs[BEAM_PERSONS_IN],
            },
        ),
    )
    resolved.require_complete("beam_preprocess")
    assert (
        resolved.metadata["beam_preprocess_context"]["primary_config"] == primary_config
    )
    execution_options = beam_preprocess.execution_options(
        settings=settings,
        state=SimpleNamespace(),
        workspace=workspace,
        step_inputs=resolved,
    )
    assert execution_options.runtime_kwargs["beam_preprocess_context"] == dict(
        resolved.metadata["beam_preprocess_context"]
    )

    active_mutable_root = tmp_path / "poisoned-beam-input"
    _native_beam_preprocess(
        **dict(resolved.inputs),
        settings=settings,
        state=SimpleNamespace(full_settings=settings),
        workspace=workspace,
        _consist_ctx=object(),
        beam_preprocess_context=execution_options.runtime_kwargs[
            "beam_preprocess_context"
        ],
    )
    assert observed_context["primary_config"] == primary_config
    assert observed_context["exchange_scenario_folder"] == (
        resolved_mutable_root / "test-region"
    )


def test_beam_preprocess_resolver_does_not_close_canonical_zone_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid resolver-selected zone source fails before preprocessing."""

    poisoned_zone_source = tmp_path / "poisoned-zones.geojson"
    mutable_root = tmp_path / "beam-input"
    config_path = mutable_root / "test-region" / "beam.conf"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("beam {}\n", encoding="utf-8")
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(
            config="beam.conf",
            scenario_folder="",
            skim_zone_geoid_col="TAZ",
        ),
        shared=SimpleNamespace(
            geography=SimpleNamespace(
                zones=SimpleNamespace(
                    source_file=str(poisoned_zone_source),
                    canonical_id_col="zone_id",
                    activitysim_index_col="TAZ",
                )
            )
        ),
        vehicle_ownership_model_enabled=False,
    )
    inputs = {
        BEAM_PLANS_IN: tmp_path / "plans.parquet",
        BEAM_HOUSEHOLDS_IN: tmp_path / "households.parquet",
        BEAM_PERSONS_IN: tmp_path / "persons.parquet",
    }
    for path in inputs.values():
        path.write_text(path.name, encoding="utf-8")

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return inputs.get(key, default)

    with pytest.raises(FileNotFoundError, match="poisoned-zones.geojson"):
        _resolve_beam_preprocess_inputs(
            settings=settings,
            state=SimpleNamespace(year=2030, current_inner_iter=0),
            workspace=SimpleNamespace(
                get_beam_mutable_data_dir=lambda: str(mutable_root)
            ),
            sim_state=SimState(
                extras={
                    BEAM_PLANS_IN: inputs[BEAM_PLANS_IN],
                    BEAM_HOUSEHOLDS_IN: inputs[BEAM_HOUSEHOLDS_IN],
                    BEAM_PERSONS_IN: inputs[BEAM_PERSONS_IN],
                }
            ),
        )


def test_beam_preprocess_resolver_does_not_close_exchange_config_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preprocessing uses the resolver-selected exchange path without rediscovery."""

    mutable_root = tmp_path / "beam-input"
    config_path = mutable_root / "test-region" / "beam.conf"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        'beam.exchange.scenario.folder = ${beam.inputDirectory}"/resolved-exchange"\n',
        encoding="utf-8",
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="test-region",
            models=SimpleNamespace(traffic_assignment=None, travel=None),
        ),
        beam=SimpleNamespace(
            config="beam.conf",
            scenario_folder="fallback-exchange",
        ),
        shared=SimpleNamespace(geography=SimpleNamespace(zones=None)),
        vehicle_ownership_model_enabled=False,
    )
    state = SimpleNamespace(
        full_settings=settings,
        current_inner_iter=0,
        set_sub_stage_progress=lambda _progress: None,
    )
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(mutable_root),
    )
    inputs = {
        BEAM_PLANS_IN: tmp_path / "plans.parquet",
        BEAM_HOUSEHOLDS_IN: tmp_path / "households.parquet",
        BEAM_PERSONS_IN: tmp_path / "persons.parquet",
    }
    for path in inputs.values():
        path.write_text(path.name, encoding="utf-8")

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return inputs.get(key, default)

    resolved = _resolve_beam_preprocess_inputs(
        settings=settings,
        state=SimpleNamespace(year=2030, current_inner_iter=0),
        workspace=workspace,
        sim_state=SimState(
            extras={
                BEAM_PLANS_IN: inputs[BEAM_PLANS_IN],
                BEAM_HOUSEHOLDS_IN: inputs[BEAM_HOUSEHOLDS_IN],
                BEAM_PERSONS_IN: inputs[BEAM_PERSONS_IN],
            }
        ),
    )
    context = resolved.metadata["beam_preprocess_context"]
    observed_exchange_path: list[str] = []
    preprocessor = BeamPreprocessor("beam_preprocess", state)
    monkeypatch.setattr(
        preprocessor,
        "_preprocess",
        lambda _workspace, _records: (
            observed_exchange_path.append(
                preprocessor._resolve_beam_exchange_scenario_folder(_workspace)
            )
            or BeamPreprocessOutputs(beam_mutable_data_dir=mutable_root)
        ),
    )
    monkeypatch.setattr(
        beam_exchange,
        "resolve_beam_exchange_scenario_folder",
        lambda *_args, **_kwargs: pytest.fail(
            "preprocess must not rediscover the exchange scenario folder"
        ),
    )

    preprocessor.preprocess(
        workspace,
        beam_preprocess_inputs=inputs,
        beam_preprocess_context=context,
    )

    assert observed_exchange_path == [
        str(mutable_root / "test-region" / "resolved-exchange")
    ]


def test_beam_postprocess_resolver_stages_dynamic_closure_at_exact_destinations(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "source-events.parquet"
    _write_event_types(events_path, ["Event A", "PathTraversal"])

    class Coupler:
        def __init__(self) -> None:
            self.values = {
                "events_parquet_2030_2": events_path,
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
                ZARR_SKIMS: tmp_path / "source-skims.zarr",
            }

        def get(self, key: str, default: object = None) -> object:
            return self.values.get(key, default)

        def keys(self):
            return self.values.keys()

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )
    state = SimpleNamespace(year=2030, iteration=2)
    resolved = beam_postprocess.resolve_inputs(
        settings=SimpleNamespace(activitysim=object()),
        state=state,
        workspace=workspace,
        sim_state=SimState(
            network=NetworkState(skims_zarr=tmp_path / "source-skims.zarr"),
            extras={
                "events_parquet_2030_2": events_path,
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
            },
        ),
    )
    options = beam_postprocess.execution_options(
        settings=object(),
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )

    assert set(resolved.inputs) == {
        "events_parquet_2030_2",
        "raw_od_skims_2030_2",
        ZARR_SKIMS,
    }
    assert options.input_materialization == "requested"
    assert options.input_paths == resolved.logical_destinations
    assert options.runtime_kwargs["beam_run_dynamic_paths"] == {
        "events_parquet_2030_2": resolved.logical_destinations["events_parquet_2030_2"],
        "raw_od_skims_2030_2": resolved.logical_destinations["raw_od_skims_2030_2"],
    }
    assert (
        resolved.metadata["beam_postprocess_dynamic_paths"]
        == (options.runtime_kwargs["beam_run_dynamic_paths"])
    )
    assert resolved.logical_destinations["events_parquet_2030_2"] == (
        tmp_path
        / "beam-output"
        / ".pilates-consist-inputs"
        / "events_parquet_2030_2.parquet"
    )
    assert resolved.logical_destinations["raw_od_skims_2030_2"] == (
        tmp_path / "beam-output" / ".pilates-consist-inputs" / "raw_od_skims_2030_2.omx"
    )
    assert resolved.logical_destinations[ZARR_SKIMS] == (
        tmp_path / "beam-output" / ".pilates-consist-inputs" / "zarr_skims_2030_2.zarr"
    )
    assert resolved.metadata["beam_postprocess_output_paths"] == {
        "events_parquet_2030_2_type_Event_A": (
            tmp_path
            / "beam-output"
            / ".pilates-consist-outputs"
            / "beam_postprocess"
            / "events_parquet_2030_2_type_Event_A.parquet"
        ),
        "events_parquet_2030_2_type_PathTraversal": (
            tmp_path
            / "beam-output"
            / ".pilates-consist-outputs"
            / "beam_postprocess"
            / "events_parquet_2030_2_type_PathTraversal.parquet"
        ),
        "path_traversal_links_2030_2": (
            tmp_path
            / "beam-output"
            / ".pilates-consist-outputs"
            / "beam_postprocess"
            / "path_traversal_links_2030_2.parquet"
        ),
    }


def test_beam_postprocess_dynamic_keys_exclude_prior_iteration_zarr() -> None:
    keys = (
        "events_parquet_2018_1",
        "raw_od_skims_zarr_2018_0",
        "raw_od_skims_zarr_2018_1",
    )

    assert beam_steps._postprocess_dynamic_keys(
        storage_keys=keys,
        year=2018,
        iteration=1,
    ) == (
        "events_parquet_2018_1",
        "raw_od_skims_zarr_2018_1",
    )


def test_beam_postprocess_resolver_uses_completed_beam_outputs_over_coupler_history(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.parquet"
    _write_event_types(events_path, ["PathTraversal"])
    prior_skims = tmp_path / "prior.zarr"
    current_skims = tmp_path / "current.zarr"
    prior_skims.mkdir()
    current_skims.mkdir()

    class Coupler:
        def __init__(self) -> None:
            self.values = {
                "events_parquet_2018_0": tmp_path / "prior-events.parquet",
                "raw_od_skims_zarr_2018_0": prior_skims,
                ZARR_SKIMS: tmp_path / "asim-skims.zarr",
            }

        def get(self, key: str, default: object = None) -> object:
            return self.values.get(key, default)

        def keys(self):
            return self.values.keys()

    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )
    resolved = beam_steps._resolve_beam_postprocess_inputs(
        settings=SimpleNamespace(activitysim=object()),
        state=SimpleNamespace(year=2018, iteration=1),
        workspace=workspace,
        sim_state=SimState(
            network=NetworkState(skims_zarr=tmp_path / "asim-skims.zarr"),
            extras={
                "events_parquet_2018_0": tmp_path / "prior-events.parquet",
                "raw_od_skims_zarr_2018_0": prior_skims,
            },
        ),
        beam_run_outputs={
            "events_parquet_2018_1": events_path,
            "raw_od_skims_zarr_2018_1": current_skims,
        },
    )

    assert set(resolved.inputs) == {
        "events_parquet_2018_1",
        "raw_od_skims_zarr_2018_1",
        ZARR_SKIMS,
    }


def test_beam_postprocess_projector_has_fresh_hit_parity_for_closed_split_outputs(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "source-events.parquet"
    _write_event_types(events_path, ["Event A", "PathTraversal"])
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )
    settings = SimpleNamespace(
        activitysim=None,
        run=SimpleNamespace(models=SimpleNamespace(land_use=None)),
        write_skims_to_omx=False,
    )
    state = SimpleNamespace(year=2030, iteration=2)

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            if key == "events_parquet_2030_2":
                return events_path
            if key == "raw_od_skims_2030_2":
                return tmp_path / "source-skims.omx"
            return default

        def keys(self):
            return ("events_parquet_2030_2", "raw_od_skims_2030_2")

    resolved = beam_postprocess.resolve_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=SimState(
            extras={
                "events_parquet_2030_2": events_path,
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
            }
        ),
    )
    declared = beam_postprocess.output_paths(
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )
    dynamic_paths = resolved.metadata["beam_postprocess_output_paths"]
    assert set(dynamic_paths).issubset(declared)
    for path in dynamic_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")

    fresh = beam_postprocess.project_outputs(
        {
            key: SimpleNamespace(container_uri=str(path))
            for key, path in dynamic_paths.items()
        },
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )
    hit = beam_postprocess.project_outputs(
        {
            key: SimpleNamespace(container_uri=f"archive://prior/{path.name}")
            for key, path in dynamic_paths.items()
        },
        settings=settings,
        state=state,
        workspace=workspace,
        step_inputs=resolved,
    )

    assert (
        fresh.split_events
        == hit.split_events
        == {
            key: path
            for key, path in dynamic_paths.items()
            if key.startswith("events_parquet_")
        }
    )
    assert (
        fresh.split_event_links
        == hit.split_event_links
        == {
            key: path
            for key, path in dynamic_paths.items()
            if key.startswith("path_traversal_links_")
        }
    )


def test_beam_postprocess_resolver_refuses_uninspectable_selected_events(
    tmp_path: Path,
) -> None:
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return {
                "events_parquet_2030_2": tmp_path / "not-present.parquet",
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
            }.get(key, default)

        def keys(self):
            return ("events_parquet_2030_2", "raw_od_skims_2030_2")

    with pytest.raises(
        RuntimeError,
        match="cannot inspect selected events input 'events_parquet_2030_2'",
    ):
        beam_postprocess.resolve_inputs(
            settings=SimpleNamespace(activitysim=None),
            state=SimpleNamespace(year=2030, iteration=2),
            workspace=workspace,
            sim_state=SimState(
                extras={
                    "events_parquet_2030_2": tmp_path / "not-present.parquet",
                    "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
                }
            ),
        )


def test_beam_postprocess_resolver_rejects_sanitized_event_key_collision(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "source-events.parquet"
    _write_event_types(events_path, ["Event A", "Event-A"])
    workspace = SimpleNamespace(
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
        get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
    )

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            return {
                "events_parquet_2030_2": events_path,
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
            }.get(key, default)

        def keys(self):
            return ("events_parquet_2030_2", "raw_od_skims_2030_2")

    with pytest.raises(
        RuntimeError, match="do not map to injective semantic output keys"
    ):
        beam_postprocess.resolve_inputs(
            settings=SimpleNamespace(activitysim=None),
            state=SimpleNamespace(year=2030, iteration=2),
            workspace=workspace,
            sim_state=SimState(
                extras={
                    "events_parquet_2030_2": events_path,
                    "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
                }
            ),
        )


def test_native_beam_postprocess_promotes_every_closed_typed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pilates.beam.outputs import BeamPostprocessOutputs

    source_events = tmp_path / "source-events.parquet"
    source_links = tmp_path / "source-links.parquet"
    zarr_skims = tmp_path / "asim-output" / "cache" / "skims.zarr"
    source_events.write_text("events", encoding="utf-8")
    source_links.write_text("links", encoding="utf-8")
    (zarr_skims / ".zgroup").parent.mkdir(parents=True)
    (zarr_skims / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    output_paths = {
        "events_parquet_2030_2_type_PathTraversal": (
            tmp_path
            / "beam-output"
            / ".pilates-consist-outputs"
            / "beam_postprocess"
            / "events_parquet_2030_2_type_PathTraversal.parquet"
        ),
        "path_traversal_links_2030_2": (
            tmp_path
            / "beam-output"
            / ".pilates-consist-outputs"
            / "beam_postprocess"
            / "path_traversal_links_2030_2.parquet"
        ),
    }

    class FakePostprocessor:
        def __init__(self, *_args: object) -> None:
            pass

        def postprocess(
            self, *_args: object, **_kwargs: object
        ) -> BeamPostprocessOutputs:
            return BeamPostprocessOutputs(
                zarr_skims=zarr_skims,
                split_events={
                    "events_parquet_2030_2_type_PathTraversal": source_events
                },
                split_event_links={"path_traversal_links_2030_2": source_links},
            )

    monkeypatch.setattr(
        "pilates.beam.postprocessor.BeamPostprocessor", FakePostprocessor
    )
    settings = SimpleNamespace(
        activitysim=None,
        run=SimpleNamespace(models=SimpleNamespace(land_use=None)),
        write_skims_to_omx=False,
    )
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )

    _native_beam_postprocess(
        beam_run_dynamic_paths={},
        beam_postprocess_output_paths=output_paths,
        settings=settings,
        state=SimpleNamespace(year=2030, iteration=2),
        workspace=workspace,
        _consist_ctx=object(),
    )

    assert {
        key: path.read_text(encoding="utf-8") for key, path in output_paths.items()
    } == {
        "events_parquet_2030_2_type_PathTraversal": "events",
        "path_traversal_links_2030_2": "links",
    }


def test_beam_preprocess_projector_is_pure_and_validates_persisted_outputs(
    tmp_path: Path,
) -> None:
    mutable_data_dir = tmp_path / "beam-input"
    mutable_data_dir.mkdir()
    workspace = SimpleNamespace(get_beam_mutable_data_dir=lambda: str(mutable_data_dir))
    declared = beam_preprocess.outputs(
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=None,
    )
    paths = {
        key: declared[key]
        for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN)
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")

    projected = beam_preprocess.project_outputs(
        {
            key: SimpleNamespace(
                container_uri=f"archive://historical/{path.name}",
                path=tmp_path / "historical" / path.name,
            )
            for key, path in paths.items()
        },
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )

    assert projected.prepared_inputs == paths


def test_beam_preprocess_projector_has_fresh_hit_path_parity(
    tmp_path: Path,
) -> None:
    mutable_data_dir = tmp_path / "beam-input"
    mutable_data_dir.mkdir()
    workspace = SimpleNamespace(get_beam_mutable_data_dir=lambda: str(mutable_data_dir))
    declared = beam_preprocess.outputs(
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=None,
    )
    paths = {
        key: declared[key]
        for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN)
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")

    fresh = beam_preprocess.project_outputs(
        {key: SimpleNamespace(container_uri=str(path)) for key, path in paths.items()},
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )
    hit = beam_preprocess.project_outputs(
        {
            key: SimpleNamespace(container_uri=f"archive://prior/{path.name}")
            for key, path in paths.items()
        },
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )

    assert fresh.prepared_inputs == hit.prepared_inputs == paths


def test_beam_run_declares_closed_individually_keyed_handoff_outputs(
    tmp_path: Path,
) -> None:
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output")
    )
    paths = beam_run.output_paths(
        settings=_beam_settings(),
        state=SimpleNamespace(year=2030, iteration=2),
        workspace=workspace,
        step_inputs=None,
    )

    assert "beam_output_dir" not in paths
    assert set(paths) == {
        "linkstats",
        "beam_plans_out",
        "events_parquet_2030_2",
    }
    assert len(set(paths.values())) == len(paths)
    assert all(
        ".pilates-consist-outputs/beam_run" in str(path) for path in paths.values()
    )


def test_native_beam_run_logs_raw_zarr_directly_without_materializing_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "beam.conf"
    config.write_text("beam {}\n", encoding="utf-8")
    inputs = {}
    for key in (BEAM_PLANS_IN, BEAM_HOUSEHOLDS_IN, BEAM_PERSONS_IN):
        path = tmp_path / f"{key}.csv"
        path.write_text(f"{key}\n", encoding="utf-8")
        inputs[key] = path
    raw_zarr = tmp_path / "beam-output" / "ITERS" / "it.1" / "1.skims.zarr"
    (raw_zarr / ".zgroup").parent.mkdir(parents=True)
    (raw_zarr / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    workspace = SimpleNamespace(
        archive_run_dir=None,
        full_path=".",
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )
    logged: list[tuple[Path, str, str]] = []
    materialized: dict[str, object] = {}

    class Runner:
        def __init__(self, *_args: object) -> None:
            pass

        def run(self, *_args: object, **_kwargs: object) -> BeamRunOutputs:
            return BeamRunOutputs(
                beam_output_dir=Path(workspace.get_beam_output_dir()),
                raw_outputs={"raw_od_skims_zarr_2030_2": raw_zarr},
            )

    context = SimpleNamespace(
        canonicalization=object(),
        log_output=lambda path, key, artifact_kind: logged.append(
            (Path(path), key, artifact_kind)
        ),
    )
    monkeypatch.setattr(beam_steps, "BeamRunner", Runner)
    monkeypatch.setattr(
        beam_steps, "validate_staged_linkstats_reference", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        beam_steps, "validate_r5_execution_reference", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        beam_steps, "_validate_native_outputs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        beam_steps,
        "_materialize_native_outputs",
        lambda **kwargs: materialized.update(kwargs),
    )

    _native_beam_run(
        inputs[BEAM_PLANS_IN],
        inputs[BEAM_HOUSEHOLDS_IN],
        inputs[BEAM_PERSONS_IN],
        settings=_beam_settings(),
        state=SimpleNamespace(year=2030, iteration=2),
        workspace=workspace,
        beam_launch_config=BeamLaunchConfig(root=tmp_path, primary_config=config),
        _consist_ctx=context,
    )

    assert logged == [(raw_zarr, "raw_od_skims_zarr_2030_2", "directory")]
    assert "raw_od_skims_zarr_2030_2" not in materialized["source_paths"]
    assert "raw_od_skims_zarr_2030_2" not in materialized["declared_outputs"]


def test_project_beam_run_outputs_uses_direct_logged_zarr_path(tmp_path: Path) -> None:
    workspace = SimpleNamespace(
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )
    zarr = tmp_path / "beam-output" / "ITERS" / "it.1" / "1.skims.zarr"
    (zarr / ".zgroup").parent.mkdir(parents=True)
    (zarr / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")

    projected = _project_beam_run_outputs(
        {
            "raw_od_skims_zarr_2030_2": Artifact(
                key="raw_od_skims_zarr_2030_2",
                uri=str(zarr),
                driver="zarr",
                _abs_path=zarr,
            )
        },
        settings=_beam_settings(),
        state=SimpleNamespace(year=2030, iteration=2),
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )

    assert projected.raw_outputs == {"raw_od_skims_zarr_2030_2": zarr}


def test_beam_postprocess_dynamic_closure_excludes_non_numeric_suffixes(
    tmp_path: Path,
) -> None:
    selected_events = tmp_path / "source-events_parquet_2030_2.parquet"
    _write_event_types(selected_events, ["PathTraversal"])

    class Coupler:
        def get(self, key: str, default: object = None) -> object:
            if key == "events_parquet_2030_2":
                return selected_events
            return tmp_path / f"source-{key}"

        def keys(self):
            return (
                "events_parquet_2030_2",
                "events_parquet_2030_2_retry",
                "raw_od_skims_2030_2",
            )

    resolved = beam_postprocess.resolve_inputs(
        settings=SimpleNamespace(activitysim=None),
        state=SimpleNamespace(year=2030, iteration=2),
        workspace=SimpleNamespace(
            get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
            get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
            get_asim_output_dir=lambda: str(tmp_path / "asim-output"),
        ),
        sim_state=SimState(
            extras={
                "events_parquet_2030_2": selected_events,
                "events_parquet_2030_2_retry": tmp_path / "retry-events.parquet",
                "raw_od_skims_2030_2": tmp_path / "source-skims.omx",
            }
        ),
    )
    closure = resolved.metadata["beam_postprocess_dynamic_paths"]

    assert set(closure) == {
        "events_parquet_2030_2",
        "raw_od_skims_2030_2",
    }
    assert len(set(closure.values())) == len(closure)
    assert all(key in str(path) for key, path in closure.items())


def test_beam_preprocess_projector_rejects_stale_mount_when_current_destination_missing(
    tmp_path: Path,
) -> None:
    source_mount = tmp_path / "source-mount" / "plans.csv"
    source_mount.parent.mkdir()
    source_mount.write_text("historical plans", encoding="utf-8")
    current_dir = tmp_path / "current"
    current_households = current_dir / "households.csv"
    current_persons = current_dir / "persons.csv"
    current_dir.mkdir()
    (tmp_path / "beam-input").mkdir()
    current_households.write_text("current households", encoding="utf-8")
    current_persons.write_text("current persons", encoding="utf-8")

    workspace = SimpleNamespace(
        full_path=str(tmp_path),
        get_beam_mutable_data_dir=lambda: str(tmp_path / "beam-input"),
    )
    outputs = {
        BEAM_PLANS_IN: SimpleNamespace(
            container_uri="workspace://current/plans.csv",
            path=source_mount,
        ),
        BEAM_HOUSEHOLDS_IN: SimpleNamespace(
            container_uri="workspace://current/households.csv",
            path=current_households,
        ),
        BEAM_PERSONS_IN: SimpleNamespace(
            container_uri="workspace://current/persons.csv",
            path=current_persons,
        ),
    }

    projected = beam_preprocess.project_outputs(
        outputs,
        settings=SimpleNamespace(activitysim=None),
        state=object(),
        workspace=workspace,
        step_inputs=StepCallInputs(),
    )
    assert BEAM_PLANS_IN in projected.prepared_inputs


def test_beam_provenance_set_output_meta_persists_during_run_and_resists_stale_workspace_sidecars(
    tmp_path: Path,
) -> None:
    """_emit_skim_provenance_sidecars persists meta via set_output_meta and project_outputs resists stale workspace sidecars."""
    from pilates.beam.skim_provenance import (
        read_skim_provenance_sidecar,
        skim_provenance_sidecar_path,
    )
    from pilates.utils import consist_runtime as cr

    workspace_root = tmp_path / "workspace"
    omx_path = workspace_root / "beam" / "skims.omx"
    omx_path.parent.mkdir(parents=True, exist_ok=True)
    omx_path.write_bytes(b"omx-content")

    tracker = Tracker(
        run_dir=tmp_path / "consist_runs",
        db_path=str(tmp_path / "provenance.duckdb"),
        mounts={"workspace": str(workspace_root)},
    )
    settings = SimpleNamespace(run=SimpleNamespace(scenario="baseline", region="sfbay"))
    state = SimpleNamespace(year=2020, forecast_year=2020, iteration=0)

    def _produce_skims() -> None:
        beam_steps._emit_skim_provenance_sidecars(
            step_name="beam_postprocess",
            declared_outputs={"final_skims_omx": omx_path},
            source_paths={"final_skims_omx": omx_path},
            settings=settings,
            state=state,
            context=None,
            skim_keys=("final_skims_omx",),
        )

    with cr.use_tracker(tracker):
        run_result = tracker.run(
            fn=_produce_skims,
            name="skim_producer_run",
            output_paths={"final_skims_omx": omx_path},
        )

    logged_artifact = run_result.outputs["final_skims_omx"]
    persisted_artifact = tracker.get_run_outputs(run_result.run.id)["final_skims_omx"]
    assert "skim_provenance" in logged_artifact.meta
    assert "skim_provenance" in persisted_artifact.meta
    authoritative_run_id = persisted_artifact.meta["skim_provenance"]["producer"][
        "run_id"
    ]
    assert authoritative_run_id == run_result.run.id
    assert str(persisted_artifact.meta.get("admission_file_identity", "")).startswith(
        "sha256:file:"
    )
    sidecar_path = skim_provenance_sidecar_path(omx_path)
    assert (
        read_skim_provenance_sidecar(sidecar_path)["producer"]["run_id"]
        == authoritative_run_id
    )


def test_beam_preprocess_project_outputs_prefers_artifact_meta_over_stale_workspace_sidecar(
    tmp_path: Path,
) -> None:
    """_project_beam_preprocess_outputs keeps artifact.meta['linkstats_provenance'] authoritative over a stale sidecar."""
    from consist import Artifact
    from pilates.beam.admission import (
        LINKSTATS_PROVENANCE_SCHEMA_VERSION,
        read_linkstats_provenance_sidecar,
        write_linkstats_provenance_sidecar,
    )

    beam_input = tmp_path / "beam-input"
    outputs_root = beam_input / ".pilates-consist-outputs" / "beam_preprocess"
    outputs_root.mkdir(parents=True, exist_ok=True)
    plans_path = outputs_root / "plans_beam_in.csv.gz"
    households_path = outputs_root / "households_beam_in.csv.gz"
    persons_path = outputs_root / "persons_beam_in.csv.gz"
    warmstart_path = outputs_root / "linkstats_warmstart.parquet"
    for p in (plans_path, households_path, persons_path, warmstart_path):
        p.write_text("data\n", encoding="utf-8")

    stale_prov = {
        "schema_version": LINKSTATS_PROVENANCE_SCHEMA_VERSION,
        "producer": {"run_id": "stale-workspace-run"},
    }
    write_linkstats_provenance_sidecar(warmstart_path, stale_prov)

    authoritative_prov = {
        "schema_version": LINKSTATS_PROVENANCE_SCHEMA_VERSION,
        "producer": {"run_id": "cached-authoritative-run"},
    }
    warmstart_artifact = Artifact(
        key=LINKSTATS_WARMSTART,
        uri=str(warmstart_path),
        driver="parquet",
        meta={"linkstats_provenance": authoritative_prov},
    )

    workspace = SimpleNamespace(
        full_path=str(tmp_path),
        get_beam_mutable_data_dir=lambda: str(beam_input),
        get_beam_output_dir=lambda: str(tmp_path / "beam-output"),
    )
    resolved_inputs = StepCallInputs(
        inputs={LINKSTATS_WARMSTART: warmstart_artifact},
        metadata={
            "native_output_keys": (
                BEAM_PLANS_IN,
                BEAM_HOUSEHOLDS_IN,
                BEAM_PERSONS_IN,
                LINKSTATS_WARMSTART,
            )
        },
    )
    projected = beam_steps._project_beam_preprocess_outputs(
        {
            BEAM_PLANS_IN: plans_path,
            BEAM_HOUSEHOLDS_IN: households_path,
            BEAM_PERSONS_IN: persons_path,
            LINKSTATS_WARMSTART: warmstart_artifact,
        },
        settings=SimpleNamespace(activitysim=None),
        state=SimpleNamespace(iteration=0),
        workspace=workspace,
        step_inputs=resolved_inputs,
    )

    assert warmstart_artifact.meta["linkstats_provenance"] == authoritative_prov
    assert (
        projected.prepared_input_metadata[LINKSTATS_WARMSTART]["linkstats_provenance"]
        == authoritative_prov
    )
    assert (
        read_linkstats_provenance_sidecar(
            beam_steps.linkstats_provenance_sidecar_path(warmstart_path)
        )
        == authoritative_prov
    )


def test_beam_postprocess_split_output_paths_recovers_events_from_recovery_roots_when_scratch_missing(
    tmp_path: Path,
) -> None:
    """P0-2: _beam_postprocess_split_output_paths uses artifact_to_existing_path so wiped scratch falls back to recovery_roots."""
    import pandas as pd
    from consist import Tracker
    from pilates.utils import consist_runtime as cr

    workspace_root = tmp_path / "scratch_workspace"
    beam_output_dir = workspace_root / "beam" / "output"
    beam_output_dir.mkdir(parents=True, exist_ok=True)
    archive_root = tmp_path / "archive_root"
    archived_events = archive_root / "beam" / "output" / "events.parquet"
    archived_events.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"type": ["PathTraversal", "ModeChoice"]}).to_parquet(
        archived_events, index=False
    )

    tracker = Tracker(
        run_dir=tmp_path / "consist_runs",
        db_path=str(tmp_path / "provenance.duckdb"),
        mounts={"workspace": str(workspace_root)},
    )
    scratch_events = beam_output_dir / "events.parquet"
    scratch_events.write_bytes(archived_events.read_bytes())
    with tracker.start_run("producer_run", model="beam_run"):
        events_artifact = tracker.log_artifact(
            scratch_events, key="events_parquet_2020_0", direction="output"
        )
    scratch_events.unlink()
    tracker.set_artifact_recovery_roots(events_artifact, [archive_root])
    workspace = SimpleNamespace(
        full_path=str(workspace_root),
        get_beam_output_dir=lambda: str(beam_output_dir),
    )

    with cr.use_tracker(tracker):
        split_outputs = beam_steps._beam_postprocess_split_output_paths(
            selected_events_key="events_parquet_2020_0",
            inputs={"events_parquet_2020_0": events_artifact},
            year=2020,
            iteration=0,
            workspace=workspace,
        )

    assert "events_parquet_2020_0_type_PathTraversal" in split_outputs
    assert "events_parquet_2020_0_type_ModeChoice" in split_outputs
    assert "path_traversal_links_2020_0" in split_outputs


def test_project_beam_run_outputs_materializes_direct_zarr_artifact_path_from_recovery_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-3: _project_beam_run_outputs populates output.path on direct-zarr Artifact after scratch-wipe hydration."""
    import shutil
    from consist import Tracker
    from pilates.utils import consist_runtime as cr

    workspace_root = tmp_path / "scratch_workspace"
    beam_output_dir = workspace_root / "beam" / "output"
    beam_output_dir.mkdir(parents=True, exist_ok=True)
    archive_root = tmp_path / "archive_root"
    archived_zarr = archive_root / "beam" / "output" / "0.skimsOD_Aggregated.zarr"
    archived_zarr.mkdir(parents=True, exist_ok=True)
    (archived_zarr / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")

    tracker = Tracker(
        run_dir=tmp_path / "consist_runs",
        db_path=str(tmp_path / "provenance.duckdb"),
        mounts={"workspace": str(workspace_root)},
    )
    scratch_zarr = beam_output_dir / "0.skimsOD_Aggregated.zarr"
    shutil.copytree(archived_zarr, scratch_zarr)
    with tracker.start_run("producer_run", model="beam_run"):
        zarr_artifact = tracker.log_artifact(
            scratch_zarr, key="raw_od_skims_zarr_2020_0", direction="output"
        )
    shutil.rmtree(scratch_zarr)
    tracker.set_artifact_recovery_roots(zarr_artifact, [archive_root])
    assert not scratch_zarr.exists()

    monkeypatch.setattr(
        beam_steps, "_validate_native_outputs", lambda *_args, **_kwargs: None
    )

    workspace = SimpleNamespace(
        full_path=str(workspace_root),
        get_beam_output_dir=lambda: str(beam_output_dir),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay"),
        beam=SimpleNamespace(
            linkstats_format="parquet",
            events_format="parquet",
            skims_format="zarr",
            artifact_formats=SimpleNamespace(activitysim_skims="zarr"),
        ),
        shared=SimpleNamespace(skims=SimpleNamespace(fname="skims.zarr")),
    )
    state = SimpleNamespace(year=2020, forecast_year=2020, iteration=0)
    resolved_inputs = StepCallInputs()

    with cr.use_tracker(tracker):
        projected = beam_steps._project_beam_run_outputs(
            {
                "raw_od_skims_zarr_2020_0": zarr_artifact,
            },
            settings=settings,
            state=state,
            workspace=workspace,
            step_inputs=resolved_inputs,
        )

    assert Path(projected.raw_outputs["raw_od_skims_zarr_2020_0"]).exists()


def test_beam_run_wiped_workspace_replays_zero_copy_without_compiling_launch_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pilates.workflows.step_execution import execute_step

    ws_root = tmp_path / "wiped_workspace"
    ws_root.mkdir()
    archive_skims = tmp_path / "archive" / "run_0" / "beam" / "skims.zarr"
    archive_skims.mkdir(parents=True)

    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay"),
        beam=SimpleNamespace(
            local_input_folder=str(ws_root / "beam_input"),
            config="beam.conf",
            linkstats_format="parquet",
            events_format="parquet",
            skims_format="zarr",
            artifact_formats=SimpleNamespace(activitysim_skims="zarr"),
        ),
        shared=SimpleNamespace(skims=SimpleNamespace(fname="skims.zarr")),
    )
    state = SimpleNamespace(year=2020, forecast_year=2020, iteration=0)
    workspace = SimpleNamespace(
        full_path=str(ws_root),
        get_beam_mutable_data_dir=lambda: str(ws_root / "beam_data"),
        get_beam_output_dir=lambda: str(ws_root / "beam_output"),
        get_beam_config_dir=lambda: str(ws_root / "beam_conf"),
    )

    def _forbid_compile(*args: object, **kwargs: object) -> object:
        raise AssertionError("_compile_beam_launch_config should not be called")

    def _forbid_mutable(*args: object, **kwargs: object) -> object:
        raise AssertionError("ensure_beam_mutable_workspace should not be called")

    monkeypatch.setattr(beam_steps, "_compile_beam_launch_config", _forbid_compile)
    monkeypatch.setattr(beam_steps, "ensure_beam_mutable_workspace", _forbid_mutable)

    resolved_inputs = StepCallInputs()

    seen_cache_options: list[object] = []

    def _simulate_cache_hit(**kwargs: object) -> SimpleNamespace:
        seen_cache_options.append(kwargs.get("cache_options"))
        return SimpleNamespace(
            run=SimpleNamespace(id="cached_beam_run"),
            outputs={"raw_od_skims_zarr_2020_0": archive_skims},
            cache_hit=True,
        )

    scenario = SimpleNamespace(
        coupler=SimpleNamespace(), tracker=None, run=_simulate_cache_hit
    )

    run_result, projected = execute_step(
        scenario=scenario,
        definition=beam_steps.beam_run,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="supply_demand",
        year=2020,
        iteration=0,
        phase="run",
        step_inputs=resolved_inputs,
    )

    assert run_result.cache_hit is True
    assert len(seen_cache_options) == 1
    assert seen_cache_options[0].cache_hydration == "metadata"
    assert projected.raw_outputs["raw_od_skims_zarr_2020_0"] == archive_skims
    assert not (ws_root / "beam_data").exists()


@pytest.mark.parametrize("suffix", [".parquet", ".csv.gz"])
def test_beam_run_receives_vehicles_beam_in_with_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    from pilates.workflows.sim_state import NetworkState, SimState

    beam_data_dir = tmp_path / "beam_data"
    beam_data_dir.mkdir()
    plans = beam_data_dir / f"plans{suffix}"
    households = beam_data_dir / f"households{suffix}"
    persons = beam_data_dir / f"persons{suffix}"
    vehicles = beam_data_dir / f"vehicles{suffix}"
    for p in (plans, households, persons, vehicles):
        p.write_text("stub")

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    conf_dir = ws_root / "beam_conf"
    conf_dir.mkdir()
    primary_conf = conf_dir / "beam.conf"
    primary_conf.write_text("beam {}")

    workspace = SimpleNamespace(
        full_path=str(ws_root),
        get_beam_mutable_data_dir=lambda: str(beam_data_dir),
        get_beam_output_dir=lambda: str(ws_root / "beam_output"),
        get_beam_config_dir=lambda: str(conf_dir),
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay"),
        beam=SimpleNamespace(
            local_input_folder=str(ws_root / "beam_input"),
            config="beam.conf",
            linkstats_format="parquet",
            events_format="parquet",
            skims_format="zarr",
            artifact_formats=SimpleNamespace(activitysim_skims="zarr"),
        ),
        shared=SimpleNamespace(skims=SimpleNamespace(fname="skims.zarr")),
    )
    state = SimpleNamespace(year=2020, forecast_year=2020, iteration=0)

    monkeypatch.setattr(
        beam_steps, "ensure_beam_mutable_workspace", lambda *a, **kw: None
    )

    resolved_from_prior = beam_steps._resolve_beam_run_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        prior_outputs={
            BEAM_PLANS_IN: plans,
            BEAM_HOUSEHOLDS_IN: households,
            BEAM_PERSONS_IN: persons,
            beam_steps.BEAM_VEHICLES_IN: vehicles,
        },
    )
    assert resolved_from_prior.inputs[beam_steps.BEAM_VEHICLES_IN] == vehicles

    resolved_from_sim_state = beam_steps._resolve_beam_run_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        sim_state=SimState(network=NetworkState(vehicles_in=vehicles)),
        prior_outputs={
            BEAM_PLANS_IN: plans,
            BEAM_HOUSEHOLDS_IN: households,
            BEAM_PERSONS_IN: persons,
        },
    )
    assert resolved_from_sim_state.inputs[beam_steps.BEAM_VEHICLES_IN] == vehicles

    captured_prepared: list[dict[str, Path]] = []

    class _FakeRunner:
        def __init__(self, step_name: str, st: object) -> None:
            pass

        def run(
            self,
            prep: object,
            ws: object,
            *,
            launch_config: object = None,
        ) -> dict[str, Path]:
            captured_prepared.append(dict(prep.prepared_inputs))  # type: ignore[attr-defined]
            return {}

    monkeypatch.setattr(beam_steps, "BeamRunner", _FakeRunner)
    monkeypatch.setattr(
        beam_steps, "_preflight_beam_launch_inputs", lambda *a, **kw: None
    )
    monkeypatch.setattr(beam_steps, "_validate_native_outputs", lambda *a, **kw: None)
    monkeypatch.setattr(beam_steps, "_beam_run_native_sources", lambda produced: {})
    monkeypatch.setattr(
        beam_steps, "_materialize_native_outputs", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        beam_steps,
        "_beam_run_native_output_paths",
        lambda **kw: {},
    )

    launch_cfg = SimpleNamespace(primary_config=primary_conf)
    beam_steps._native_beam_run(
        plans_beam_in=plans,
        households_beam_in=households,
        persons_beam_in=persons,
        vehicles_beam_in=vehicles,
        settings=settings,
        state=state,
        workspace=workspace,
        beam_launch_config=launch_cfg,
        _consist_ctx=SimpleNamespace(),
    )

    assert len(captured_prepared) == 1
    assert captured_prepared[0][beam_steps.BEAM_VEHICLES_IN] == vehicles
    assert str(captured_prepared[0][beam_steps.BEAM_VEHICLES_IN]).endswith(suffix)


def test_beam_run_succeeds_without_vehicles_beam_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beam_data_dir = tmp_path / "beam_data"
    beam_data_dir.mkdir()
    plans = beam_data_dir / "plans.parquet"
    households = beam_data_dir / "households.parquet"
    persons = beam_data_dir / "persons.parquet"
    for p in (plans, households, persons):
        p.write_text("stub")

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    conf_dir = ws_root / "beam_conf"
    conf_dir.mkdir()
    primary_conf = conf_dir / "beam.conf"
    primary_conf.write_text("beam {}")

    workspace = SimpleNamespace(
        full_path=str(ws_root),
        get_beam_mutable_data_dir=lambda: str(beam_data_dir),
        get_beam_output_dir=lambda: str(ws_root / "beam_output"),
        get_beam_config_dir=lambda: str(conf_dir),
    )
    settings = SimpleNamespace(run=SimpleNamespace(region="sfbay"))
    state = SimpleNamespace(year=2020, forecast_year=2020, iteration=0)

    monkeypatch.setattr(
        beam_steps, "ensure_beam_mutable_workspace", lambda *a, **kw: None
    )

    resolved = beam_steps._resolve_beam_run_inputs(
        settings=settings,
        state=state,
        workspace=workspace,
        prior_outputs={
            BEAM_PLANS_IN: plans,
            BEAM_HOUSEHOLDS_IN: households,
            BEAM_PERSONS_IN: persons,
        },
    )
    assert beam_steps.BEAM_VEHICLES_IN not in resolved.inputs

    captured_prepared: list[dict[str, Path]] = []

    class _FakeRunner:
        def __init__(self, step_name: str, st: object) -> None:
            pass

        def run(
            self,
            prep: object,
            ws: object,
            *,
            launch_config: object = None,
        ) -> dict[str, Path]:
            captured_prepared.append(dict(prep.prepared_inputs))  # type: ignore[attr-defined]
            return {}

    monkeypatch.setattr(beam_steps, "BeamRunner", _FakeRunner)
    monkeypatch.setattr(
        beam_steps, "_preflight_beam_launch_inputs", lambda *a, **kw: None
    )
    monkeypatch.setattr(beam_steps, "_validate_native_outputs", lambda *a, **kw: None)
    monkeypatch.setattr(beam_steps, "_beam_run_native_sources", lambda produced: {})
    monkeypatch.setattr(
        beam_steps, "_materialize_native_outputs", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        beam_steps,
        "_beam_run_native_output_paths",
        lambda **kw: {},
    )

    launch_cfg = SimpleNamespace(primary_config=primary_conf)
    beam_steps._native_beam_run(
        plans_beam_in=plans,
        households_beam_in=households,
        persons_beam_in=persons,
        settings=settings,
        state=state,
        workspace=workspace,
        beam_launch_config=launch_cfg,
        _consist_ctx=SimpleNamespace(),
    )

    assert len(captured_prepared) == 1
    assert beam_steps.BEAM_VEHICLES_IN not in captured_prepared[0]
