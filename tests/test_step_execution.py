from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from consist import (
    BindingResult,
    CacheOptions,
    ExecutionOptions,
    OutputArtifactSpec,
    OutputPolicyOptions,
    OutputSet,
    RunCompletionArchivePolicy,
    RunResult,
    define_step,
)
from consist.core.tracker import Tracker
from consist.models.artifact import Artifact
from consist.models.run import Run

from pilates.workflows.contracts import (
    ConfigContract,
    InputContract,
    StepCallInputs,
    StepDefinition,
    require_output,
)
from pilates.workflows.sim_state import LandUseState, SimState
from pilates.workflows.step_execution import execute_step
from pilates.workflows.artifact_keys import (
    USIM_DATASTORE_H5,
    USIM_FORECAST_OUTPUT,
    USIM_POPULATION_SOURCE_H5,
)
from pilates.workflows.steps import urbansim
from pilates.workflows.steps.urbansim import URBANSIM_POSTPROCESS, URBANSIM_RUN


_EXAMPLE_INPUT_CONTRACT = InputContract(
    status="incomplete",
    reason="test-only executable has no closed workspace contract",
    config_contract=ConfigContract.payload(),
)


@pytest.mark.parametrize("cache_hit", [False, True], ids=["miss", "cache-hit"])
def test_execute_step_forwards_output_sets_and_projects_archived_outputs(
    monkeypatch, tmp_path: Path, cache_hit: bool
) -> None:
    """A completed child run configures RunCompletionArchivePolicy before projection."""

    @define_step(model="example", outputs=["bundle"])
    def example(*, settings, state, workspace) -> None:
        return None

    output_sets = {"bundle": OutputSet(root="bundle", include="*.csv")}
    run_id = "child-run-id"
    run = Run(
        id=run_id,
        model_name="example",
        config_hash=None,
        git_hash=None,
    )
    archived_outputs = {
        "bundle": Artifact(
            key="bundle", uri="workspace://archived/bundle", driver="other"
        )
    }
    run_result = RunResult(run=run, outputs=archived_outputs, cache_hit=cache_hit)
    coupler = SimpleNamespace(values={"bundle": archived_outputs["bundle"]})
    scenario = SimpleNamespace(coupler=coupler, tracker=SimpleNamespace())
    seen: dict[str, object] = {}
    scenario.run = lambda **kwargs: seen.update(kwargs) or run_result
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        output_sets=lambda **_: output_sets,
        project_outputs=lambda outputs, **_: SimpleNamespace(
            received_outputs=outputs,
            coupler_bundle=coupler.values["bundle"],
        ),
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    archive_root = tmp_path / "archive"
    settings = SimpleNamespace(run=SimpleNamespace(enable_archive_copy=True))
    workspace = SimpleNamespace(
        full_path=str(tmp_path / "local"),
        archive_run_dir=str(archive_root),
    )

    result, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings=settings,
        state="state",
        workspace=workspace,
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
    )

    assert seen["output_sets"] == output_sets
    assert seen["output_policy"] == OutputPolicyOptions(
        run_completion_archive=RunCompletionArchivePolicy(
            archive_root=(
                archive_root / "consist-recovery" / "example__stage"
            ).resolve(),
            mode="copy",
        ),
    )
    assert result.outputs == archived_outputs
    assert result.cache_hit is cache_hit
    assert projected.received_outputs == archived_outputs
    assert projected.coupler_bundle is archived_outputs["bundle"]


def test_execute_step_skips_archival_when_normalized_roots_are_equal(
    monkeypatch, tmp_path: Path
) -> None:
    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    run = Run(
        id="same-root-run",
        model_name="example",
        config_hash=None,
        git_hash=None,
    )
    outputs = {
        "result": Artifact(key="result", uri="workspace://result", driver="other")
    }
    result = RunResult(run=run, outputs=outputs)
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(
        coupler=SimpleNamespace(update=lambda _: None),
        tracker=SimpleNamespace(),
    )
    scenario.run = lambda **kwargs: seen.update(kwargs) or result
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda received_outputs, **_: received_outputs,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    shared_root = tmp_path / "shared"
    settings = SimpleNamespace(run=SimpleNamespace(enable_archive_copy=True))
    workspace = SimpleNamespace(
        full_path=str(shared_root),
        archive_run_dir=str(shared_root / "."),
    )

    received_result, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings=settings,
        state="state",
        workspace=workspace,
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
    )

    assert seen["output_policy"] == OutputPolicyOptions(
        run_completion_archive=None,
    )
    assert received_result is result
    assert projected == outputs


def test_execute_step_keeps_explicit_staging_outputs_out_of_recovery_archive(
    monkeypatch, tmp_path: Path
) -> None:
    """A staging step can retain its local handoff without archive-copying it."""

    @define_step(model="example", outputs=["staging_root"])
    def example(*, settings, state, workspace) -> None:
        return None

    result = RunResult(
        run=Run(
            id="staging-run",
            model_name="example",
            config_hash=None,
            git_hash=None,
        ),
        outputs={
            "staging_root": Artifact(
                key="staging_root",
                uri="workspace://staging",
                driver="unknown",
            )
        },
    )
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(
        coupler=SimpleNamespace(update=lambda _: None),
        tracker=SimpleNamespace(),
    )
    scenario.run = lambda **kwargs: seen.update(kwargs) or result
    definition = StepDefinition(
        name="staging",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda received_outputs, **_: received_outputs,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
        archive_outputs=False,
    )
    settings = SimpleNamespace(run=SimpleNamespace(enable_archive_copy=True))
    workspace = SimpleNamespace(
        full_path=str(tmp_path / "local"),
        archive_run_dir=str(tmp_path / "archive"),
    )

    received_result, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings=settings,
        state="state",
        workspace=workspace,
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
    )

    assert seen["output_policy"] == OutputPolicyOptions(
        run_completion_archive=None,
    )
    assert received_result is result
    assert projected == result.outputs


def test_execute_step_carries_report_only_contract_without_changing_options(
    monkeypatch, tmp_path: Path
) -> None:
    """Passive contracts preserve existing cache and execution option behavior."""

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    resolved = StepCallInputs(inputs={})
    cache_options = CacheOptions(cache_hydration="outputs-requested")
    execution_options = ExecutionOptions(
        input_binding="paths",
        input_paths={"selected": "/workspace/selected"},
    )
    result = RunResult(
        run=Run(
            id="example-run",
            model_name="example",
            config_hash=None,
            git_hash=None,
        ),
        outputs={
            "result": Artifact(key="result", uri="workspace://result", driver="other")
        },
    )
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(
        coupler=SimpleNamespace(update=lambda _: None),
        tracker=SimpleNamespace(),
    )
    scenario.run = lambda **kwargs: seen.update(kwargs) or result
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: resolved,
        project_outputs=lambda outputs, **_: outputs,
        execution_options=lambda **_: execution_options,
        cache_options=lambda **_: cache_options,
        input_contract=InputContract(
            status="incomplete",
            reason="example runner has not closed its workspace reads",
            config_contract=ConfigContract.payload(),
        ),
        archive_outputs=False,
    )
    settings = SimpleNamespace(run=SimpleNamespace(enable_archive_copy=False))

    _, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings=settings,
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
    )

    supplied_options = seen["execution_options"]
    assert isinstance(supplied_options, ExecutionOptions)
    assert supplied_options.input_paths == {"selected": "/workspace/selected"}
    assert seen["cache_options"] == cache_options
    assert projected == result.outputs


def test_execute_step_enable_archive_copy_false_authoritatively_disables_archival(
    tmp_path: Path,
) -> None:
    """When enable_archive_copy=False, execute_step disables archival even with distinct workspace/archive roots."""

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    local_root = tmp_path / "local"
    archive_root = tmp_path / "archive"
    result = RunResult(
        run=Run(
            id="example-run",
            model_name="example",
            config_hash=None,
            git_hash=None,
        ),
        outputs={
            "result": Artifact(key="result", uri="workspace://result", driver="other")
        },
    )
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(
        coupler=SimpleNamespace(update=lambda _: None),
        tracker=SimpleNamespace(),
    )
    scenario.run = lambda **kwargs: seen.update(kwargs) or result
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda outputs, **_: outputs,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
        archive_outputs=True,
    )
    settings = SimpleNamespace(run=SimpleNamespace(enable_archive_copy=False))
    workspace = SimpleNamespace(
        full_path=str(local_root),
        archive_run_dir=str(archive_root),
    )
    state = SimpleNamespace(archive_run_dir=str(archive_root))

    execute_step(
        scenario=scenario,
        definition=definition,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="stage",
        year=2030,
        iteration=0,
        phase="run",
    )

    assert seen["output_policy"] == OutputPolicyOptions(
        run_completion_archive=None,
    )


def test_urbansim_run_archives_only_scalar_forecast_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The active UrbanSim run uses central archival without publishing staging."""

    local_root = tmp_path / "local"
    archive_root = tmp_path / "archive"
    workspace_root = tmp_path / "workspace"
    forecast_h5 = workspace_root / "urbansim" / "data" / "output_2030.h5"
    forecast_h5.parent.mkdir(parents=True)
    forecast_h5.write_bytes(b"forecast\n")
    input_h5 = tmp_path / "input_001.h5"
    input_h5.write_bytes(b"input\n")

    run_id = "urbansim-run-id"
    run = Run(
        id=run_id,
        model_name="urbansim_run",
        config_hash=None,
        git_hash=None,
    )
    archived_outputs = {
        key: Artifact(
            key=key,
            uri=f"workspace://archived/{forecast_h5.name}",
            driver="other",
        )
        for key in (USIM_DATASTORE_H5, USIM_FORECAST_OUTPUT)
    }
    coupler = SimpleNamespace(values=dict(archived_outputs))
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(coupler=coupler, tracker=SimpleNamespace())
    scenario.run = lambda **kwargs: (
        seen.update(kwargs) or RunResult(run=run, outputs=archived_outputs)
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(enable_archive_copy=True),
        urbansim=SimpleNamespace(output_file_template="output_{year}.h5"),
    )
    state = SimpleNamespace(forecast_year=2030)
    workspace = SimpleNamespace(
        full_path=str(workspace_root),
        archive_run_dir=str(archive_root),
        get_usim_mutable_data_dir=lambda: str(forecast_h5.parent),
    )
    resolved = StepCallInputs(
        inputs={USIM_DATASTORE_H5: input_h5},
        required_keys=(USIM_DATASTORE_H5,),
        metadata={
            "urbansim_launch_context": urbansim.UrbanSimLaunchContext(
                mutable_data_dir=forecast_h5.parent,
                output_datastore=forecast_h5,
            )
        },
    )

    result, projected = execute_step(
        scenario=scenario,
        definition=URBANSIM_RUN,
        settings=settings,
        state=state,
        workspace=workspace,
        stage="land_use",
        year=2030,
        iteration=0,
        phase="run",
        step_inputs=resolved,
    )

    assert URBANSIM_RUN.archive_outputs is True
    assert seen["output_policy"] == OutputPolicyOptions(
        run_completion_archive=RunCompletionArchivePolicy(
            archive_root=(
                archive_root
                / "consist-recovery"
                / "urbansim_run__land_use__y2030__i0__run"
            ).resolve(),
            mode="copy",
        ),
    )
    assert seen["output_paths"] == {
        USIM_DATASTORE_H5: forecast_h5,
    }
    assert result.outputs == archived_outputs
    assert projected.usim_datastore_h5 == forecast_h5
    assert set(coupler.values) == {USIM_DATASTORE_H5, USIM_FORECAST_OUTPUT}
    assert "usim_mutable_data_dir" not in coupler.values


def test_execute_step_archives_and_hydrates_nested_output_set_from_recovery_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Central archival preserves nested scalar and directory OutputSet members."""

    local_root = tmp_path / "local"
    archive_root = tmp_path / "archive"
    tracker = Tracker(
        run_dir=local_root / "consist-runs",
        db_path=str(local_root / "provenance.duckdb"),
        hashing_strategy="full",
    )
    captured: dict[str, object] = {}
    original_archive = tracker.archive_run_outputs

    def capture_archive(*args: object, **kwargs: object) -> object:
        archived = original_archive(*args, **kwargs)
        captured["archived"] = archived
        return archived

    monkeypatch.setattr(tracker, "archive_run_outputs", capture_archive)

    @define_step(model="archive_probe")
    def archive_probe(*, settings, state, workspace, ctx) -> None:
        del settings, state, workspace
        bundle_root = ctx.run_dir / "bundle"
        bundle_root.mkdir(parents=True)
        (bundle_root / "summary.csv").write_text("metric,value\ncount,1\n")
        zarr_root = bundle_root / "skims.zarr"
        (zarr_root / "nested").mkdir(parents=True)
        (zarr_root / ".zgroup").write_text("{}\n")
        (zarr_root / "nested" / "0.0").write_bytes(b"skim")

    definition = StepDefinition(
        name="archive_probe",
        function=archive_probe,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda outputs, **_: outputs,
        output_paths=lambda **_: {
            "summary": "bundle/summary.csv",
            "skims": OutputArtifactSpec.for_directory("bundle/skims.zarr"),
        },
        output_sets=lambda **_: {
            "bundle": OutputSet(root="bundle", include="**/*", recursive=True)
        },
        execution_options=lambda **_: ExecutionOptions(inject_context="ctx"),
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )

    with tracker.scenario("archive-probe") as scenario:
        result, projected = execute_step(
            scenario=scenario,
            definition=definition,
            settings=SimpleNamespace(run=SimpleNamespace(enable_archive_copy=True)),
            state=SimpleNamespace(archive_run_dir=str(archive_root)),
            workspace=SimpleNamespace(full_path=str(local_root)),
            stage="test",
            year=2030,
            iteration=0,
            phase="run",
        )

    archived = captured["archived"]
    recovery_root = (
        archive_root / "consist-recovery" / "archive_probe__test__y2030__i0__run"
    )
    assert archived.paths["bundle"] == archived["bundle"]
    assert archived.paths["summary"] == archived["bundle"] / "summary.csv"
    assert archived.paths["skims"] == archived["bundle"] / "skims.zarr"
    assert archived.paths["bundle"].is_relative_to(recovery_root)
    assert (archived.paths["skims"] / "nested" / "0.0").read_bytes() == b"skim"
    assert projected == result.outputs
    assert {k: a.meta for k, a in result.outputs.items()} == {
        k: a.meta for k, a in archived.outputs.items()
    }
    assert scenario.coupler.get("bundle") == result.outputs["bundle"]
    assert all(
        artifact.recovery_roots == [str(recovery_root.resolve())]
        for artifact in result.outputs.values()
    )

    parent = archived.outputs["bundle"]
    members = tracker.get_child_artifacts(parent)
    assert {member.meta["output_set_relative_path"] for member in members} == {
        "summary.csv",
        "skims.zarr/.zgroup",
        "skims.zarr/nested/0.0",
    }
    manifest = tracker.get_artifact(parent.meta["manifest_artifact_id"])
    assert manifest is not None
    assert all(
        artifact.recovery_roots == [str(recovery_root.resolve())]
        for artifact in [parent, *members, manifest]
    )

    with tracker.scenario("archive-probe-replay") as replay_scenario:
        replay_result, _ = execute_step(
            scenario=replay_scenario,
            definition=definition,
            settings=object(),
            state=object(),
            workspace=object(),
            stage="test",
            year=2030,
            iteration=0,
            phase="run",
        )
    assert replay_result.cache_hit is True
    assert all(
        artifact.recovery_roots == [str(recovery_root.resolve())]
        for artifact in replay_result.outputs.values()
    )

    shutil.rmtree(tracker.run_artifact_dir(result.run))
    assert not tracker.run_artifact_dir(result.run).exists()
    hydrated = tracker.hydrate_run_outputs(
        result.run.id,
        target_root=tracker.run_dir / "hydrated",
        on_missing="raise",
    )
    assert hydrated.outputs["bundle"].resolvable is True
    assert hydrated.outputs["bundle"].status == "materialized_from_filesystem"
    assert (hydrated.outputs["skims"].path / "nested" / "0.0").read_bytes() == b"skim"


def test_urbansim_population_snapshot_archives_from_managed_workspace_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """UrbanSim postprocess publishes its immutable population snapshot centrally."""

    local_root = tmp_path / "local"
    archive_root = tmp_path / "archive"
    workspace_root = tmp_path / "workspace"
    datastore = tmp_path / "source" / "output_2030.h5"
    datastore.parent.mkdir(parents=True)
    with pd.HDFStore(datastore, mode="w") as store:
        for table in ("households", "persons", "jobs", "blocks"):
            store.put(table, pd.DataFrame({"value": [1]}))

    tracker = Tracker(
        run_dir=local_root / "consist-runs",
        db_path=str(local_root / "provenance.duckdb"),
        hashing_strategy="full",
        mounts={"workspace": str(workspace_root)},
    )
    with tracker.start_run("seed", "test"):
        artifact = tracker.log_artifact(
            datastore,
            key=USIM_DATASTORE_H5,
            direction="input",
        )

    settings = SimpleNamespace(
        run=SimpleNamespace(region="test", enable_archive_copy=True),
        urbansim=SimpleNamespace(
            command_template="urbansim {0}",
            input_file_template="input_{region_id}.h5",
            input_file_template_year=None,
            output_file_template="output_{year}.h5",
            region_id="001",
            region_mappings={"region_to_region_id": {"test": "001"}},
            admission=None,
        ),
    )
    state = SimpleNamespace(
        year=2030,
        current_year=2030,
        forecast_year=2030,
        archive_run_dir=str(archive_root),
        set_sub_stage_progress=lambda _stage: None,
    )
    workspace = SimpleNamespace(
        full_path=str(workspace_root),
        get_usim_mutable_data_dir=lambda: str(workspace_root / "urbansim" / "data"),
    )

    class _Postprocessor:
        def __init__(self, *_args: object) -> None:
            pass

        def postprocess(self, *_args: object, **_kwargs: object) -> None:
            for declared_path in urbansim._urbansim_postprocess_native_output_paths(
                settings=settings, state=state, workspace=workspace
            ).values():
                Path(declared_path).parent.mkdir(parents=True, exist_ok=True)
                Path(declared_path).touch()

    monkeypatch.setattr(urbansim, "UrbansimPostprocessor", _Postprocessor)
    population_source = (
        workspace_root / "urbansim" / "data" / "output_2030_population_source.h5"
    )
    definition = replace(
        URBANSIM_POSTPROCESS,
        output_paths=lambda **_kwargs: {USIM_POPULATION_SOURCE_H5: population_source},
        project_outputs=lambda outputs, **_kwargs: outputs,
    )

    with tracker.scenario("urbansim") as scenario:
        scenario.coupler.set_from_artifact(USIM_DATASTORE_H5, artifact)
        result, _ = execute_step(
            scenario=scenario,
            definition=definition,
            settings=settings,
            state=state,
            workspace=workspace,
            stage="land_use",
            year=state.year,
            iteration=0,
            phase="postprocess",
            sim_state=SimState(land_use=LandUseState(current_h5=artifact)),
        )

    source = Path(result.outputs[USIM_POPULATION_SOURCE_H5].path)
    assert source == population_source
    assert result.outputs[USIM_POPULATION_SOURCE_H5].recovery_roots == [
        str(
            (
                archive_root
                / "consist-recovery"
                / "urbansim_postprocess__land_use__y2030__i0__postprocess"
            ).resolve()
        ),
    ]
    source.unlink()
    tracker.hydrate_run_outputs(
        result.run.id,
        target_root=workspace_root,
        keys=[USIM_POPULATION_SOURCE_H5],
        preserve_existing=False,
        on_missing="raise",
    )
    assert source.exists()


def test_execute_step_resolves_once_runs_once_and_projects_run_outputs() -> None:
    calls: list[object] = []
    supplied = StepCallInputs(inputs={"source": Path("/tmp/selected")})

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    def resolve_inputs(**kwargs):
        calls.append(("resolve", kwargs["sim_state"]))
        return supplied

    def project(outputs, *, settings, state, workspace, step_inputs):
        calls.append(("project", outputs, step_inputs))
        return outputs["result"]

    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=resolve_inputs,
        project_outputs=project,
        execution_options=lambda **_: ExecutionOptions(
            input_binding="paths",
            input_paths={"source": "/workspace/selected"},
            input_materialization="requested",
            input_materialization_mode="copy",
            runtime_kwargs={"provider_value": "preserved"},
            load_inputs=True,
        ),
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    scenario = SimpleNamespace(coupler="coupler", tracker=None)

    def run(**kwargs):
        calls.append(("run", kwargs))
        return SimpleNamespace(outputs={"result": "persisted"})

    scenario.run = run
    _, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=2035,
        iteration=1,
        phase="run",
        sim_state=SimState(),
        runtime_kwargs={"extra": "value"},
    )

    assert projected == "persisted"
    assert [call[0] for call in calls] == ["resolve", "run", "project"]
    run_kwargs = calls[1][1]
    assert run_kwargs["binding"].inputs == {"source": Path("/tmp/selected")}
    assert run_kwargs["execution_options"].input_paths == {
        "source": "/workspace/selected"
    }
    assert run_kwargs["execution_options"].load_inputs is True
    assert run_kwargs["execution_options"].runtime_kwargs == {
        "settings": "settings",
        "state": "state",
        "workspace": "workspace",
        "extra": "value",
        "provider_value": "preserved",
    }
    assert calls[2][2] is supplied


def test_execute_step_uses_supplied_resolved_inputs_without_resolving() -> None:
    supplied = StepCallInputs()

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: (_ for _ in ()).throw(AssertionError("resolver")),
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    scenario = SimpleNamespace(coupler="coupler", tracker=None)
    scenario.run = lambda **_: SimpleNamespace(outputs={"result": "persisted"})

    _, projected = execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    assert projected == "persisted"


def test_execute_step_forwards_a_strict_binding_unchanged(tmp_path: Path) -> None:
    tracker = Tracker(
        run_dir=tmp_path / "consist-runs",
        db_path=str(tmp_path / "provenance.duckdb"),
        hashing_strategy="full",
    )
    source = tmp_path / "source.txt"
    source.write_text("selected\n", encoding="utf-8")
    with tracker.start_run("seed", "test"):
        artifact = tracker.log_artifact(source, key="payload", direction="input")

    @define_step(model="example", outputs=["result"])
    def example(payload: Path, *, settings, state, workspace) -> None:
        del payload, settings, state, workspace

    supplied = StepCallInputs(
        inputs={"payload": artifact},
        logical_destinations={"payload": Path("inputs/payload.txt")},
        required_keys=("payload",),
    )
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: (_ for _ in ()).throw(AssertionError("resolver")),
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    seen: dict[str, object] = {}
    scenario = SimpleNamespace(coupler="coupler", tracker=None)
    scenario.run = lambda **kwargs: (
        seen.update(kwargs) or SimpleNamespace(outputs={"result": "persisted"})
    )

    execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    assert seen["binding"].inputs == {"payload": artifact}


def test_execute_step_passes_resolved_inputs_to_output_path_provider() -> None:
    supplied = StepCallInputs(metadata={"tag": "example"})

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: supplied,
        project_outputs=lambda outputs, **_: outputs["result"],
        output_paths=lambda *, step_inputs, **_: {
            "result": f"/outputs/{step_inputs.metadata['tag']}"
        },
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    scenario = SimpleNamespace(coupler="coupler", tracker=None)
    seen: dict[str, object] = {}
    scenario.run = lambda **kwargs: (
        seen.update(kwargs) or SimpleNamespace(outputs={"result": "persisted"})
    )

    execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    assert seen["output_paths"] == {"result": "/outputs/example"}


def test_execute_step_projects_persisted_outputs_identically_for_miss_and_hit() -> None:
    binding = BindingResult(inputs={})
    supplied = StepCallInputs(inputs=binding.inputs or {})

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    projector_inputs: list[dict[str, str]] = []
    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: supplied,
        project_outputs=lambda outputs, **_: (
            projector_inputs.append(outputs)
            or require_output(outputs, step_name="example", key="result")
        ),
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    scenario = SimpleNamespace(coupler="coupler", tracker=None)
    scenario.run = lambda **_: SimpleNamespace(
        outputs={"result": "persisted"}, cache_hit=False
    )
    _, miss_output = execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )
    scenario.run = lambda **_: SimpleNamespace(
        outputs={"result": "persisted"}, cache_hit=True
    )
    _, hit_output = execute_step(
        scenario=scenario,
        definition=definition,
        settings="settings",
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    assert miss_output == hit_output == "persisted"
    assert projector_inputs == [{"result": "persisted"}, {"result": "persisted"}]


def test_require_output_reports_step_missing_key_and_available_keys() -> None:
    try:
        require_output({"available": "artifact"}, step_name="example", key="result")
    except RuntimeError as error:
        message = str(error)
    else:  # pragma: no cover - establishes the helper's required failure mode.
        raise AssertionError("require_output accepted a missing output")

    assert "example" in message
    assert "result" in message
    assert "available" in message


def test_execute_step_evaluates_dynamic_metadata_once(tmp_path: Path) -> None:
    metadata_calls: list[tuple[int | None, object]] = []

    def dynamic_model(context):
        metadata_calls.append((context.year, context.runtime_settings))
        return "example"

    @define_step(model=dynamic_model)
    def example(*, settings, state, workspace) -> None:
        return None

    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda outputs, **_: outputs,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    tracker = Tracker(
        run_dir=tmp_path / "consist-runs",
        db_path=str(tmp_path / "provenance.duckdb"),
    )

    with tracker.scenario("metadata-once") as scenario:
        _, projected = execute_step(
            scenario=scenario,
            definition=definition,
            settings="settings",
            state="state",
            workspace="workspace",
            stage="stage",
            year=2035,
            iteration=1,
            phase="run",
        )

    assert projected == {}
    assert metadata_calls == [(2035, "settings")]


def test_execute_step_propagates_configured_code_identity_into_cache_options() -> None:
    supplied = StepCallInputs(inputs={})

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    scenario = SimpleNamespace(coupler="coupler", tracker=None)
    seen: list[CacheOptions | None] = []
    scenario.run = lambda **kwargs: (
        seen.append(kwargs["cache_options"])
        or SimpleNamespace(outputs={"result": "persisted"})
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(consist_code_identity="callable_module")
    )

    definition_without_cache_options = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: supplied,
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    execute_step(
        scenario=scenario,
        definition=definition_without_cache_options,
        settings=settings,
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    definition_with_default_code_identity = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: supplied,
        cache_options=lambda **_: CacheOptions(cache_hydration="materialize"),
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    execute_step(
        scenario=scenario,
        definition=definition_with_default_code_identity,
        settings=settings,
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    definition_with_explicit_code_identity = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: supplied,
        cache_options=lambda **_: CacheOptions(
            cache_hydration="materialize",
            code_identity="callable_source",
        ),
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    execute_step(
        scenario=scenario,
        definition=definition_with_explicit_code_identity,
        settings=settings,
        state="state",
        workspace="workspace",
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )

    assert seen == [
        CacheOptions(code_identity="callable_module"),
        CacheOptions(
            cache_hydration="materialize",
            code_identity="callable_module",
        ),
        CacheOptions(
            cache_hydration="materialize",
            code_identity="callable_source",
        ),
    ]


def test_execute_step_rerun_into_same_archive_root_succeeds_under_fast_hashing(
    tmp_path: Path,
) -> None:
    local_root = tmp_path / "local"
    workspace_root = local_root / "workspace"
    archive_run_dir = tmp_path / "archive"
    workspace_root.mkdir(parents=True)
    archive_run_dir.mkdir(parents=True)

    tracker = Tracker(
        run_dir=tmp_path / "consist-runs",
        db_path=str(tmp_path / "provenance.duckdb"),
        mounts={"workspace": str(workspace_root)},
        hashing_strategy="fast",
    )
    settings = SimpleNamespace(
        run=SimpleNamespace(
            enable_archive_copy=True,
            consist_code_identity="callable_module",
        )
    )
    workspace = SimpleNamespace(
        full_path=str(workspace_root),
        workspace_root=workspace_root,
        archive_run_dir=archive_run_dir,
    )
    payload_value = {"text": "v1\n"}

    @define_step(model="example", outputs=["result"])
    def example(*, settings, state, workspace):
        del settings, state
        out = workspace.workspace_root / "outputs" / "result.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload_value["text"], encoding="utf-8")
        return {"result": out}

    definition = StepDefinition(
        name="example",
        function=example,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda outputs, **_: outputs["result"],
        archive_outputs=True,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )

    with tracker.scenario("rerun-archive-v1") as scenario_1:
        _, art_1 = execute_step(
            scenario=scenario_1,
            definition=definition,
            settings=settings,
            state="state",
            workspace=workspace,
            stage="supply_demand",
            year=2015,
            iteration=0,
            phase="preprocess",
        )

    expected_archive_file = (
        archive_run_dir
        / "consist-recovery"
        / "example__supply_demand__y2015__i0__preprocess"
        / "outputs"
        / "result.txt"
    )
    assert expected_archive_file.read_text(encoding="utf-8") == "v1\n"

    # Simulate a code patch / config change causing the step to re-run into the same archive_run_dir
    payload_value["text"] = "v2-modified\n"

    @define_step(
        model="example",
        outputs=["result"],
        config={"patch": 2},
    )
    def example_v2(*, settings, state, workspace):
        del settings, state
        out = workspace.workspace_root / "outputs" / "result.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload_value["text"], encoding="utf-8")
        return {"result": out}

    definition_v2 = StepDefinition(
        name="example",
        function=example_v2,
        resolve_inputs=lambda **_: StepCallInputs(inputs={}),
        project_outputs=lambda outputs, **_: outputs["result"],
        archive_outputs=True,
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )

    with tracker.scenario("rerun-archive-v2") as scenario_2:
        _, art_2 = execute_step(
            scenario=scenario_2,
            definition=definition_v2,
            settings=settings,
            state="state",
            workspace=workspace,
            stage="supply_demand",
            year=2015,
            iteration=0,
            phase="preprocess",
        )

    assert expected_archive_file.read_text(encoding="utf-8") == "v2-modified\n"
    expected_root = str(expected_archive_file.parent.parent.resolve())
    art_2_roots = art_2.recovery_roots or (
        art_2.meta.get("recovery_roots", []) if isinstance(art_2.meta, Mapping) else []
    )
    assert expected_root in art_2_roots
    refreshed_art_1 = tracker.get_run_outputs(str(art_1.run_id))["result"]
    refreshed_roots = refreshed_art_1.recovery_roots or (
        refreshed_art_1.meta.get("recovery_roots", [])
        if isinstance(refreshed_art_1.meta, Mapping)
        else []
    )
    assert expected_root not in refreshed_roots


def test_execute_step_disables_config_plan_ingest_for_activitysim_pre_and_postprocess() -> (
    None
):
    supplied = StepCallInputs(inputs={})

    @define_step(model="activitysim", outputs=["result"])
    def example(*, settings, state, workspace) -> None:
        return None

    seen_ingest: dict[str, bool] = {}
    for step_name in (
        "activitysim_preprocess",
        "activitysim_run",
        "activitysim_postprocess",
    ):
        definition = StepDefinition(
            name=step_name,
            function=example,
            resolve_inputs=lambda **_: supplied,
            project_outputs=lambda outputs, **_: outputs["result"],
            input_contract=_EXAMPLE_INPUT_CONTRACT,
        )
        scenario = SimpleNamespace(coupler="coupler", tracker=None)
        scenario.run = lambda **kwargs: (
            seen_ingest.__setitem__(step_name, kwargs["config_plan_ingest"])
            or SimpleNamespace(outputs={"result": "persisted"})
        )
        execute_step(
            scenario=scenario,
            definition=definition,
            settings="settings",
            state="state",
            workspace="workspace",
            stage="stage",
            year=None,
            iteration=None,
            phase=None,
            step_inputs=supplied,
        )

    assert seen_ingest == {
        "activitysim_preprocess": False,
        "activitysim_run": True,
        "activitysim_postprocess": False,
    }


def test_snapshot_after_archive_step_checkpoints_and_replaces_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pilates.utils.consist_db_snapshot import ConsistDbSnapshotManager

    local_db = tmp_path / "local" / ".consist" / "provenance.duckdb"
    archive_run_dir = tmp_path / "archive" / "run_1"
    archive_db = archive_run_dir / ".consist" / "provenance.duckdb"
    local_db.parent.mkdir(parents=True, exist_ok=True)
    archive_db.parent.mkdir(parents=True, exist_ok=True)
    local_db.write_bytes(b"local-db")

    settings = SimpleNamespace(
        run=SimpleNamespace(
            consist_db_snapshot_enabled=True,
            consist_db_local_run=True,
            consist_db_snapshot_interval_seconds=60.0,
            consist_db_snapshot_on_outer_iteration=True,
            consist_db_snapshot_keep_last=3,
        )
    )
    manager = ConsistDbSnapshotManager(
        settings=settings,
        tracker=object(),
        local_db_path=str(local_db),
        archive_run_dir=str(archive_run_dir),
        archive_db_path=str(archive_db),
    )

    snapshot_calls: list[dict[str, object]] = []
    replace_calls: list[tuple[Path, Path]] = []

    def _fake_snapshot(
        *, reason: str, checkpoint: bool = True, force: bool = False
    ) -> bool:
        snapshot_calls.append(
            {"reason": reason, "checkpoint": checkpoint, "force": force}
        )
        latest_db = manager.latest_dir / "provenance.duckdb"
        latest_db.write_bytes(b"snapshotted-db")
        return True

    orig_replace = shutil.os.replace

    def _recording_replace(src: str | Path, dst: str | Path) -> None:
        replace_calls.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(manager, "snapshot", _fake_snapshot)
    monkeypatch.setattr(shutil.os, "replace", _recording_replace)

    assert manager.snapshot_after_archive_step("beam_run") is True
    assert snapshot_calls == [
        {
            "reason": "after_archive_step_beam_run",
            "checkpoint": True,
            "force": True,
        }
    ]
    assert archive_db.read_bytes() == b"snapshotted-db"
    assert any(dst == archive_db and src != archive_db for src, dst in replace_calls)


def test_execute_step_strict_resume_raises_scenario_drift_error_on_prefix_miss(
    tmp_path: Path,
) -> None:
    from pilates.workflows.step_execution import ScenarioDriftError

    body_called = False

    def _step_body(**_: object) -> dict[str, object]:
        nonlocal body_called
        body_called = True
        return {"result": "ran"}

    definition = StepDefinition(
        name="drift_test_step",
        function=_step_body,
        resolve_inputs=lambda **_: supplied,
        cache_options=lambda **_: CacheOptions(cache_hydration="metadata"),
        outputs=lambda **_: {},
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    supplied = StepCallInputs(inputs={})
    settings = SimpleNamespace(run=SimpleNamespace(resume_policy="strict"))
    workspace = SimpleNamespace(
        full_path=str(tmp_path),
        step_execution_counter=0,
        expected_prefix_steps=1,
    )

    def _simulate_cache_miss(**kwargs: object) -> SimpleNamespace:
        fn = kwargs["fn"]
        fn()
        return SimpleNamespace(outputs={"result": "unexpected"})

    scenario = SimpleNamespace(
        coupler="coupler", tracker=None, run=_simulate_cache_miss
    )

    with pytest.raises(ScenarioDriftError, match="Strict-resume drift detected"):
        execute_step(
            scenario=scenario,
            definition=definition,
            settings=settings,
            state="state",
            workspace=workspace,
            stage="stage",
            year=None,
            iteration=None,
            phase=None,
            step_inputs=supplied,
        )

    assert body_called is False


def test_interrupted_scenario_strict_resume_raises_scenario_drift_error_on_step2_mutation(
    tmp_path: Path,
) -> None:
    import duckdb
    from pilates.runtime.launcher import query_expected_prefix_steps
    from pilates.workflows.step_execution import ScenarioDriftError

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE run (
                id VARCHAR,
                parent_run_id VARCHAR,
                model_name VARCHAR,
                status VARCHAR,
                started_at TIMESTAMP
            )
            """
        )
        # Interrupted prior parent (status='running') with 3 completed child steps.
        con.execute(
            """
            INSERT INTO run VALUES
            ('pilates-run--sfbay--01', NULL, 'pilates_orchestrator', 'running', TIMESTAMP '2026-11-30 10:00:00'),
            ('step-1', 'pilates-run--sfbay--01', 'urbansim_run', 'completed', TIMESTAMP '2026-11-30 10:01:00'),
            ('step-2', 'pilates-run--sfbay--01', 'atlas_run', 'completed', TIMESTAMP '2026-11-30 10:02:00'),
            ('step-3', 'pilates-run--sfbay--01', 'activitysim_run', 'completed', TIMESTAMP '2026-11-30 10:03:00'),
            ('pilates-run--sfbay--02', NULL, 'pilates_orchestrator', 'failed', TIMESTAMP '2026-11-30 11:00:00')
            """
        )
        expected_prefix = query_expected_prefix_steps(
            SimpleNamespace(db=SimpleNamespace(connection=con)),
            "pilates-run--sfbay",
        )
    finally:
        con.close()

    assert expected_prefix == 3

    step2_body_called = False

    def _step1_body(**_: object) -> dict[str, object]:
        return {"result": "step1"}

    def _step2_body(**_: object) -> dict[str, object]:
        nonlocal step2_body_called
        step2_body_called = True
        return {"result": "step2-mutated"}

    supplied = StepCallInputs(inputs={})
    settings = SimpleNamespace(run=SimpleNamespace(resume_policy="strict"))
    workspace = SimpleNamespace(
        full_path=str(tmp_path),
        step_execution_counter=0,
        expected_prefix_steps=expected_prefix,
    )

    step1_def = StepDefinition(
        name="step_1",
        function=_step1_body,
        resolve_inputs=lambda **_: supplied,
        cache_options=lambda **_: CacheOptions(cache_hydration="metadata"),
        outputs=lambda **_: {},
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )
    step2_def = StepDefinition(
        name="step_2",
        function=_step2_body,
        resolve_inputs=lambda **_: supplied,
        cache_options=lambda **_: CacheOptions(cache_hydration="metadata"),
        outputs=lambda **_: {},
        project_outputs=lambda outputs, **_: outputs["result"],
        input_contract=_EXAMPLE_INPUT_CONTRACT,
    )

    # Step 1 replays as cache hit (does not invoke fn).
    hit_scenario = SimpleNamespace(
        coupler="coupler",
        tracker=None,
        run=lambda **kwargs: SimpleNamespace(outputs={"result": "cached-step1"}),
    )
    _, projected_step1 = execute_step(
        scenario=hit_scenario,
        definition=step1_def,
        settings=settings,
        state="state",
        workspace=workspace,
        stage="stage",
        year=None,
        iteration=None,
        phase=None,
        step_inputs=supplied,
    )
    assert projected_step1 == "cached-step1"
    assert workspace.step_execution_counter == 1

    # Step 2 suffers config mutation -> cache miss inside expected_prefix_steps=3.
    def _simulate_cache_miss(**kwargs: object) -> SimpleNamespace:
        kwargs["fn"]()
        return SimpleNamespace(outputs={"result": "unexpected"})

    miss_scenario = SimpleNamespace(
        coupler="coupler", tracker=None, run=_simulate_cache_miss
    )
    with pytest.raises(ScenarioDriftError, match="Strict-resume drift detected"):
        execute_step(
            scenario=miss_scenario,
            definition=step2_def,
            settings=settings,
            state="state",
            workspace=workspace,
            stage="stage",
            year=None,
            iteration=None,
            phase=None,
            step_inputs=supplied,
        )

    assert step2_body_called is False


def test_postprocessing_succeeds_without_workspace_iters_using_bound_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd
    import pilates.postprocessing.postprocessor as pp
    from pilates.workflows.steps.postprocessing import _postprocessing_callable

    ws_root = tmp_path / "workspace"
    ws_root.mkdir()
    bound_dir = tmp_path / "bound_artifacts"
    bound_dir.mkdir()

    # Create bound artifacts outside workspace/ITERS (ITERS does not exist).
    events_path = bound_dir / "0.events.parquet"
    pd.DataFrame({"time": [1.0], "type": ["actstart"], "person": ["1"]}).to_parquet(
        events_path
    )
    network_path = bound_dir / "network.csv.gz"
    pd.DataFrame({"linkId": [1]}).to_csv(network_path, index=False, compression="gzip")
    linkstats_path = bound_dir / "0.linkstats.csv.gz"
    pd.DataFrame({"link": [1], "volume": [10]}).to_csv(
        linkstats_path, index=False, compression="gzip"
    )
    households_path = bound_dir / "households.csv.gz"
    pd.DataFrame({"household_id": [1], "income": [50000]}).to_csv(
        households_path, index=False, compression="gzip"
    )
    persons_path = bound_dir / "persons.csv.gz"
    pd.DataFrame({"person_id": [1], "household_id": [1]}).to_csv(
        persons_path, index=False, compression="gzip"
    )
    plans_path = bound_dir / "plans.csv.gz"
    pd.DataFrame({"person_id": [1]}).to_csv(plans_path, index=False, compression="gzip")
    tours_path = bound_dir / "final_tours.csv.gz"
    pd.DataFrame({"person_id": [1], "tour_id": [10]}).to_csv(
        tours_path, index=False, compression="gzip"
    )
    trips_path = bound_dir / "final_trips.csv.gz"
    pd.DataFrame({"trip_id": [100], "person_id": [1], "tour_id": [10]}).to_csv(
        trips_path, index=False, compression="gzip"
    )
    usim_path = bound_dir / "usim_datastore.h5"
    with pd.HDFStore(str(usim_path), mode="w") as store:
        store.put("jobs", pd.DataFrame({"job_id": [1]}))
        store.put("blocks", pd.DataFrame({"block_id": ["060014001001000"]}))

    mep_folder = tmp_path / "mep_out"
    post_folder = tmp_path / "post_out"
    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay"),
        activitysim=SimpleNamespace(local_output_folder=str(ws_root / "asim_missing")),
        beam=SimpleNamespace(
            local_output_folder=str(ws_root / "beam_missing"),
            local_input_folder=str(ws_root / "beam_inputs_missing"),
            router_directory="r5",
        ),
        urbansim=SimpleNamespace(
            local_mutable_data_folder=str(ws_root / "usim_missing")
        ),
        postprocessing=SimpleNamespace(
            enabled=True,
            mep_output_folder=str(mep_folder),
            output_folder=str(post_folder),
            scenario_definitions=SimpleNamespace(
                name="test", lever="base", lever_position=0
            ),
        ),
    )
    workspace = SimpleNamespace(
        full_path=str(ws_root),
        get_asim_output_dir=lambda: ws_root / "asim_missing",
        get_beam_output_dir=lambda: ws_root / "beam_missing",
        get_usim_mutable_data_dir=lambda: ws_root / "usim_missing",
        get_postprocessing_output_dir=lambda: post_folder,
    )
    state = SimpleNamespace(
        forecast_year=2023, current_year=2023, iteration=0, inner_iter=0
    )

    assert not (
        ws_root / "beam_missing" / "sfbay" / "year-2023-iteration-0" / "ITERS"
    ).exists()

    # Verify _load_events_file and _read_asim_plans read from bound paths without ITERS/.
    loaded_events = pp._load_events_file(settings, 2023, 0, events_path=events_path)
    assert len(loaded_events) == 1
    loaded_plans = pp._read_asim_plans(
        settings,
        2023,
        0,
        households_path=households_path,
        persons_path=persons_path,
        tours_path=tours_path,
        trips_path=trips_path,
    )
    assert list(loaded_plans["trip_id"]) == [100]

    # Verify _postprocessing_callable threads bound paths to process_event_file and copy_outputs_to_mep.
    seen_event_kwargs: dict[str, object] = {}

    def _fake_process_event_file(*args: object, **kwargs: object) -> None:
        del args
        seen_event_kwargs.update(kwargs)

    monkeypatch.setattr(pp, "process_event_file", _fake_process_event_file)
    _postprocessing_callable(
        settings=settings,
        state=state,
        workspace=workspace,
        events_parquet=events_path,
        network=network_path,
        linkstats=linkstats_path,
        households=households_path,
        persons=persons_path,
        plans=plans_path,
        tours=tours_path,
        trips=trips_path,
        usim_datastore=usim_path,
    )

    assert seen_event_kwargs["events_path"] == events_path
    assert seen_event_kwargs["households_path"] == households_path
    assert seen_event_kwargs["persons_path"] == persons_path
    assert seen_event_kwargs["tours_path"] == tours_path
    assert seen_event_kwargs["trips_path"] == trips_path

    mep_year_dir = mep_folder / "2023"
    for expected_name in (
        "network.csv.gz",
        "linkstats.csv.gz",
        "households.csv.gz",
        "persons.csv.gz",
        "plans.csv.gz",
        "jobs.csv.gz",
        "blocks.csv.gz",
    ):
        assert (mep_year_dir / expected_name).exists(), f"Missing {expected_name}"
