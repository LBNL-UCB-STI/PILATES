from pathlib import Path

import pytest
import yaml

from pilates.config.models import resolve_config_dict, validate_config
from pilates.sphere import SphereRunner
from pilates.workflows import orchestrator
from pilates.workflows.artifact_keys import (
    IMPACTS_EXPOSURE_TABLE,
    IMPACTS_POPULATION_TABLE,
    USIM_POPULATION_SOURCE_H5,
)
from pilates.workflows.consist_metadata import build_step_consist_kwargs
from pilates.workflows.dry_run import plan_pilates
from pilates.workflows.sim_state import LandUseState, SimState
from pilates.workflows.steps.sphere import _BASELINE_OUTCOME_COLUMNS, validate_sphere
from pilates.workspace import Workspace
from scripts.run_impacts_container_smoke import FIXTURE
from tests.test_impacts_scaffold import BREATHE_SETTINGS, _make_state


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPACTS_INMAP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BEAM_MEMORY", "6g")
    monkeypatch.setenv("BEAM_EXTRA_JVM_ARGS", "")
    rates = tmp_path / "rates.csv"
    rates.write_text(",".join(sorted(_BASELINE_OUTCOME_COLUMNS)) + "\n")
    config = resolve_config_dict(BREATHE_SETTINGS)
    config["run"]["models"]["sphere"] = "sphere"
    config["infrastructure"]["container_manager"] = "docker"
    config["infrastructure"]["docker_images"]["sphere"] = "sphere:test"
    config["sphere"] = {"baseline_outcomes_file": str(rates)}
    config["postprocessing"] = None
    return config


@pytest.mark.parametrize("impacts", ["impacts", None])
@pytest.mark.parametrize("sphere", ["sphere", None])
def test_sphere_runs_last_and_only_with_impacts(config, impacts, sphere):
    config["run"]["models"].update(impacts=impacts, sphere=sphere)
    steps = plan_pilates(validate_config(config)).steps
    names = [step.step_name for step in steps]
    assert ("sphere_run" in names) == bool(impacts and sphere)
    assert ("impacts_postsim" in names) == bool(impacts)
    if impacts and sphere:
        assert names[-2:] == ["impacts_postsim", "sphere_run"]
        for key in (IMPACTS_EXPOSURE_TABLE, IMPACTS_POPULATION_TABLE):
            assert steps[-1].inputs[key] == steps[-2].step_id
        assert USIM_POPULATION_SOURCE_H5 in steps[-1].inputs


@pytest.mark.parametrize(
    ("section", "update", "message"),
    [
        ("impacts", {"pipeline_postsim": {"exposure": False}}, "exposure"),
        ("run", {"region": "seattle"}, "sfbay"),
        (
            "sphere",
            {"baseline_outcomes_file": "$SPHERE_UNSET_FILE"},
            "resolve to a path",
        ),
    ],
)
def test_invalid_sphere_settings_are_rejected(config, section, update, message):
    config[section].update(update)
    with pytest.raises(ValueError, match=message):
        validate_config(config)


def test_unusable_rates_stop_the_run_before_any_model(config, tmp_path, monkeypatch):
    settings = validate_config(config)
    validate_sphere(settings)
    rates = Path(settings.sphere.baseline_outcomes_file)
    monkeypatch.setattr(
        orchestrator, "execute_step", lambda **_: pytest.fail("A model was started")
    )
    monkeypatch.setattr(
        orchestrator, "validate_impacts_exposure_population", lambda **_: None
    )

    def run():
        orchestrator._run_supply_demand_loop(
            scenario=None,
            settings=settings,
            state=_make_state(settings, forecast_year=2018),
            workspace=Workspace(settings, str(tmp_path), "run"),
            sim_state=SimState(land_use=LandUseState()),
            year=2018,
        )

    rates.write_text("geoid\n")
    with pytest.raises(ValueError, match="missing columns"):
        run()
    rates.unlink()
    with pytest.raises(FileNotFoundError, match="baseline outcomes"):
        run()


@pytest.mark.parametrize("reference", ["file", "folder", None])
def test_runner_mounts_inputs_read_only(config, tmp_path, monkeypatch, reference):
    settings = validate_config(config)
    workspace = Workspace(settings, str(tmp_path / "work"), "run")
    table = tmp_path / "table.parquet"
    table.touch()
    baseline = tmp_path / "baseline.parquet"
    baseline.touch()
    inputs = {
        "concentrations": table,
        "urbansim_h5": FIXTURE / "population/model_data_2018.h5",
        "baseline_outcomes": Path(settings.sphere.baseline_outcomes_file),
        "reference_concentrations": {"file": baseline, "folder": tmp_path}.get(
            reference
        ),
    }
    calls = []
    monkeypatch.setattr(
        SphereRunner,
        "run_container",
        staticmethod(lambda **kwargs: calls.append(kwargs) or True),
    )
    state = _make_state(settings, forecast_year=2018)
    outputs = SphereRunner("sphere_run", state).run(inputs, workspace)

    assert [call["command"].split()[0] for call in calls] == [
        "derive_settings_from_pilates",
        "sphere",
    ]
    volumes = dict(calls[1]["volumes"])
    assert volumes.pop(workspace.full_path)["mode"] == "rw"
    assert {volume["mode"] for volume in volumes.values()} == {"ro"}
    bridge = yaml.safe_load((outputs.output_dir / "pilates_bridge.yaml").read_text())
    assert set(bridge["sphere"]["inputs"].values()) == {
        volume["bind"] for volume in volumes.values()
    }
    assert ("reference_concentrations" in bridge["sphere"]["inputs"]) == (
        reference == "file"
    )
    assert bridge["run"]["start_year"] == 2018

    monkeypatch.setattr(SphereRunner, "run_container", staticmethod(lambda **_: False))
    with pytest.raises(RuntimeError, match="SPHERE container failed"):
        SphereRunner("sphere_run", state).run(inputs, workspace)


def test_cache_identity_uses_image_and_settings(config):
    original = build_step_consist_kwargs("sphere_run", validate_config(config))
    config["infrastructure"]["docker_images"]["sphere"] = "sphere:other"
    config["sphere"]["n_sim"] = 5
    updated = build_step_consist_kwargs("sphere_run", validate_config(config))
    assert original["config"]["container_image"] == "sphere:test"
    assert updated["config"]["container_image"] == "sphere:other"
    assert updated["config"]["n_sim"] == 5
