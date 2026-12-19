from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd
import pytest
from consist import Artifact, Run, RunResult

from pilates.synergy.config import SynergyConfig
from pilates.synergy.steps import (
    commit_run_outputs,
    demos_inputs,
    read_parquet_table,
    stage_parquet_from_popdelta,
)


class DummyPopulation:
    def __init__(self, persons: pd.DataFrame, households: pd.DataFrame) -> None:
        self._persons = persons
        self._households = households

    def table(self, name: str) -> pd.DataFrame:
        if name == "persons":
            return self._persons
        if name == "households":
            return self._households
        raise KeyError(name)


class DummyStore:
    def __init__(self, tmp_path: Path, pop: DummyPopulation) -> None:
        self.path = tmp_path / "popdelta_store"
        self.deltas_path = self.path / "deltas"
        self.deltas_path.mkdir(parents=True, exist_ok=True)
        self.pop = pop
        self._deltas: list[str] = ["1_initial_commit"]
        self._current_delta_name: str | None = None
        self._delta_counter = 1

        # Write genesis manifest
        init_delta = self.deltas_path / "1_initial_commit"
        init_delta.mkdir(parents=True, exist_ok=True)
        (init_delta / "manifest.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "persons_digest": "init_p",
                        "households_digest": "init_hh",
                    }
                }
            )
        )

    def delta_names(self) -> list[str]:
        return list(self._deltas)

    def play_commits(self, upto: str) -> DummyPopulation:
        return self.pop

    def create_delta(self, name: str, metadata: dict[str, Any] | None = None) -> Path:
        self._delta_counter += 1
        dir_name = f"{self._delta_counter}_{name}"
        self._deltas.append(dir_name)
        delta_dir = self.deltas_path / dir_name
        delta_dir.mkdir(parents=True, exist_ok=True)
        (delta_dir / "manifest.json").write_text(
            json.dumps({"metadata": metadata or {}})
        )
        self._current_delta_name = dir_name
        return delta_dir

    def add_to_current_delta(self, table_name: str, **kwargs: Any) -> None:
        pass

    def commit_current_delta(self) -> DummyPopulation:
        return self.pop


def test_read_parquet_table(tmp_path: Path) -> None:
    p_path = tmp_path / "persons.parquet"
    df = pd.DataFrame({"person_id": [1, 2], "age": [30, 45]})
    df.to_parquet(p_path, index=False)

    loaded = read_parquet_table(p_path, id_col="person_id")
    assert list(loaded.columns) == ["person_id", "age"]
    assert len(loaded) == 2

    hh_path = tmp_path / "households.parquet"
    hh_df = pd.DataFrame(
        {"income": [50000.0, 60000.0]},
        index=pd.Index([10.0, 20.0], name="household_id"),
    )
    hh_df.to_parquet(hh_path)

    loaded_hh = read_parquet_table(hh_path, id_col="household_id")
    assert list(loaded_hh.columns) == ["household_id", "income"]
    assert loaded_hh["household_id"].dtype == "int64"


def test_demos_inputs(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "demos_config_2011.toml"
    cfg_file.touch()

    data_dir = tmp_path / "data" / "small_example"
    data_dir.mkdir(parents=True)
    relmap = data_dir / "relmap_06197001.csv"
    relmap.touch()
    h5_file = data_dir / "small_example_tables.h5"
    h5_file.touch()  # Should be excluded from demos_inputs

    inputs = demos_inputs(cfg_dir, data_dir, "demos_config_2011.toml")
    assert "config" in inputs
    assert inputs["config"] == cfg_file
    assert "relmap_06197001.csv" in inputs
    assert "small_example_tables.h5" not in inputs


def test_stage_parquet_from_popdelta(tmp_path: Path) -> None:
    p_df = pd.DataFrame({"person_id": [101, 102], "age": [20, 25]})
    hh_df = pd.DataFrame({"household_id": [1, 2], "income": [50000, 75000]})
    pop = DummyPopulation(p_df, hh_df)
    store = DummyStore(tmp_path, pop)

    dest_dir = tmp_path / "staged" / "pop_2010"
    digests = stage_parquet_from_popdelta(store, "1_initial_commit", dest_dir)

    assert (dest_dir / "persons.parquet").is_file()
    assert (dest_dir / "households.parquet").is_file()
    assert "input_persons_digest" in digests
    assert "input_households_digest" in digests
    assert digests["input_persons_digest"].startswith("ctd2:")


def test_commit_run_outputs_new(tmp_path: Path) -> None:
    p_df = pd.DataFrame({"person_id": [101, 102], "time_in_job": [2.0, 3.0]})
    hh_df = pd.DataFrame({"household_id": [1, 2], "time_in_home": [5.0, 1.0]})
    p_file = tmp_path / "p_out.parquet"
    hh_file = tmp_path / "hh_out.parquet"
    p_df.to_parquet(p_file, index=False)
    hh_df.to_parquet(hh_file, index=False)

    pop = DummyPopulation(p_df, hh_df)
    store = DummyStore(tmp_path, pop)
    run_result = RunResult(
        run=Run(id="run_abc", model_name="test", config_hash="", git_hash=""),
        outputs={
            "persons": Artifact(key="persons", uri=str(p_file), driver="parquet"),
            "households": Artifact(
                key="households", uri=str(hh_file), driver="parquet"
            ),
        },
    )

    committed_name = commit_run_outputs(
        store, "tenure_2010", run_result, column_action="add"
    )
    assert committed_name == "tenure_2010"
    assert "2_tenure_2010" in store.delta_names()

    # Manifest should have digests
    manifest = json.loads(
        (store.deltas_path / "2_tenure_2010" / "manifest.json").read_text()
    )
    assert "persons_digest" in manifest["metadata"]
    assert "households_digest" in manifest["metadata"]


def test_run_synergy_workflow_checks_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pilates.synergy.workflow import run_synergy_workflow

    def mock_check() -> None:
        raise ImportError(
            "Missing required PILATES Synergy dependencies: popdelta, polaris_tenure."
        )

    monkeypatch.setattr(
        "pilates.synergy.workflow.check_synergy_dependencies", mock_check
    )

    cfg = SynergyConfig(workspace_dir=tmp_path / "ws")
    with pytest.raises(
        ImportError, match="Missing required PILATES Synergy dependencies"
    ):
        run_synergy_workflow(cfg)


def test_run_synergy_workflow_missing_base_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pilates.synergy.workflow import run_synergy_workflow

    monkeypatch.setattr(
        "pilates.synergy.workflow.check_synergy_dependencies", lambda: None
    )
    cfg = SynergyConfig(
        workspace_dir=tmp_path / "ws",
        data_input_dir=tmp_path / "nonexistent_data",
    )
    with pytest.raises(FileNotFoundError, match="DEMOS base tables not found"):
        run_synergy_workflow(cfg)


def test_execute_demos_container_resolves_relative_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pilates.synergy.steps import _execute_demos_container

    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        captured_cmds.append(cmd)

    monkeypatch.setattr("pilates.synergy.steps.subprocess.run", fake_run)
    _execute_demos_container(
        config_dir=Path("rel_cfg"),
        data_input_dir=Path("rel_data"),
        staged_dir=Path("rel_staged"),
        demos_out_dir=Path("rel_staged/demos_out"),
        config_name="demos_config_2011.toml",
        demos_image="zaneedell/demos:parquet-io",
    )

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    volume_args = [cmd[i + 1] for i, token in enumerate(cmd) if token == "-v"]
    assert len(volume_args) == 4
    for mount in volume_args:
        host_path, _container_path = mount.split(":", 1)
        assert Path(host_path).is_absolute()
