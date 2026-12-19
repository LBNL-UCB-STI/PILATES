from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from pilates.synergy.verify import (
    producer_run_meta,
    spine_integrity,
    verify_synergy_demo,
)


class DummyRun:
    def __init__(
        self, model_name: str = "demos_simulate_2011", status: str = "success"
    ) -> None:
        self.model_name = model_name
        self.status = status


class DummyTracker:
    def __init__(self, runs: dict[str, DummyRun] | None = None) -> None:
        self._runs = runs or {}

    def get_run(self, run_id: str) -> DummyRun | None:
        return self._runs.get(run_id)


class DummyStore:
    def __init__(self, deltas_path: Path, deltas: list[str]) -> None:
        self.deltas_path = deltas_path
        self._deltas = deltas

    def delta_names(self) -> list[str]:
        return list(self._deltas)


def test_producer_run_meta() -> None:
    tracker = DummyTracker({"run_123": DummyRun("test_model", "COMPLETED")})

    res1 = producer_run_meta(tracker, "<unknown>")
    assert res1["run_id"] == "<unknown>"
    assert res1["executor"] == "<unknown>"

    res2 = producer_run_meta(tracker, "run_123")
    assert res2["run_id"] == "run_123"
    assert res2["executor"] == "test_model (COMPLETED)"

    res3 = producer_run_meta(tracker, "missing_run")
    assert res3["run_id"] == "missing_run"
    assert res3["executor"] == "<run not in ledger>"


def test_verify_synergy_demo_empty_dir(tmp_path: Path) -> None:
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    ok = verify_synergy_demo(workspace_dir=empty_ws)
    assert ok is False


def test_spine_integrity_detects_mismatch(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    staged_dir = ws / ".consist" / "staged" / "pop_2010"
    staged_dir.mkdir(parents=True)
    p_df = pd.DataFrame({"person_id": [1, 2], "age": [30, 40]})
    hh_df = pd.DataFrame({"household_id": [10], "income": [80000]})
    p_df.to_parquet(staged_dir / "persons.parquet", index=False)
    hh_df.to_parquet(staged_dir / "households.parquet", index=False)

    deltas_path = ws / "population" / "deltas"
    delta_dir = deltas_path / "2_tenure_2010"
    delta_dir.mkdir(parents=True)
    (delta_dir / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "persons_digest": "ctd2:sha256:different_hash",
                    "households_digest": "ctd2:sha256:different_hh",
                }
            }
        )
    )

    store = DummyStore(deltas_path, ["2_tenure_2010"])
    failures: list[str] = []
    spine_integrity(
        store,
        staged_root=ws / ".consist" / "staged",
        failures=failures,
        check_pairs=((2010, "tenure_2010"),),
    )
    assert len(failures) == 1
    assert "spine integrity: staged pop_2010/ != tenure_2010 state" in failures[0]
