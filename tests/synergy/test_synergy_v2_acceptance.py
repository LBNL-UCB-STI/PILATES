"""Acceptance tests for PILATES Synergy v2 native continuation, coupling, and cold handoff."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from consist.digest import digest_table
from popdelta import Population, PopulationStore
from synergy_schema.projections.core_to_demos.project import (
    materialize_core_to_demos_tables,
)
from synergy_schema.projections.engine import unpack_wide_to_core_facets

from pilates.synergy.config import SynergyConfig
from pilates.synergy.lineage import validate_transition_decomposition_payload
from pilates.synergy.steps import export_polaris_demand_step
from pilates.synergy.verify import verify_from_manifest, verify_synergy_demo
from pilates.synergy.workflow import run_synergy_workflow


def _write_synthetic_h5(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    h5_path = data_dir / "small_example_tables.h5"

    hh = pd.DataFrame(
        {
            "household_id": [1, 2, 3],
            "income": [80000.0, 50000.0, 120000.0],
            "lcm_county_id": ["06055", "06055", "06055"],
            "job_industry": [11, 22, 33],
            "job_occupation": [1, 2, 3],
            "not_met_area": [0, 1, 0],
        }
    ).set_index("household_id")

    p = pd.DataFrame(
        {
            "person_id": [101, 102, 201, 301],
            "household_id": [1, 1, 2, 3],
            "age": [35, 14, 42, 28],
            "sex": [1, 2, 2, 1],
            "person_sex": ["male", "female", "female", "male"],
            "edu": [21, 9, 18, 22],
            "student": [0, 1, 0, 0],
            "worker": [1, 0, 0, 1],
            "earning": [80000.0, 0.0, 0.0, 120000.0],
            "MAR": [1, 5, 1, 5],
            "relate": [0, 2, 0, 0],
            "race_id": [1, 1, 2, 1],
            "hispanic": [0, 0, 0, 1],
        }
    ).set_index("person_id")

    hh.to_hdf(h5_path, key="households", mode="w")
    p.to_hdf(h5_path, key="persons", mode="a")
    return h5_path


def _write_synthetic_configs(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    for year in (2011, 2012):
        (config_dir / f"demos_config_{year}.toml").write_text(
            f"base_year = {year - 1}\nforecast_year = {year}\n",
            encoding="utf-8",
        )


def _fake_execute_demos_container(
    config_dir: Path,
    data_input_dir: Path,
    staged_dir: Path,
    demos_out_dir: Path,
    config_name: str,
    demos_image: str,
) -> None:
    del config_dir, data_input_dir, demos_image
    forecast_year = 2011 if "2011" in config_name else 2012
    base_year = forecast_year - 1

    in_dir = staged_dir / f"pop_{base_year}"
    hh = pd.read_parquet(in_dir / "households.parquet")
    p = pd.read_parquet(in_dir / "persons.parquet")

    # Assert native columns survived into DEMOS staging
    for native_col in (
        "lcm_county_id",
        "job_industry",
        "job_occupation",
        "not_met_area",
    ):
        assert native_col in hh.columns, (
            f"Missing native column {native_col} in {in_dir}"
        )

    p = p.copy()
    p["age"] = p["age"] + 1

    if forecast_year == 2011:
        # Person 201 enters employment
        p.loc[p["person_id"] == 201, "worker"] = 1
        p.loc[p["person_id"] == 201, "earning"] = 45000.0
        # Add 1 new household + 1 new employed person
        new_hh = pd.DataFrame(
            {
                "household_id": [4],
                "income": [65000.0],
                "lcm_county_id": ["06055"],
                "job_industry": [44],
                "job_occupation": [4],
                "not_met_area": [0],
            }
        )
        new_p = pd.DataFrame(
            {
                "person_id": [401],
                "household_id": [4],
                "age": [25],
                "sex": [2],
                "person_sex": ["female"],
                "edu": [21],
                "student": [0],
                "worker": [1],
                "earning": [65000.0],
                "MAR": [5],
                "relate": [0],
                "race_id": [1],
                "hispanic": [0],
            }
        )
        hh = pd.concat([hh, new_hh], ignore_index=True)
        p = pd.concat([p, new_p], ignore_index=True)
    elif forecast_year == 2012:
        # Person 301 exits employment
        p.loc[p["person_id"] == 301, "worker"] = 0
        p.loc[p["person_id"] == 301, "earning"] = 0.0
        # Add 1 new household + 1 new employed person
        new_hh = pd.DataFrame(
            {
                "household_id": [5],
                "income": [70000.0],
                "lcm_county_id": ["06055"],
                "job_industry": [55],
                "job_occupation": [5],
                "not_met_area": [1],
            }
        )
        new_p = pd.DataFrame(
            {
                "person_id": [501],
                "household_id": [5],
                "age": [29],
                "sex": [1],
                "person_sex": ["male"],
                "edu": [21],
                "student": [0],
                "worker": [1],
                "earning": [70000.0],
                "MAR": [5],
                "relate": [0],
                "race_id": [2],
                "hispanic": [0],
            }
        )
        hh = pd.concat([hh, new_hh], ignore_index=True)
        p = pd.concat([p, new_p], ignore_index=True)

    out_dir = demos_out_dir / f"year_{forecast_year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    hh.to_parquet(out_dir / "households.parquet", index=False)
    p.to_parquet(out_dir / "persons.parquet", index=False)


def _setup_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "ws"
) -> SynergyConfig:
    data_dir = tmp_path / "data_input"
    config_dir = tmp_path / "config"
    _write_synthetic_h5(data_dir)
    _write_synthetic_configs(config_dir)
    monkeypatch.setattr(
        "pilates.synergy.steps._execute_demos_container",
        _fake_execute_demos_container,
    )
    return SynergyConfig(
        workspace_dir=tmp_path / name,
        data_input_dir=data_dir,
        config_dir=config_dir,
        random_seed=100,
    )


def test_native_continuity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_native")
    ws = run_synergy_workflow(cfg)

    for year in (2010, 2011, 2012):
        hh_native_path = (
            ws / "checkpoints" / f"y{year}" / "demos_native" / "households.parquet"
        )
        p_native_path = (
            ws / "checkpoints" / f"y{year}" / "demos_native" / "persons.parquet"
        )
        assert hh_native_path.is_file()
        assert p_native_path.is_file()

        hh_native = pd.read_parquet(hh_native_path)
        assert (hh_native["lcm_county_id"] == "06055").all()
        for col in ("job_industry", "job_occupation", "not_met_area"):
            assert col in hh_native.columns

    # Verify core_to_demos fallback also preserves county_fips -> lcm_county_id == "06055"
    store = PopulationStore(ws / "population")
    pop_2012 = store.play_commits(upto="year_2012")
    facets, _ = unpack_wide_to_core_facets(
        pa.Table.from_pandas(pop_2012.table("households"), preserve_index=False),
        pa.Table.from_pandas(pop_2012.table("persons"), preserve_index=False),
    )
    demos_rt = materialize_core_to_demos_tables(facets)
    hh_rt = demos_rt["households"].to_pandas()
    assert (hh_rt["lcm_county_id"] == "06055").all()


def test_tenure_noninterference_and_explicit_departure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_on = _setup_env(tmp_path, monkeypatch, "ws_on")
    cfg_on.enable_tenure = True
    ws_on = run_synergy_workflow(cfg_on)

    cfg_off = SynergyConfig(
        workspace_dir=tmp_path / "ws_off",
        data_input_dir=cfg_on.data_input_dir,
        config_dir=cfg_on.config_dir,
        enable_tenure=False,
        random_seed=100,
    )
    ws_off = run_synergy_workflow(cfg_off)

    store_on = PopulationStore(ws_on / "population")
    store_off = PopulationStore(ws_off / "population")

    for member in ("year_2011", "year_2012"):
        pop_on = store_on.play_commits(upto=member)
        pop_off = store_off.play_commits(upto=member)
        assert digest_table(pop_on.table("persons"), profile="ctd2") == digest_table(
            pop_off.table("persons"), profile="ctd2"
        )
        assert digest_table(pop_on.table("households"), profile="ctd2") == digest_table(
            pop_off.table("households"), profile="ctd2"
        )

    # Explicit departure: populate vehicles in a copied store, omit "vehicles" at demand export
    veh_store_dir = tmp_path / "pop_with_vehicles"
    shutil.copytree(ws_on / "population", veh_store_dir)
    veh_store = PopulationStore(veh_store_dir)
    base_pop = veh_store.play_commits(upto="tenure_2012")
    pop_with_veh = Population(
        households=base_pop.table("households"),
        persons=base_pop.table("persons"),
        vehicles=pd.DataFrame(
            {
                "household_id": pd.Series([1, 2], dtype="int64[pyarrow]"),
                "vehicle_id": pd.Series([1, 1], dtype="int64[pyarrow]"),
                "type_id": pd.Series([1, 2], dtype="int32[pyarrow]"),
            }
        ),
    )

    omit_sqlite = tmp_path / "omit_Demand.sqlite"
    omit_diag_dir = tmp_path / "omit_diag"
    export_polaris_demand_step(
        population=pop_with_veh,
        sqlite_out_path=omit_sqlite,
        diagnostics_dir=omit_diag_dir,
        omit_facets=("vehicles",),
    )

    diag_payload = json.loads(
        (omit_diag_dir / "polaris_demand.json").read_text(encoding="utf-8")
    )
    assert diag_payload["facet_selection"]["departed_facets"] == ["vehicles"]

    baseline_sqlite = ws_on / "checkpoints" / "y2012" / "Demand.sqlite"
    with sqlite3.connect(baseline_sqlite) as con_base, sqlite3.connect(
        omit_sqlite
    ) as con_omit:
        for tbl in ("Household", "Person", "Vehicle"):
            df_base = pd.read_sql_query(f'SELECT * FROM "{tbl}"', con_base)
            df_omit = pd.read_sql_query(f'SELECT * FROM "{tbl}"', con_omit)
            assert digest_table(df_base, profile="ctd2") == digest_table(
                df_omit, profile="ctd2"
            )


def test_explicit_tenure_augmentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_tenure")
    ws = run_synergy_workflow(cfg)

    store = PopulationStore(ws / "population")
    for delta_name in ("2_tenure_2010", "4_tenure_2011", "6_tenure_2012"):
        manifest = json.loads(
            (store.deltas_path / delta_name / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        tables: dict[str, Any] = manifest["tables"]
        assert set(tables.keys()) == {"households", "persons"}
        for table_name, expected_col in (
            ("households", "time_in_home"),
            ("persons", "time_in_job"),
        ):
            cols_modified: list[str] = []
            for op in tables[table_name]:
                for op_body in op.values():
                    if isinstance(op_body, dict) and "columns" in op_body:
                        cols_modified.extend(op_body["columns"])
            assert cols_modified == [expected_col], (
                f"{delta_name}.{table_name} modified unexpected columns {cols_modified}"
            )

    # Non-workers carry NULL time_in_job in Core; new workers/households reset to 0.0
    p_2010 = (
        store.play_commits(upto="tenure_2010").table("persons").set_index("person_id")
    )
    assert pd.isna(p_2010.loc[102, "time_in_job"])
    assert pd.isna(p_2010.loc[201, "time_in_job"])
    assert pd.notna(p_2010.loc[101, "time_in_job"])

    pop_2011 = store.play_commits(upto="tenure_2011")
    hh_2011 = pop_2011.table("households").set_index("household_id")
    p_2011 = pop_2011.table("persons").set_index("person_id")
    assert hh_2011.loc[4, "time_in_home"] == 0.0
    assert p_2011.loc[201, "time_in_job"] == 0.0
    assert p_2011.loc[401, "time_in_job"] == 0.0
    assert pd.isna(p_2011.loc[102, "time_in_job"])

    pop_2012 = store.play_commits(upto="tenure_2012")
    hh_2012 = pop_2012.table("households").set_index("household_id")
    p_2012 = pop_2012.table("persons").set_index("person_id")
    assert hh_2012.loc[5, "time_in_home"] == 0.0
    assert p_2012.loc[501, "time_in_job"] == 0.0
    assert pd.isna(p_2012.loc[301, "time_in_job"])
    assert pd.isna(p_2012.loc[102, "time_in_job"])


def test_cold_handoff_without_consist_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_cold")
    ws = run_synergy_workflow(cfg)

    cold_dir = tmp_path / "cold_handoff"
    shutil.copytree(ws / "population", cold_dir / "population")
    shutil.copytree(
        ws / "checkpoints" / "y2012",
        cold_dir / "checkpoints" / "y2012",
        ignore=shutil.ignore_patterns("demos_native"),
    )
    shutil.copytree(ws / "outputs" / "summaries", cold_dir / "outputs" / "summaries")

    assert not (cold_dir / ".consist").exists()
    assert not (cold_dir / "checkpoints" / "y2012" / "demos_native").exists()

    assert verify_from_manifest(cold_dir) is True
    assert (
        verify_from_manifest(ws / "registry", alias="demos-tenure-demo/y2012") is True
    )

    receipts_raw = (
        cold_dir / "checkpoints" / "y2012" / "manifest.receipts.json"
    ).read_text(encoding="utf-8")
    assert str(ws) not in receipts_raw
    assert "/Users/" not in receipts_raw
    receipts = json.loads(receipts_raw)
    verifiers = {r["verifier"] for r in receipts["receipts"]}
    assert "consist.builtin" in verifiers
    assert "synergy_schema.conformance" in verifiers

    lineage = json.loads(
        (cold_dir / "checkpoints" / "y2012" / "realization_lineage.json").read_text(
            encoding="utf-8"
        )
    )
    assert lineage["schema_version"] == "synergy.lineage.v1"
    assert lineage["packing_profile"] == "synergy.core.wide.v1"
    assert len(lineage["commits"]) == 6
    for commit in lineage["commits"]:
        assert commit["logical_digests"]["persons"].startswith("ctd2:")
        assert commit["logical_digests"]["households"].startswith("ctd2:")
    assert set(lineage["projections"].keys()) == {
        "demos_to_core",
        "core_to_polaris_tenure",
        "core_to_polaris_demand",
    }
    assert lineage["projections"]["demos_to_core"]["implementation_version"] == "0.1.0"
    assert set(lineage["demand_sqlite_table_digests"].keys()) == {
        "Household",
        "Person",
        "Vehicle",
    }


def test_transition_decomposition_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_decomp")
    ws = run_synergy_workflow(cfg)

    json_path = ws / "outputs" / "summaries" / "transition_decomposition_2010_2012.json"
    md_path = ws / "outputs" / "summaries" / "transition_decomposition_2010_2012.md"
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["accounting_verified"] is True
    assert validate_transition_decomposition_payload(payload) == []

    evidence_kinds = {row["evidence_kind"] for row in payload["rows"]}
    assert {
        "observed_model_flag",
        "entity_set_diff",
        "initialization_policy",
        "projection_default",
    } <= evidence_kinds

    county_only_rows = [
        row for row in payload["rows"] if row["transition_category"] == "county_only_hh"
    ]
    assert len(county_only_rows) == 2
    assert all(row["observed_count"] > 0 for row in county_only_rows)

    hh_hazard_rows = [
        row
        for row in payload["rows"]
        if row["transition_category"] == "household_relocation_hazard_reset"
    ]
    assert len(hh_hazard_rows) == 2
    assert all(row["eligible_count"] > 0 for row in hh_hazard_rows)

    md_text = md_path.read_text(encoding="utf-8")
    assert "> **Scope:**" in md_text
    assert "> **Demand boundary defaults:**" in md_text
    assert "| Year | Domain | Transition Category |" in md_text


def test_delete_consist_and_restart_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_restart")
    ws = run_synergy_workflow(cfg)

    # Delete .consist/ completely and restart from existing population/ and checkpoints/
    shutil.rmtree(ws / ".consist")
    assert not (ws / ".consist").exists()

    ws_restarted = run_synergy_workflow(cfg)
    lineage = json.loads(
        (ws_restarted / "checkpoints" / "y2012" / "realization_lineage.json").read_text(
            encoding="utf-8"
        )
    )
    expected_seeds = {
        "2_tenure_2010": 100,
        "3_year_2011": 100,
        "4_tenure_2011": 2111,
        "5_year_2012": 100,
        "6_tenure_2012": 2112,
    }
    non_genesis = [
        c for c in lineage["commits"] if c["delta_name"] != "1_initial_commit"
    ]
    assert len(non_genesis) == 5
    for commit in non_genesis:
        assert commit["model_name"] is not None
        assert commit["random_seed"] == expected_seeds[commit["delta_name"]]

    assert verify_synergy_demo(ws_restarted, config=cfg) is True
    assert verify_from_manifest(ws_restarted) is True


def test_no_tenure_non_2012_chain_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env(tmp_path, monkeypatch, "ws_no_tenure_2011")
    cfg.enable_tenure = False
    cfg.year_chain = ((2010, 2011),)

    ws = run_synergy_workflow(cfg)
    assert verify_from_manifest(ws) is True
    assert verify_synergy_demo(ws, config=cfg) is True

    lineage = json.loads(
        (ws / "checkpoints" / "y2011" / "realization_lineage.json").read_text(
            encoding="utf-8"
        )
    )
    assert "core_to_polaris_tenure" not in lineage["projections"]


def test_verify_from_manifest_never_imports_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast
    import consist
    from pilates.synergy import verify_from_manifest

    cfg = _setup_env(tmp_path, monkeypatch, "ws_cold_no_tracker")
    ws = run_synergy_workflow(cfg)
    cold_dir = tmp_path / "cold_no_tracker"
    shutil.copytree(ws / "population", cold_dir / "population")
    shutil.copytree(
        ws / "checkpoints" / "y2012",
        cold_dir / "checkpoints" / "y2012",
        ignore=shutil.ignore_patterns("demos_native"),
    )
    shutil.copytree(ws / "outputs" / "summaries", cold_dir / "outputs" / "summaries")

    # Verify lineage.py and verify.py (outside verify_synergy_demo) never import Tracker at runtime.
    synergy_dir = Path(__file__).resolve().parents[2] / "pilates" / "synergy"
    lineage_tree = ast.parse((synergy_dir / "lineage.py").read_text(encoding="utf-8"))
    for node in lineage_tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "consist":
            assert all(alias.name != "Tracker" for alias in node.names)

    verify_tree = ast.parse((synergy_dir / "verify.py").read_text(encoding="utf-8"))
    for node in verify_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "verify_synergy_demo":
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.ImportFrom) and child.module == "consist":
                assert all(alias.name != "Tracker" for alias in child.names)

    def _forbid_tracker(*args: object, **kwargs: object) -> object:
        raise AssertionError(
            "verify_from_manifest must not instantiate consist.Tracker"
        )

    monkeypatch.setattr(consist, "Tracker", _forbid_tracker)
    assert verify_from_manifest(cold_dir) is True


def test_three_way_noninterference_script_mock(tmp_path: Path) -> None:
    import sys

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from synergy_noninterference_check import run_noninterference_check

    out_dir = tmp_path / "noninterference_out"
    report = run_noninterference_check(out_dir, mock=True)
    assert report["noninterference_verified"] is True
    assert report["tenure_coupling_reaches_demand_sqlite"] is True
    assert (out_dir / "noninterference_comparison.json").is_file()
    assert (out_dir / "noninterference_comparison.md").is_file()
