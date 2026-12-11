"""Pure Consist step functions and ledger integration for PILATES Synergy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
from consist import RunResult, define_step
from consist.digest import digest_table

from pilates.synergy.workarounds import (
    EMPTY_VEHICLES,
    check_synergy_dependencies,
    delta_name_for,
    project_demos_to_polaris_tenure_fallback,
    verify_manifest_digests,
)

# Optional dependencies imported lazily or guarded
try:
    from popdelta import Population, PopulationStore
except ImportError:
    Population = None  # type: ignore[assignment,misc]
    PopulationStore = None  # type: ignore[assignment,misc]

try:
    from polaris_tenure import (
        check_home_location_change,
        check_work_location_change,
        estimate_time_in_home,
        estimate_time_in_job,
    )
except ImportError:
    check_home_location_change = None  # type: ignore[assignment]
    check_work_location_change = None  # type: ignore[assignment]
    estimate_time_in_home = None  # type: ignore[assignment]
    estimate_time_in_job = None  # type: ignore[assignment]

try:
    from synergy_schema.pipeline.polaris_tenure_projection import (
        DEFAULT_TENURE_CONTRACT_PATH,
        DEFAULT_TENURE_SCHEMA_PATH,
        project_demos_to_polaris_tenure,
    )
except ImportError:
    DEFAULT_TENURE_CONTRACT_PATH = Path("/nonexistent/contract.yaml")
    DEFAULT_TENURE_SCHEMA_PATH = Path("/nonexistent/schema.yaml")
    project_demos_to_polaris_tenure = project_demos_to_polaris_tenure_fallback  # type: ignore[assignment]


def read_demos_h5_table(h5_path: Path, key: str, id_col: str) -> pd.DataFrame:
    """Read initial base table from PyTables HDF5, ensuring primary key is a column."""
    df = pd.read_hdf(h5_path, key=key)
    return df.reset_index(names=id_col) if id_col not in df.columns else df


def read_parquet_table(parquet_path: Path, id_col: str) -> pd.DataFrame:
    """Read a Parquet table, ensuring its primary key is a regular int64 column."""
    df = pd.read_parquet(parquet_path)
    if id_col not in df.columns:
        df = df.reset_index(names=id_col)
    if df[id_col].dtype != np.int64:
        df[id_col] = df[id_col].astype(np.int64)
    return df


# [Without Consist] demos_inputs() is unnecessary; nothing tracks calibration CSVs/TOMLs.
def demos_inputs(
    config_dir: Path, data_input_dir: Path, config_name: str
) -> Dict[str, Path]:
    """Config and calibration files tracked as DEMOS inputs."""
    inputs: dict[str, Path] = {"config": config_dir / config_name}
    if data_input_dir.is_dir():
        for p in sorted(data_input_dir.rglob("*")):
            if (
                p.is_file()
                and not p.name.startswith(".")
                and p.name != "small_example_tables.h5"
            ):
                inputs[str(p.relative_to(data_input_dir))] = p
    return inputs


# [Without Consist] Returns None (no input_*_digest dict needed for cache keys).
def stage_parquet_from_popdelta(
    store: Any, prev_delta: str, dest_dir: Path
) -> Dict[str, str]:
    """Export a popdelta commit to deterministic Parquet tables for DEMOS/tenure."""
    population = store.play_commits(upto=prev_delta)
    dest_dir.mkdir(parents=True, exist_ok=True)
    persons_df = population.table("persons")
    households_df = population.table("households")
    persons_df.to_parquet(dest_dir / "persons.parquet", index=False)
    households_df.to_parquet(dest_dir / "households.parquet", index=False)
    return {
        "input_persons_digest": digest_table(persons_df, key=["person_id"]),
        "input_households_digest": digest_table(households_df, key=["household_id"]),
    }


# [Without Consist] Just checks `if (popdelta_dir / "store.json").is_file(): return`
# with no ctd1 digest verification against small_example_tables.h5.
def ensure_genesis_store(base_tables_path: Path, popdelta_dir: Path) -> None:
    """Genesis commit: creates or verifies the 2010 base popdelta store."""
    if not base_tables_path.is_file():
        raise FileNotFoundError(
            f"DEMOS base tables not found at {base_tables_path}. "
            "Please ensure data/small_example is populated from NatLabRockies/DEMOS."
        )

    check_synergy_dependencies()

    p_2010 = read_demos_h5_table(base_tables_path, key="persons", id_col="person_id")
    hh_2010 = read_demos_h5_table(
        base_tables_path, key="households", id_col="household_id"
    )
    p_digest = digest_table(p_2010, key=["person_id"])
    hh_digest = digest_table(hh_2010, key=["household_id"])

    if popdelta_dir.is_dir() and (popdelta_dir / "store.json").is_file():
        init_manifest = popdelta_dir / "deltas" / "1_initial_commit" / "manifest.json"
        verify_manifest_digests(init_manifest, p_digest, hh_digest, "1_initial_commit")
        return

    base_pop = Population(households=hh_2010, persons=p_2010, vehicles=EMPTY_VEHICLES)
    store = PopulationStore.create(path=popdelta_dir, population=base_pop)
    init_manifest = store.deltas_path / "1_initial_commit" / "manifest.json"
    manifest_data = json.loads(init_manifest.read_text(encoding="utf-8"))
    manifest_data["metadata"] = {
        "persons_digest": p_digest,
        "households_digest": hh_digest,
    }
    init_manifest.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")


# [Without Consist] Takes `outputs: dict[str, Path]` instead of `RunResult`, and without
# `digest_table` / `consist_run_id` it becomes a blind "skip if exists, else commit":
#
# def commit_outputs_to_popdelta(store, delta_name, outputs, column_action=None) -> str:
#     if delta_name_for(store, delta_name):
#         return delta_name  # cannot detect if outputs diverged from existing delta
#     persons = read_parquet_table(outputs["persons"], id_col="person_id")
#     households = read_parquet_table(outputs["households"], id_col="household_id")
#     store.create_delta(delta_name)
#     if column_action is not None:
#         store.add_to_current_delta("persons", columns={column_action: persons})
#         store.add_to_current_delta("households", columns={column_action: households})
#     else:
#         store.add_to_current_delta("persons", table_data=persons)
#         store.add_to_current_delta("households", table_data=households)
#     store.commit_current_delta()
#     return delta_name
def commit_run_outputs(
    store: Any,
    delta_name: str,
    run_result: RunResult,
    column_action: Optional[Literal["add", "replace"]] = None,
) -> str:
    """Validate ctd1 digests against an existing delta or commit Consist run outputs."""
    persons_path = Path(run_result.outputs["persons"].path)
    households_path = Path(run_result.outputs["households"].path)

    persons = read_parquet_table(persons_path, id_col="person_id")
    households = read_parquet_table(households_path, id_col="household_id")
    consist_run_id = str(run_result.run.id)

    matched = delta_name_for(store, delta_name)
    if matched:
        if column_action is not None:
            played = store.play_commits(upto=delta_name)
            p_digest = digest_table(played.table("persons"), key=["person_id"])
            hh_digest = digest_table(played.table("households"), key=["household_id"])
        else:
            p_digest = digest_table(persons, key=["person_id"])
            hh_digest = digest_table(households, key=["household_id"])

        deltas_path = (
            store.deltas_path
            if hasattr(store, "deltas_path")
            else (store.path / "deltas")
        )
        verify_manifest_digests(
            deltas_path / matched / "manifest.json", p_digest, hh_digest, delta_name
        )
        return delta_name

    delta_path = store.create_delta(
        delta_name, metadata={"consist_run_id": consist_run_id}
    )
    if column_action is not None:
        store.add_to_current_delta("persons", columns={column_action: persons})
        store.add_to_current_delta("households", columns={column_action: households})
    else:
        store.add_to_current_delta("persons", table_data=persons)
        store.add_to_current_delta("households", table_data=households)
    committed_pop = store.commit_current_delta()

    p_digest = digest_table(committed_pop.table("persons"), key=["person_id"])
    hh_digest = digest_table(committed_pop.table("households"), key=["household_id"])
    manifest_file = delta_path / "manifest.json"
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_data.setdefault("metadata", {}).update(
        {
            "consist_run_id": consist_run_id,
            "persons_digest": p_digest,
            "households_digest": hh_digest,
        }
    )
    manifest_file.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    return delta_name


def _write_tenure_outputs(
    hh_polaris: pd.DataFrame,
    p_polaris: pd.DataFrame,
    forecast_year: int,
    output_dir: Path | None = None,
) -> Dict[str, Path]:
    out_dir = output_dir or (Path.cwd() / "data" / "output" / f"tenure_{forecast_year}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_persons = out_dir / "persons.parquet"
    out_households = out_dir / "households.parquet"
    p_polaris[["person_id", "time_in_job"]].to_parquet(out_persons, index=False)
    hh_polaris[["household_id", "time_in_home"]].to_parquet(out_households, index=False)
    return {"persons": out_persons, "households": out_households}


@define_step(outputs=["persons", "households"])
def init_tenure_step(
    persons: Path,
    households: Path,
    forecast_year: int = 2010,
    output_dir: Path | None = None,
) -> Dict[str, Path]:
    """Estimate initial POLARIS time_in_home and time_in_job for 2010 base tables."""
    check_synergy_dependencies()
    np.random.seed(100)
    proj = project_demos_to_polaris_tenure(households, persons, validate=True)
    hh_polaris, p_polaris = proj.households, proj.persons

    hh_polaris["time_in_home"] = np.maximum(
        estimate_time_in_home(hh_polaris, p_polaris).to_numpy(), 0.0
    )
    p_polaris["time_in_job"] = np.maximum(
        estimate_time_in_job(hh_polaris, p_polaris).to_numpy(), 0.0
    )
    return _write_tenure_outputs(
        hh_polaris, p_polaris, forecast_year, output_dir=output_dir
    )


@define_step(outputs=["persons", "households"])
def update_tenure_step(
    persons: Path,
    households: Path,
    forecast_year: int,
    output_dir: Path | None = None,
) -> Dict[str, Path]:
    """Evaluate POLARIS home/work location changes and write 2-column tenure updates."""
    check_synergy_dependencies()
    np.random.seed(100 + forecast_year)
    proj = project_demos_to_polaris_tenure(households, persons, validate=True)
    hh_polaris, p_polaris = proj.households, proj.persons

    hh_changed = check_home_location_change(hh_polaris, p_polaris).to_numpy()
    hh_polaris["time_in_home"] = np.where(
        hh_changed, 0.0, hh_polaris["time_in_home"].to_numpy() + 1.0
    )
    p_changed = check_work_location_change(hh_polaris, p_polaris).to_numpy()
    p_polaris["time_in_job"] = np.where(
        p_changed, 0.0, p_polaris["time_in_job"].to_numpy() + 1.0
    )
    return _write_tenure_outputs(
        hh_polaris, p_polaris, forecast_year, output_dir=output_dir
    )
