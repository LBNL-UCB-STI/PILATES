"""Pure Consist step functions and ledger integration for PILATES Synergy."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import consist
import numpy as np
import pandas as pd
import pyarrow as pa
from consist import ExecutionOptions, RunResult, define_step
from consist.digest import digest_table

from pilates.synergy.config import SynergyConfig
from pilates.synergy.popdelta_driver import (
    PopDeltaStoreProtocol,
    PopulationSnapshot,
    pop_to_pa_tables,
)
from pilates.synergy.workarounds import (
    atomic_write_json,
    atomic_write_parquet,
    check_synergy_dependencies,
    delta_name_for,
    read_parquet_table,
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
    from synergy_schema.projections.core_to_polaris_tenure.project import (
        DEFAULT_CONTRACT_PATH as DEFAULT_TENURE_CONTRACT_PATH,
        DEFAULT_SCHEMA_PATH as DEFAULT_TENURE_SCHEMA_PATH,
    )
except ImportError:
    DEFAULT_TENURE_CONTRACT_PATH = Path("/nonexistent/contract.yaml")
    DEFAULT_TENURE_SCHEMA_PATH = Path("/nonexistent/schema.yaml")


POLARIS_DEMAND_FOREIGN_KEYS: tuple[tuple[str, str, str, str], ...] = (
    ("Person", "household", "Household", "household"),
    ("Vehicle", "hhold", "Household", "household"),
)


def read_demos_h5_table(h5_path: Path, key: str, id_col: str) -> pd.DataFrame:
    """Read initial base table from PyTables HDF5, ensuring primary key is a column."""
    df = pd.read_hdf(h5_path, key=key)
    return df.reset_index(names=id_col) if id_col not in df.columns else df


def _pa_to_popdelta_df(table: pa.Table) -> pd.DataFrame:
    """Convert a PyArrow table to Arrow-backed pandas dtypes preserving nullable ints."""
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def _column_action_for(
    pop: Population, table_name: str, col_name: str
) -> Literal["add", "replace"]:
    """Return 'replace' if ``col_name`` is already in ``pop.table(table_name)`` else 'add'."""
    return "replace" if col_name in pop.table(table_name).columns else "add"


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


def demos_container_options(cfg: SynergyConfig, config_name: str) -> ExecutionOptions:
    """Build Consist container ExecutionOptions for a DEMOS simulation step."""
    demos_out_dir = cfg.staged_dir / "demos_out" if cfg.staged_dir else cfg.outputs_dir
    assert cfg.staged_dir is not None
    assert demos_out_dir is not None
    return ExecutionOptions(
        executor="container",
        input_binding="none",
        container={
            "image": cfg.demos_image,
            "command": ["-cfg", f"/workspace/config/{config_name}"],
            "working_dir": "/workspace",
            "volumes": {
                str(cfg.config_dir.expanduser().resolve()): "/workspace/config",
                str(
                    cfg.data_input_dir.expanduser().resolve()
                ): "/workspace/data/small_example",
                str(cfg.staged_dir.expanduser().resolve()): "/workspace/data/staged",
                str(demos_out_dir.expanduser().resolve()): "/workspace/data/output",
            },
        },
    )


# [Without Consist] Returns None (no input_*_digest dict needed for cache keys).
def stage_parquet_from_popdelta(
    store: PopDeltaStoreProtocol, prev_delta: str, dest_dir: Path
) -> Dict[str, str]:
    """Export a popdelta commit to deterministic Parquet tables for DEMOS/tenure."""
    population = store.play_commits(upto=prev_delta)
    dest_dir.mkdir(parents=True, exist_ok=True)
    persons_df = population.table("persons")
    households_df = population.table("households")
    persons_df.to_parquet(dest_dir / "persons.parquet", index=False)
    households_df.to_parquet(dest_dir / "households.parquet", index=False)
    return {
        "input_persons_digest": digest_table(persons_df, profile="ctd2"),
        "input_households_digest": digest_table(households_df, profile="ctd2"),
    }


def _pack_demos_to_wide_dfs(
    demos_hh: pd.DataFrame,
    demos_p: pd.DataFrame,
    *,
    prior_core_facets: Mapping[str, pa.Table] | None = None,
) -> dict[str, pd.DataFrame]:
    """Project DEMOS tables into wide Core tables suitable for popdelta."""
    from synergy_schema.projections.demos_to_core.project import (
        materialize_demos_to_core_tables,
    )
    from synergy_schema.projections.engine import pack_core_facets_to_wide

    hh_pa = pa.Table.from_pandas(demos_hh, preserve_index=False)
    p_pa = pa.Table.from_pandas(demos_p, preserve_index=False)
    core_facets = materialize_demos_to_core_tables(
        hh_pa, p_pa, prior_core_facets=prior_core_facets
    )
    wide_pa = pack_core_facets_to_wide(core_facets)
    return {
        table_name: _pa_to_popdelta_df(pa_tbl) for table_name, pa_tbl in wide_pa.items()
    }


def ensure_genesis_store(
    base_tables_path: Path,
    popdelta_dir: Path,
    checkpoints_dir: Path | None = None,
    *,
    verify_existing: bool = False,
) -> PopulationSnapshot:
    """Genesis commit: persists y2010 native baseline and creates/verifies Core popdelta store."""
    if not base_tables_path.is_file():
        raise FileNotFoundError(
            f"DEMOS base tables not found at {base_tables_path}. "
            "Please ensure data/small_example is populated from NatLabRockies/DEMOS."
        )

    check_synergy_dependencies()
    ckpt_root = checkpoints_dir or (popdelta_dir.parent / "checkpoints")
    native_2010_dir = ckpt_root / "y2010" / "demos_native"
    init_manifest_path = popdelta_dir / "deltas" / "1_initial_commit" / "manifest.json"
    hh_native_2010 = native_2010_dir / "households.parquet"
    p_native_2010 = native_2010_dir / "persons.parquet"

    if (
        not verify_existing
        and (popdelta_dir / "store.json").is_file()
        and init_manifest_path.is_file()
        and hh_native_2010.is_file()
        and p_native_2010.is_file()
    ):
        return PopulationSnapshot.from_store(
            PopulationStore(popdelta_dir), "1_initial_commit"
        )

    from pilates.synergy.verify import validate_wide_core_popdelta_store

    p_2010 = read_demos_h5_table(base_tables_path, key="persons", id_col="person_id")
    hh_2010 = read_demos_h5_table(
        base_tables_path, key="households", id_col="household_id"
    )
    atomic_write_parquet(hh_2010, hh_native_2010)
    atomic_write_parquet(p_2010, p_native_2010)

    wide_dfs = _pack_demos_to_wide_dfs(hh_2010, p_2010)
    p_core = wide_dfs["persons"]
    hh_core = wide_dfs["households"]
    veh_core = wide_dfs["vehicles"]

    p_digest = digest_table(p_core, profile="ctd2")
    hh_digest = digest_table(hh_core, profile="ctd2")

    if popdelta_dir.is_dir() and (popdelta_dir / "store.json").is_file():
        verify_manifest_digests(
            init_manifest_path, p_digest, hh_digest, "1_initial_commit"
        )
        store = PopulationStore(popdelta_dir)
        val_res = validate_wide_core_popdelta_store(
            popdelta_dir, delta="1_initial_commit"
        )
        if val_res.status != "passed":
            raise ValueError(
                f"Existing genesis commit failed Core conformance: {val_res.to_check_result().diagnostics}"
            )
        return PopulationSnapshot.from_store(store, "1_initial_commit")

    base_pop = Population(households=hh_core, persons=p_core, vehicles=veh_core)
    store = PopulationStore.create(path=popdelta_dir, population=base_pop)
    manifest_data = json.loads(init_manifest_path.read_text(encoding="utf-8"))
    manifest_data["metadata"] = {
        "persons_digest": p_digest,
        "households_digest": hh_digest,
    }
    atomic_write_json(manifest_data, init_manifest_path)

    val_res = validate_wide_core_popdelta_store(popdelta_dir, delta="1_initial_commit")
    if val_res.status != "passed":
        raise ValueError(
            f"Genesis commit failed Core conformance: {val_res.to_check_result().diagnostics}"
        )
    return PopulationSnapshot.from_store(store, "1_initial_commit")


def _resolve_active_run_id(consist_run_id: str | None) -> str | None:
    if consist_run_id is not None:
        return consist_run_id
    active_run = consist.current_run()
    return str(active_run.id) if active_run is not None else None


def _commit_tables_to_store(
    store: PopDeltaStoreProtocol,
    delta_name: str,
    persons: pd.DataFrame,
    households: pd.DataFrame,
    *,
    consist_run_id: str | None = None,
    column_action: Optional[Literal["add", "replace"]] = None,
    persons_column_action: Optional[Literal["add", "replace"]] = None,
    households_column_action: Optional[Literal["add", "replace"]] = None,
) -> str:
    """Validate ctd2 digests against an existing delta or commit tables to popdelta."""
    p_action = (
        persons_column_action if persons_column_action is not None else column_action
    )
    hh_action = (
        households_column_action
        if households_column_action is not None
        else column_action
    )
    run_id = _resolve_active_run_id(consist_run_id)

    matched = delta_name_for(store, delta_name)
    if matched:
        if p_action is not None or hh_action is not None:
            played = store.play_commits(upto=delta_name)
            p_digest = digest_table(played.table("persons"), profile="ctd2")
            hh_digest = digest_table(played.table("households"), profile="ctd2")
        else:
            p_digest = digest_table(persons, profile="ctd2")
            hh_digest = digest_table(households, profile="ctd2")

        manifest_file = store.deltas_path / matched / "manifest.json"
        verify_manifest_digests(manifest_file, p_digest, hh_digest, delta_name)

        # Refresh consist_run_id when .consist/ was deleted and the workflow restarted.
        if run_id is not None and manifest_file.is_file():
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            meta = manifest_data.setdefault("metadata", {})
            if meta.get("consist_run_id") != run_id:
                meta["consist_run_id"] = run_id
                atomic_write_json(manifest_data, manifest_file)
        return delta_name

    metadata = {"consist_run_id": run_id} if run_id is not None else {}
    delta_path = store.create_delta(delta_name, metadata=metadata)
    if p_action is not None:
        store.add_to_current_delta("persons", columns={p_action: persons})
    else:
        store.add_to_current_delta("persons", table_data=persons)

    if hh_action is not None:
        store.add_to_current_delta("households", columns={hh_action: households})
    else:
        store.add_to_current_delta("households", table_data=households)

    committed_pop = store.commit_current_delta()

    p_digest = digest_table(committed_pop.table("persons"), profile="ctd2")
    hh_digest = digest_table(committed_pop.table("households"), profile="ctd2")
    manifest_file = delta_path / "manifest.json"
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    meta_updates: dict[str, Any] = {
        "persons_digest": p_digest,
        "households_digest": hh_digest,
    }
    if run_id is not None:
        meta_updates["consist_run_id"] = run_id
    manifest_data.setdefault("metadata", {}).update(meta_updates)
    atomic_write_json(manifest_data, manifest_file)
    return delta_name


def commit_run_outputs(
    store: PopDeltaStoreProtocol,
    delta_name: str,
    run_result: RunResult,
    column_action: Optional[Literal["add", "replace"]] = None,
) -> str:
    """Validate ctd2 digests against an existing delta or commit Consist run outputs."""
    persons_path = Path(run_result.outputs["persons"].path)
    households_path = Path(run_result.outputs["households"].path)

    persons = read_parquet_table(persons_path, id_col="person_id")
    households = read_parquet_table(households_path, id_col="household_id")
    return _commit_tables_to_store(
        store,
        delta_name,
        persons,
        households,
        consist_run_id=str(run_result.run.id),
        column_action=column_action,
    )


def _execute_demos_container(
    config_dir: Path,
    data_input_dir: Path,
    staged_dir: Path,
    demos_out_dir: Path,
    config_name: str,
    demos_image: str,
) -> None:
    """Execute the DEMOS Docker container against staged scratch mounts."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "-w",
        "/workspace",
        "-v",
        f"{config_dir.expanduser().resolve()}:/workspace/config",
        "-v",
        f"{data_input_dir.expanduser().resolve()}:/workspace/data/small_example",
        "-v",
        f"{staged_dir.expanduser().resolve()}:/workspace/data/staged",
        "-v",
        f"{demos_out_dir.expanduser().resolve()}:/workspace/data/output",
        demos_image,
        "-cfg",
        f"/workspace/config/{config_name}",
    ]
    subprocess.run(cmd, check=True)


@define_step(
    outputs=["population", "native_households", "native_persons", "diagnostics"]
)
def run_demos_step(
    native_households: Path,
    native_persons: Path,
    prior_core_population: Population,
    popdelta_dir: Path,
    staged_dir: Path,
    checkpoints_dir: Path,
    config_dir: Path,
    data_input_dir: Path,
    config_name: str,
    demos_image: str,
    diagnostics_dir: Path,
    base_year: int,
    forecast_year: int,
) -> dict[str, object]:
    """Run DEMOS from native continuation Parquets, persist next native checkpoint, and commit purified Core."""
    check_synergy_dependencies()
    from synergy_schema.projections.demos_to_core.project import (
        get_projection_metadata as get_demos_to_core_projection_metadata,
        summarize_demos_transition_diagnostics,
    )
    from synergy_schema.projections.engine import (
        ibis_duckdb_session,
        unpack_wide_to_core_facets,
    )

    pop_stage_dir = staged_dir / f"pop_{base_year}"
    pop_stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(native_households), pop_stage_dir / "households.parquet")
    shutil.copy2(Path(native_persons), pop_stage_dir / "persons.parquet")

    demos_out_root = staged_dir / "demos_out"
    out_year_dir = demos_out_root / f"year_{forecast_year}"
    out_year_dir.mkdir(parents=True, exist_ok=True)

    _execute_demos_container(
        config_dir=config_dir,
        data_input_dir=data_input_dir,
        staged_dir=staged_dir,
        demos_out_dir=demos_out_root,
        config_name=config_name,
        demos_image=demos_image,
    )

    demos_p = read_parquet_table(out_year_dir / "persons.parquet", id_col="person_id")
    demos_hh = read_parquet_table(
        out_year_dir / "households.parquet", id_col="household_id"
    )

    native_out_dir = checkpoints_dir / f"y{forecast_year}" / "demos_native"
    hh_native_dest = atomic_write_parquet(
        demos_hh, native_out_dir / "households.parquet"
    )
    p_native_dest = atomic_write_parquet(demos_p, native_out_dir / "persons.parquet")

    prior_hh_pa, prior_p_pa, prior_veh_pa = pop_to_pa_tables(prior_core_population)
    prior_facets_ir, _ = unpack_wide_to_core_facets(
        prior_hh_pa, prior_p_pa, prior_veh_pa
    )
    prior_facets_pa = {name: tbl.to_pyarrow() for name, tbl in prior_facets_ir.items()}

    wide_dfs = _pack_demos_to_wide_dfs(
        demos_hh, demos_p, prior_core_facets=prior_facets_pa
    )
    store = PopulationStore(popdelta_dir)
    delta_name = f"year_{forecast_year}"
    _commit_tables_to_store(
        store,
        delta_name,
        wide_dfs["persons"],
        wide_dfs["households"],
    )

    demos_hh_pa = pa.Table.from_pandas(demos_hh, preserve_index=False)
    demos_p_pa = pa.Table.from_pandas(demos_p, preserve_index=False)
    with ibis_duckdb_session() as con:
        counts = summarize_demos_transition_diagnostics(
            demos_hh_pa,
            demos_p_pa,
            prior_hh=prior_facets_pa["households"],
            prior_p=prior_facets_pa["people"],
            prior_person_employment=prior_facets_pa["person_employment"],
            prior_household_location=prior_facets_pa["household_location"],
            ibis_con=con,
        )

    diag_payload: dict[str, Any] = {
        "year": forecast_year,
        "base_year": base_year,
        "domain": "demos",
        "total_households": int(len(demos_hh)),
        "total_persons": int(len(demos_p)),
        "counts": counts,
        "projection_metadata": get_demos_to_core_projection_metadata().to_dict(),
    }
    diag_path = atomic_write_json(
        diag_payload, diagnostics_dir / f"demos_{forecast_year}.json"
    )

    return {
        "population": PopulationSnapshot.from_store(store, delta_name),
        "native_households": hh_native_dest,
        "native_persons": p_native_dest,
        "diagnostics": diag_path,
    }


@define_step(outputs=["population", "diagnostics"])
def init_tenure_step(
    population: Population,
    popdelta_dir: Path,
    diagnostics_dir: Path,
    forecast_year: int = 2010,
    random_seed: int = 100,
) -> dict[str, object]:
    """Estimate initial POLARIS time_in_home and time_in_job for 2010 Core tables."""
    check_synergy_dependencies()
    from synergy_schema.projections.core_to_polaris_tenure.project import (
        materialize_core_to_polaris_tenure_tables,
    )
    from synergy_schema.projections.engine import unpack_wide_to_core_facets

    np.random.seed(random_seed)

    hh_pa, p_pa, veh_pa = pop_to_pa_tables(population)
    facets, _ = unpack_wide_to_core_facets(hh_pa, p_pa, veh_pa)
    proj = materialize_core_to_polaris_tenure_tables(facets)
    hh_polaris = proj.households.to_pandas()
    p_polaris = proj.persons.to_pandas()

    flags_p_df = proj.reconciliation_flags["persons"].to_pandas().set_index("person_id")
    p_is_eligible = (
        flags_p_df.loc[p_polaris["person_id"], "p_is_eligible_worker"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    tih = np.maximum(
        estimate_time_in_home(hh_polaris, p_polaris).to_numpy(dtype="float64"), 0.0
    )
    tij_raw = np.maximum(
        estimate_time_in_job(hh_polaris, p_polaris).to_numpy(dtype="float64"), 0.0
    )

    hh_delta = pd.DataFrame(
        {
            "household_id": pd.Series(
                hh_polaris["household_id"].to_numpy(dtype="int64"),
                dtype="int64[pyarrow]",
            ),
            "time_in_home": pd.Series(tih, dtype="double[pyarrow]"),
        }
    )
    p_delta = pd.DataFrame(
        {
            "person_id": pd.Series(
                p_polaris["person_id"].to_numpy(dtype="int64"),
                dtype="int64[pyarrow]",
            ),
            "time_in_job": pd.Series(
                pa.array(tij_raw, mask=~p_is_eligible, type=pa.float64()),
                dtype="double[pyarrow]",
            ),
        }
    )

    store = PopulationStore(popdelta_dir)
    delta_name = f"tenure_{forecast_year}"
    _commit_tables_to_store(
        store,
        delta_name,
        p_delta,
        hh_delta,
        persons_column_action=_column_action_for(population, "persons", "time_in_job"),
        households_column_action=_column_action_for(
            population, "households", "time_in_home"
        ),
    )

    eligible_count = int(p_is_eligible.sum())
    ineligible_count = int((~p_is_eligible).sum())
    diag_payload: dict[str, Any] = {
        "year": forecast_year,
        "domain": "polaris_tenure",
        "mode": "init",
        "total_households": int(len(hh_polaris)),
        "total_persons": int(len(p_polaris)),
        "eligible_workers": eligible_count,
        "ineligible_persons": ineligible_count,
        "initialized_hh": int(len(hh_polaris)),
        "initialized_workers": eligible_count,
        "projection_metadata": proj.metadata.to_dict(),
    }
    diag_path = atomic_write_json(
        diag_payload, diagnostics_dir / f"tenure_{forecast_year}.json"
    )
    return {
        "population": PopulationSnapshot.from_store(store, delta_name),
        "diagnostics": diag_path,
    }


@define_step(outputs=["population", "diagnostics"])
def update_tenure_step(
    demographics_pop: Population,
    prior_tenure_pop: Population,
    popdelta_dir: Path,
    diagnostics_dir: Path,
    forecast_year: int,
    random_seed: int = 100,
) -> dict[str, object]:
    """Reconcile demographics + prior tenure, evaluate hazards, and commit 2-column tenure updates."""
    check_synergy_dependencies()
    from synergy_schema.projections.core_to_polaris_tenure.project import (
        materialize_core_to_polaris_tenure_tables,
    )
    from synergy_schema.projections.engine import unpack_wide_to_core_facets

    np.random.seed(random_seed)

    demo_hh_pa, demo_p_pa, demo_veh_pa = pop_to_pa_tables(demographics_pop)
    demo_facets, _ = unpack_wide_to_core_facets(demo_hh_pa, demo_p_pa, demo_veh_pa)

    prior_hh_pa, prior_p_pa, prior_veh_pa = pop_to_pa_tables(prior_tenure_pop)
    prior_facets, _ = unpack_wide_to_core_facets(prior_hh_pa, prior_p_pa, prior_veh_pa)

    merged_facets = {
        **demo_facets,
        "prior_household_location": prior_facets["household_location"],
        "prior_household_dwelling": prior_facets["household_dwelling"],
        "prior_person_employment": prior_facets["person_employment"],
    }
    proj = materialize_core_to_polaris_tenure_tables(merged_facets)
    hh_polaris = proj.households.to_pandas()
    p_polaris = proj.persons.to_pandas()

    flags_hh_df = (
        proj.reconciliation_flags["households"].to_pandas().set_index("household_id")
    )
    flags_p_df = proj.reconciliation_flags["persons"].to_pandas().set_index("person_id")

    hh_carry_prior = (
        flags_hh_df.loc[hh_polaris["household_id"], "hh_carry_prior"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    p_is_eligible = (
        flags_p_df.loc[p_polaris["person_id"], "p_is_eligible_worker"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    p_carry_prior = (
        flags_p_df.loc[p_polaris["person_id"], "p_carry_prior"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    prior_tih = hh_polaris["time_in_home"].fillna(0.0).to_numpy(dtype="float64")
    prior_tij = p_polaris["time_in_job"].fillna(0.0).to_numpy(dtype="float64")

    # Guard against log(0) inside AFT hazards on newly initialized or reset entities.
    hh_polaris["time_in_home"] = np.maximum(prior_tih, 1e-3)
    p_polaris["time_in_job"] = np.maximum(prior_tij, 1e-3)

    hh_changed = check_home_location_change(hh_polaris, p_polaris).to_numpy(dtype=bool)
    p_changed = check_work_location_change(hh_polaris, p_polaris).to_numpy(dtype=bool)

    hh_hazard_reset_mask = hh_carry_prior & hh_changed
    new_tih = np.where((~hh_carry_prior) | hh_changed, 0.0, prior_tih + 1.0)

    p_hazard_reset_mask = p_is_eligible & p_carry_prior & p_changed
    p_new_worker_mask = p_is_eligible & (~p_carry_prior)
    new_tij = np.where((~p_carry_prior) | p_changed, 0.0, prior_tij + 1.0)

    hh_delta = pd.DataFrame(
        {
            "household_id": pd.Series(
                hh_polaris["household_id"].to_numpy(dtype="int64"),
                dtype="int64[pyarrow]",
            ),
            "time_in_home": pd.Series(new_tih, dtype="double[pyarrow]"),
        }
    )
    p_delta = pd.DataFrame(
        {
            "person_id": pd.Series(
                p_polaris["person_id"].to_numpy(dtype="int64"),
                dtype="int64[pyarrow]",
            ),
            "time_in_job": pd.Series(
                pa.array(new_tij, mask=~p_is_eligible, type=pa.float64()),
                dtype="double[pyarrow]",
            ),
        }
    )

    store = PopulationStore(popdelta_dir)
    delta_name = f"tenure_{forecast_year}"
    _commit_tables_to_store(
        store,
        delta_name,
        p_delta,
        hh_delta,
        persons_column_action=_column_action_for(
            demographics_pop, "persons", "time_in_job"
        ),
        households_column_action=_column_action_for(
            demographics_pop, "households", "time_in_home"
        ),
    )

    diag_payload: dict[str, Any] = {
        "year": forecast_year,
        "domain": "polaris_tenure",
        "mode": "update",
        "total_households": int(len(hh_polaris)),
        "hh_carry_prior_count": int(hh_carry_prior.sum()),
        "hh_reset_non_carry_count": int((~hh_carry_prior).sum()),
        "hh_hazard_changed_count": int(hh_hazard_reset_mask.sum()),
        "total_persons": int(len(p_polaris)),
        "eligible_workers": int(p_is_eligible.sum()),
        "ineligible_persons": int((~p_is_eligible).sum()),
        "p_carry_prior_count": int(p_carry_prior.sum()),
        "p_new_worker_or_job_reset_count": int(p_new_worker_mask.sum()),
        "p_hazard_changed_count": int(p_hazard_reset_mask.sum()),
        "projection_metadata": proj.metadata.to_dict(),
    }
    diag_path = atomic_write_json(
        diag_payload, diagnostics_dir / f"tenure_{forecast_year}.json"
    )
    return {
        "population": PopulationSnapshot.from_store(store, delta_name),
        "diagnostics": diag_path,
    }


@define_step(outputs=["demand_sqlite", "diagnostics"])
def export_polaris_demand_step(
    population: Population,
    sqlite_out_path: Path,
    diagnostics_dir: Path,
    omit_facets: tuple[str, ...] = (),
) -> dict[str, object]:
    """Project selected Core facets to POLARIS Demand.sqlite and log imputation diagnostics."""
    check_synergy_dependencies()
    from linkml_runtime.utils.schemaview import SchemaView
    from synergy_schema.io.sqlite import write_tables_to_sqlite
    from synergy_schema.projections.core_to_polaris_demand.project import (
        DEFAULT_POLARIS_DEMAND_SCHEMA_PATH,
        POLARIS_TABLE_CLASS_MAP,
        get_projection_metadata as get_polaris_demand_projection_metadata,
        materialize_polaris_demand_tables,
        summarize_polaris_demand_imputations,
    )
    from synergy_schema.projections.engine import unpack_wide_to_core_facets

    hh_pa, p_pa, veh_pa = pop_to_pa_tables(population)
    facets, selection_summary = unpack_wide_to_core_facets(
        hh_pa, p_pa, veh_pa, omit_facets=omit_facets
    )
    demand_tables = materialize_polaris_demand_tables(facets)
    imputations = summarize_polaris_demand_imputations(facets)

    sqlite_summary = write_tables_to_sqlite(
        demand_tables,
        sqlite_out_path,
        schema_view=SchemaView(str(DEFAULT_POLARIS_DEMAND_SCHEMA_PATH)),
        class_map=POLARIS_TABLE_CLASS_MAP,
        foreign_keys=POLARIS_DEMAND_FOREIGN_KEYS,
        compute_digests=True,
        digest_profile="ctd2",
    )

    diag_payload: dict[str, Any] = {
        "domain": "polaris_demand",
        "total_households": int(hh_pa.num_rows),
        "total_workers": int(
            facets["person_employment"]
            .filter(facets["person_employment"].employment_status == 1)
            .count()
            .execute()
        )
        if "person_employment" in facets
        else 0,
        "facet_selection": {
            "packing_profile": selection_summary.packing_profile,
            "available_facets": list(selection_summary.available_facets),
            "selected_facets": list(selection_summary.selected_facets),
            "departed_facets": list(selection_summary.departed_facets),
        },
        "imputations": dict(imputations),
        "projection_metadata": get_polaris_demand_projection_metadata().to_dict(),
        "sqlite_summary": sqlite_summary,
    }
    diag_path = atomic_write_json(diag_payload, diagnostics_dir / "polaris_demand.json")
    return {
        "demand_sqlite": sqlite_out_path,
        "diagnostics": diag_path,
    }
