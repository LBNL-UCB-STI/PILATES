"""Verification and cold handoff validation for PILATES Synergy.

Supports:
1. ``verify_from_manifest(bundle_or_registry_path, alias=...)``: cold zero-DB
   verification using Consist static manifests, LinkML conformance, SQLite
   PK/FK checks, ``realization_lineage.json``, and ``transition_decomposition``.
2. ``validate_wide_core_popdelta_store(...)``: LinkML conformance over
   ``synergy.core.wide.v1`` ``popdelta`` commits unpacked into Core facets.
3. ``verify_synergy_demo(...)``: local workspace & Consist ledger audit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import duckdb
import pyarrow.parquet as pq
from consist.digest import digest_file, digest_table
from consist.manifest import (
    DirectoryRegistryClient,
    LocationIndex,
    RealizationManifest,
    ReceiptSet,
    resolve_location_path,
    verify_manifest,
)

from pilates.synergy.config import SynergyConfig
from pilates.synergy.lineage import validate_transition_decomposition_payload
from pilates.synergy.popdelta_driver import (
    PopDeltaStoreProtocol,
    pop_to_pa_tables,
    register_popdelta_driver,
)
from pilates.synergy.workarounds import delta_name_for, read_parquet_table

if TYPE_CHECKING:
    from synergy_schema.conformance.popdelta_verify import PopDeltaValidationResult

try:
    from popdelta import PopulationStore
except ImportError:
    PopulationStore = None  # type: ignore[assignment,misc]

warnings.filterwarnings(
    "ignore",
    message="Specifying null_placement in SortOptions is deprecated",
    category=FutureWarning,
)

DEFAULT_STEPS: Tuple[str, ...] = (
    "tenure_2010",
    "year_2011",
    "tenure_2011",
    "year_2012",
    "tenure_2012",
)


def validate_wide_core_popdelta_store(
    store_dir: Path | str,
    *,
    delta: str | None = None,
    reuse_from: PopDeltaValidationResult | None = None,
    only_facets: Sequence[str] | None = None,
) -> PopDeltaValidationResult:
    """Delegate ``synergy.core.wide.v1`` validation to ``synergy_schema.conformance.popdelta_verify``."""
    from synergy_schema.conformance.popdelta_verify import (
        validate_wide_core_popdelta_store as _validate_wide_core,
    )

    return _validate_wide_core(
        store_dir,
        delta=delta,
        reuse_from=reuse_from,
        only_facets=only_facets,
    )


def validate_polaris_demand_sqlite(sqlite_path: Path | str) -> PopDeltaValidationResult:
    """Validate ``Demand.sqlite`` tables and foreign keys via streaming DuckDB SQLite attach."""
    from linkml_runtime.utils.schemaview import SchemaView
    from synergy_schema.conformance.popdelta_verify import PopDeltaValidationResult
    from synergy_schema.conformance.validate import (
        ConformanceStatus,
        RelationalCheckSummary,
        TableConformanceSummary,
        check_foreign_key_ibis,
        check_ibis_table_against_class,
    )
    from synergy_schema.projections.core_to_polaris_demand.project import (
        DEFAULT_POLARIS_DEMAND_SCHEMA_PATH,
        POLARIS_DEMAND_KEY_COLUMNS,
        POLARIS_TABLE_CLASS_MAP,
    )
    from synergy_schema.projections.engine import ibis_duckdb_session

    resolved_sqlite = Path(sqlite_path)
    if not resolved_sqlite.is_file():
        raise FileNotFoundError(f"Demand.sqlite missing at {resolved_sqlite}")

    schema_path = DEFAULT_POLARIS_DEMAND_SCHEMA_PATH
    schema_digest = digest_file(schema_path)
    sv = SchemaView(str(schema_path))

    escaped = resolved_sqlite.as_posix().replace("'", "''")
    table_summaries: dict[str, TableConformanceSummary] = {}
    relational_checks: list[RelationalCheckSummary] = []

    with ibis_duckdb_session() as ibis_con:
        ibis_con.con.execute(f"ATTACH '{escaped}' AS sq (TYPE SQLITE, READ_ONLY);")
        try:
            present_tables = {
                row[0]
                for row in ibis_con.con.execute(
                    "SELECT table_name FROM duckdb_tables() WHERE database_name = 'sq'"
                ).fetchall()
            }
            missing = [t for t in POLARIS_TABLE_CLASS_MAP if t not in present_tables]
            if missing:
                raise KeyError(
                    f"Demand.sqlite missing required table(s): {', '.join(missing)}"
                )

            ibis_tables = {
                table_name: ibis_con.table(table_name, database="sq")
                for table_name in POLARIS_TABLE_CLASS_MAP
            }
            for table_name, class_name in POLARIS_TABLE_CLASS_MAP.items():
                table_summaries[table_name] = check_ibis_table_against_class(
                    ibis_tables[table_name],
                    sv=sv,
                    artifact_label=table_name,
                    physical_locator=f"{resolved_sqlite}#{table_name}",
                    class_name=class_name,
                    key_columns=list(POLARIS_DEMAND_KEY_COLUMNS[table_name]),
                    schema_digest=schema_digest,
                    logical_role=table_name,
                )

            for child_tbl, child_col, parent_tbl, parent_col in (
                ("Person", "household", "Household", "household"),
                ("Vehicle", "hhold", "Household", "household"),
            ):
                check_id = (
                    f"FK_{child_tbl}_{child_col}_TO_{parent_tbl}_{parent_col}".upper()
                )
                relational_checks.append(
                    check_foreign_key_ibis(
                        ibis_tables[child_tbl],
                        ibis_tables[parent_tbl],
                        {child_col: parent_col},
                        model_family="polaris_demand",
                        check_id=check_id,
                        description=f"{child_tbl}.{child_col} references {parent_tbl}.{parent_col}",
                        details=f"sqlite={resolved_sqlite}",
                    )
                )
        finally:
            ibis_con.con.execute("DETACH sq;")

    all_passed = all(s.passed for s in table_summaries.values()) and all(
        c.passed for c in relational_checks
    )
    status: ConformanceStatus = "passed" if all_passed else "failed"
    return PopDeltaValidationResult(
        store_dir=resolved_sqlite,
        delta="sqlite",
        schema_digest=schema_digest,
        table_summaries=table_summaries,
        relational_checks=relational_checks,
        status=status,
    )


def _resolve_manifest_bundle_inputs(
    target: Path, alias: str
) -> tuple[
    RealizationManifest,
    LocationIndex | DirectoryRegistryClient,
    Path | None,
    str,
    ReceiptSet | None,
]:
    if (target / "aliases").is_dir() and (target / "manifests").is_dir():
        if "/" not in alias:
            raise ValueError(
                f"Registry alias must be '<namespace>/<alias>', got {alias!r}"
            )
        namespace, alias_name = alias.split("/", 1)
        client = DirectoryRegistryClient(target)
        resolved = client.resolve_alias(namespace, alias_name)
        if resolved is None:
            raise FileNotFoundError(f"Alias {alias!r} not found in registry {target}")
        manifest = client.get_manifest(resolved.target_digest)
        if manifest is None:
            raise FileNotFoundError(
                f"Manifest {resolved.target_digest!r} missing from registry {target}"
            )
        receipt_tuple = client.get_receipts(manifest.canonical_digest)
        receipts = (
            ReceiptSet(
                manifest_digest=manifest.canonical_digest, receipts=receipt_tuple
            )
            if receipt_tuple
            else None
        )
        return manifest, client, None, "workspace", receipts

    if (target / "manifest.json").is_file():
        manifest_path = target / "manifest.json"
        bundle_root = (
            target.parents[1] if target.parent.name == "checkpoints" else target
        )
    else:
        candidates = sorted(target.glob("checkpoints/y*/manifest.json"))
        if not candidates:
            raise FileNotFoundError(
                f"No manifest.json found under bundle or registry path {target}"
            )
        manifest_path = candidates[-1]
        bundle_root = target

    manifest = RealizationManifest.load(manifest_path)
    loc_path = manifest_path.with_name("manifest.locations.json")
    if not loc_path.is_file():
        raise FileNotFoundError(f"Missing locations file: {loc_path}")
    locations = LocationIndex.load(loc_path)

    rec_path = manifest_path.with_name("manifest.receipts.json")
    receipts = ReceiptSet.load(rec_path) if rec_path.is_file() else None
    return manifest, locations, bundle_root, "bundle", receipts


def _resolve_role_local_path(
    manifest: RealizationManifest,
    loc_source: LocationIndex | DirectoryRegistryClient,
    role: str,
    bundle_root: Path | None,
    current_site: str,
) -> Path | None:
    if role not in manifest.entries:
        return None
    return resolve_location_path(
        manifest,
        loc_source,
        role,
        bundle_root=bundle_root,
        current_site=current_site,
    )


def verify_from_manifest(
    bundle_or_registry_path: Path | str,
    alias: str = "demos-tenure-demo/y2012",
) -> bool:
    """Cold zero-DB verification of a handoff bundle or registry alias without Tracker/DuckDB."""
    register_popdelta_driver()
    target = Path(bundle_or_registry_path)
    failures: list[str] = []

    try:
        manifest, loc_source, bundle_root, current_site, _receipts = (
            _resolve_manifest_bundle_inputs(target, alias)
        )
    except Exception as exc:
        print(f"Manifest resolution failed: {exc}")
        return False

    report = verify_manifest(
        manifest,
        loc_source,
        current_site=current_site,
        bundle_root=bundle_root,
    )
    if not report.ok:
        failures.append(
            "Consist verify_manifest failed: "
            f"missing={report.missing_roles}, failed={report.failed_roles}, "
            f"unverified={report.unverified_roles}"
        )

    demos_role = next(
        (k for k in sorted(manifest.entries) if k.startswith("population.demos_")),
        None,
    )
    demos_val: PopDeltaValidationResult | None = None
    demos_path: Path | None = None
    validated_pop_roles: list[str] = []

    if demos_role is not None:
        demos_entry = manifest.entries[demos_role]
        demos_path = _resolve_role_local_path(
            manifest, loc_source, demos_role, bundle_root, current_site
        )
        if demos_path is None:
            failures.append(f"Missing local popdelta path for role {demos_role!r}")
        else:
            raw_member = demos_entry.parameters.get("member")
            member_name = str(raw_member) if raw_member is not None else None
            try:
                demos_val = validate_wide_core_popdelta_store(
                    demos_path, delta=member_name
                )
                if demos_val.status != "passed":
                    failures.append(
                        f"Core LinkML conformance failed for {demos_role}@{member_name}: "
                        f"{demos_val.to_check_result().diagnostics}"
                    )
                else:
                    validated_pop_roles.append(demos_role)
            except Exception as exc:
                failures.append(f"popdelta Core validation error ({demos_role}): {exc}")

    if "population.core" in manifest.entries:
        core_entry = manifest.entries["population.core"]
        core_path = _resolve_role_local_path(
            manifest, loc_source, "population.core", bundle_root, current_site
        )
        if core_path is None:
            failures.append("Missing local popdelta path for role 'population.core'")
        else:
            raw_member = core_entry.parameters.get("member")
            member_name = str(raw_member) if raw_member is not None else None
            can_reuse = (
                demos_val is not None
                and demos_val.status == "passed"
                and demos_path == core_path
            )
            try:
                core_val = validate_wide_core_popdelta_store(
                    core_path,
                    delta=member_name,
                    reuse_from=demos_val if can_reuse else None,
                    only_facets=(
                        ("household_dwelling", "person_employment")
                        if can_reuse
                        else None
                    ),
                )
                if core_val.status != "passed":
                    failures.append(
                        f"Core LinkML conformance failed for population.core@{member_name}: "
                        f"{core_val.to_check_result().diagnostics}"
                    )
                else:
                    validated_pop_roles.append("population.core")
            except Exception as exc:
                failures.append(
                    f"popdelta Core validation error (population.core): {exc}"
                )

    if demos_role is None and "population.core" not in manifest.entries:
        failures.append("Manifest declares no population role to validate.")

    if "polaris.demand_sqlite" in manifest.entries:
        sqlite_path = _resolve_role_local_path(
            manifest, loc_source, "polaris.demand_sqlite", bundle_root, current_site
        )
        if sqlite_path is None:
            failures.append("Missing local path for polaris.demand_sqlite")
        else:
            try:
                demand_val = validate_polaris_demand_sqlite(sqlite_path)
                if demand_val.status != "passed":
                    failures.append(
                        f"Demand.sqlite LinkML conformance failed: "
                        f"{demand_val.to_check_result().diagnostics}"
                    )
                for req_tbl in ("Household", "Person"):
                    summary = demand_val.table_summaries.get(req_tbl)
                    if summary is None or summary.row_count == 0:
                        failures.append(f"Demand.sqlite table {req_tbl!r} is empty")
            except Exception as exc:
                failures.append(f"Demand.sqlite validation error: {exc}")

    if "lineage.realization_summary" in manifest.entries:
        lineage_path = _resolve_role_local_path(
            manifest,
            loc_source,
            "lineage.realization_summary",
            bundle_root,
            current_site,
        )
        if lineage_path is None or not lineage_path.is_file():
            failures.append("Missing local path for lineage.realization_summary")
        else:
            lineage_data = json.loads(lineage_path.read_text(encoding="utf-8"))
            if lineage_data.get("schema_version") != "synergy.lineage.v1":
                failures.append(
                    f"Unexpected lineage schema_version: {lineage_data.get('schema_version')!r}"
                )
            for req_key in ("commits", "projections", "facet_selection", "imputations"):
                if req_key not in lineage_data:
                    failures.append(
                        f"realization_lineage.json missing required key {req_key!r}"
                    )

    if "analysis.transition_decomposition" in manifest.entries:
        decomp_path = _resolve_role_local_path(
            manifest,
            loc_source,
            "analysis.transition_decomposition",
            bundle_root,
            current_site,
        )
        if decomp_path is None or not decomp_path.is_file():
            failures.append("Missing local path for analysis.transition_decomposition")
        else:
            decomp_data = json.loads(decomp_path.read_text(encoding="utf-8"))
            failures.extend(validate_transition_decomposition_payload(decomp_data))

    if failures:
        print("\nCold Manifest Verification FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return False

    print("\nCold manifest handoff verified successfully (0 failures).")
    print(
        f"  Integrity verified:      PASS ({len(report.checked_roles)} declared role(s))"
    )
    schema_roles = [*validated_pop_roles]
    if "polaris.demand_sqlite" in manifest.entries:
        schema_roles.append("polaris.demand_sqlite")
    print(f"  Schema conformant:       PASS ({', '.join(schema_roles)})")
    print(
        "  Application suitability: NOT ASSESSED (regional suitability remains the consumer institution's decision)"
    )
    return True


def producer_run_meta(tracker: Any, run_id: str) -> Dict[str, str]:
    """1-hop lineage: delta manifest stamps the producing Consist run directly."""
    if run_id == "<unknown>":
        return {"run_id": run_id, "executor": "<unknown>"}
    try:
        run = tracker.get_run(run_id)
    except Exception:
        run = None
    if run is None:
        return {"run_id": run_id, "executor": "<run not in ledger>"}
    return {"run_id": run_id, "executor": f"{run.model_name} ({run.status})"}


def verify_roundtrip(
    store: PopDeltaStoreProtocol,
    output_dir: Path,
    steps: Tuple[str, ...],
    failures: List[str],
) -> Dict[str, Dict[str, str]]:
    """Recompute ctd2 digests from play_commits() vs delta manifest digests."""
    del output_dir
    print("\n=== 1. popdelta checkout == manifest ctd2 ===")
    all_digests: Dict[str, Dict[str, str]] = {}
    deltas_path = store.deltas_path

    for logical_name in steps:
        delta = delta_name_for(store, logical_name)
        if delta is None:
            failures.append(f"round trip: no {logical_name} delta committed")
            continue

        manifest_file = deltas_path / delta / "manifest.json"
        meta: dict[str, Any] = {}
        if manifest_file.is_file():
            meta = json.loads(manifest_file.read_text(encoding="utf-8")).get(
                "metadata", {}
            )

        played = store.play_commits(upto=logical_name)
        digests: Dict[str, str] = {}
        for table in ("persons", "households"):
            played_df = played.table(table)
            d_play = digest_table(played_df, profile="ctd2")
            d_manifest = str(meta.get(f"{table}_digest", "<missing>"))
            ok = d_play == d_manifest
            digests[table] = d_play
            if not ok:
                failures.append(
                    f"{logical_name} {table}: digest mismatch (checkout={d_play} manifest={d_manifest})"
                )
            print(
                f"  {logical_name:<12} {table:<11} {len(played_df):>7,} rows  "
                f"{'MATCH   ' if ok else 'MISMATCH'}  {d_play[:40]}..."
            )
        all_digests[logical_name] = digests
    return all_digests


def time_travel(
    store: Any,
    digests_by_step: Dict[str, Dict[str, str]],
    failures: List[str],
) -> None:
    """Proves non-HEAD reconstruction: year_2011 is historical, HEAD is tenure_2012."""
    print(
        "\n=== 2. Historical time travel (current_state is tenure_2012, replay year_2011) ==="
    )
    if "year_2011" not in digests_by_step:
        failures.append("time travel: year_2011 state unavailable")
        return

    head = store.read()
    d_head = digest_table(head.table("persons"), profile="ctd2")
    d_head_hh = digest_table(head.table("households"), profile="ctd2")
    replay_2011 = store.play_commits(upto="year_2011")
    d_2011 = digest_table(replay_2011.table("persons"), profile="ctd2")
    replay_end = store.play_commits(upto="tenure_2012")
    d_end = digest_table(replay_end.table("persons"), profile="ctd2")

    if (
        d_end != d_head
        or digest_table(replay_end.table("households"), profile="ctd2") != d_head_hh
    ):
        failures.append(
            "time travel: play_commits(upto=tenure_2012) != current_state (HEAD)"
        )
    if d_2011 == d_end:
        failures.append(
            "time travel: year_2011 replay equals HEAD - no historical state reconstructed"
        )

    print(f"  HEAD (current_state/):            persons {d_head[:44]}...")
    print(f"  play_commits(upto=tenure_2012):   persons {d_end[:44]}...  == HEAD")
    print(
        f"  play_commits(upto=year_2011):     persons {d_2011[:44]}...  <= HISTORICAL"
    )


def checkout_latency(store: Any) -> None:
    """Measure column-projected vs full play_commits checkout speed."""
    print(
        "\n=== 3. Column-projected vs full play_commits() checkout (historical year_2011) ==="
    )
    p_file = store.current_state_path / "persons.parquet"
    if not p_file.is_file():
        print("  (skipped: current_state/persons.parquet not found)")
        return

    proj_cols = ["person_id", "age", "household_id"]
    n_cols = len(pq.read_schema(p_file).names)
    t0 = time.perf_counter()
    proj = store.play_commits(upto="year_2011", columns={"persons": proj_cols})
    t_proj = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    store.play_commits(upto="year_2011")
    t_full = (time.perf_counter() - t0) * 1000
    print(
        f"  Projected ({len(proj_cols)}/{n_cols} cols): {t_proj:6.1f} ms for {len(proj.table('persons')):,} persons"
    )
    print(
        f"  Full checkout:            {t_full:6.1f} ms ({t_full / max(t_proj, 0.001):.1f}x via columnar projection)"
    )


def duckdb_sql_and_translation_benchmark(store: Any) -> None:
    """Run direct SQL on popdelta state and measure LinkML Core->Tenure projection speed."""
    print("\n=== 4. Direct DuckDB SQL + schema translation benchmark ===")
    hh_pq = store.current_state_path / "households.parquet"
    p_pq = store.current_state_path / "persons.parquet"
    if not hh_pq.is_file() or not p_pq.is_file():
        print("  (skipped: Parquet files not present in current_state/)")
        return

    hh_cols = set(pq.read_schema(hh_pq).names)
    if "time_in_home" in hh_cols:
        stats = duckdb.execute(
            """
            SELECT
                COUNT(*) AS total_hh,
                COUNT(*) FILTER (WHERE time_in_home = 0.0) AS reset_hh,
                ROUND(AVG(time_in_home), 2) AS avg_time_in_home
            FROM read_parquet(?)
            """,
            [str(hh_pq)],
        ).df()
    else:
        stats = duckdb.execute(
            "SELECT COUNT(*) AS total_hh FROM read_parquet(?)",
            [str(hh_pq)],
        ).df()
    print(stats.to_string(index=False))

    from synergy_schema.projections.core_to_polaris_tenure.project import (
        materialize_core_to_polaris_tenure_tables,
    )
    from synergy_schema.projections.engine import unpack_wide_to_core_facets

    t0 = time.perf_counter()
    head = store.read()
    hh_pa, p_pa, veh_pa = pop_to_pa_tables(head)
    facets, _ = unpack_wide_to_core_facets(hh_pa, p_pa, veh_pa)
    proj = materialize_core_to_polaris_tenure_tables(facets)
    translate_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  synergy-schema Core->Tenure projection ({proj.households.num_rows:,} HH, "
        f"{proj.persons.num_rows:,} P): {translate_ms:.1f} ms"
    )


def handoff_contract(
    store: PopDeltaStoreProtocol,
    tracker: Any,
    steps: Tuple[str, ...],
    digests_by_step: Dict[str, Dict[str, str]],
    failures: List[str],
) -> None:
    """Validate delta manifests stamp the producing Consist run and match digests."""
    print("\n=== 5. Population handoff summary (per step) ===")
    deltas_path = store.deltas_path

    for logical_name in steps:
        delta = delta_name_for(store, logical_name)
        digests = digests_by_step.get(logical_name)
        if delta is None or not digests:
            failures.append(
                f"handoff contract: missing {logical_name} delta or checkout digests"
            )
            continue

        manifest_file = deltas_path / delta / "manifest.json"
        meta: dict[str, Any] = {}
        if manifest_file.is_file():
            meta = json.loads(manifest_file.read_text(encoding="utf-8")).get(
                "metadata", {}
            )

        prov = producer_run_meta(tracker, str(meta.get("consist_run_id", "<unknown>")))
        if "<" in prov["executor"] or prov["run_id"] == "<unknown>":
            failures.append(
                f"handoff contract: {logical_name} manifest run '{prov['run_id']}' missing in ledger"
            )

        print(f"  {logical_name}:")
        print(f"    Store / Commit:    population @ {delta}")
        print(f"    Persons (ctd2):    {digests.get('persons', '?')}")
        print(f"    Households (ctd2): {digests.get('households', '?')}")
        print(f"    Producer Run:      {prov['run_id']} ({prov['executor']})")


def spine_integrity(
    store: PopDeltaStoreProtocol,
    staged_root: Path,
    failures: List[str],
    check_pairs: Tuple[Tuple[int, str], ...] = (
        (2010, "tenure_2010"),
        (2011, "tenure_2011"),
    ),
) -> None:
    """Verify staged DEMOS inputs match expected digests when present."""
    print("\n  Staged inputs match reference commits:")
    deltas_path = store.deltas_path

    for base_year, prev_delta in check_pairs:
        staged_dir = staged_root / f"pop_{base_year}"
        p_pq = staged_dir / "persons.parquet"
        hh_pq = staged_dir / "households.parquet"
        delta = delta_name_for(store, prev_delta)

        if delta is None or not p_pq.is_file() or not hh_pq.is_file():
            failures.append(
                f"spine integrity: missing staged {staged_dir.name}/ or delta {prev_delta}"
            )
            continue

        manifest_file = deltas_path / delta / "manifest.json"
        meta: dict[str, Any] = {}
        if manifest_file.is_file():
            meta = json.loads(manifest_file.read_text(encoding="utf-8")).get(
                "metadata", {}
            )

        staged_p = digest_table(
            read_parquet_table(p_pq, id_col="person_id"), profile="ctd2"
        )
        staged_hh = digest_table(
            read_parquet_table(hh_pq, id_col="household_id"), profile="ctd2"
        )

        ok = (staged_p == meta.get("persons_digest")) and (
            staged_hh == meta.get("households_digest")
        )
        if not ok:
            failures.append(
                f"spine integrity: staged pop_{base_year}/ != {prev_delta} state"
            )
        print(
            f"    pop_{base_year}/ == {prev_delta:<16} {'MATCH' if ok else 'MISMATCH'}"
        )


def show_consist_ledger(
    tracker: Any,
    store: PopDeltaStoreProtocol,
    failures: List[str],
) -> None:
    """Print Consist run list, output artifacts, and manifest-to-run linkage."""
    print("\n=== 6. Consist ledger: runs, artifacts, linkage ===")
    try:
        runs = sorted(tracker.find_runs(), key=lambda r: r.started_at or r.created_at)
    except Exception:
        runs = []

    for run in runs:
        cache_bit = (
            f"  [cache hit <- {run.cache_source_run_id}]"
            if run.is_cache_hit and run.cache_source_run_id
            else ""
        )
        print(f"  {run.id:<36} {run.model_name:<24} {run.status}{cache_bit}")

    print("\n  Delta manifests <-> ledger linkage:")
    deltas_path = store.deltas_path
    for name in store.delta_names():
        manifest_file = deltas_path / name / "manifest.json"
        if not manifest_file.is_file():
            continue
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        run_id = manifest.get("metadata", {}).get("consist_run_id")
        if run_id is None:
            print(f"    {name:<18} -> (genesis commit; no Consist producer)")
            continue
        found = tracker.get_run(run_id) is not None
        if not found:
            failures.append(f"{name}: Consist run '{run_id}' not found in ledger")
        print(f"    {name:<18} -> {run_id:<36} {'ok' if found else 'MISSING'}")


def verify_synergy_demo(
    workspace_dir: Path | str | None = None,
    config: SynergyConfig | None = None,
) -> bool:
    """Run workspace, ledger, and cold manifest verification on a completed Synergy workspace."""
    from consist import Tracker

    if config is not None:
        cfg = config
    elif workspace_dir is not None:
        cfg = SynergyConfig(workspace_dir=Path(workspace_dir))
    else:
        cfg = SynergyConfig()

    popdelta_dir = cfg.popdelta_dir
    assert popdelta_dir is not None
    assert cfg.runs_dir is not None
    assert cfg.db_path is not None
    assert cfg.outputs_dir is not None

    if not popdelta_dir.is_dir() or not (popdelta_dir / "store.json").is_file():
        print(f"Error: popdelta store not found at {popdelta_dir}")
        return False

    if PopulationStore is None:
        print("Error: popdelta package is not installed.")
        return False

    register_popdelta_driver()
    store = PopulationStore(popdelta_dir)

    if cfg.enable_tenure:
        steps: Tuple[str, ...] = tuple(
            step
            for step in ("tenure_2010",)
            + tuple(
                s for _, fy in cfg.year_chain for s in (f"year_{fy}", f"tenure_{fy}")
            )
        )
    else:
        steps = tuple(f"year_{fy}" for _, fy in cfg.year_chain)

    failures: List[str] = []
    digests = verify_roundtrip(store, cfg.outputs_dir, steps, failures)
    if cfg.enable_tenure and "year_2011" in digests and "tenure_2012" in digests:
        time_travel(store, digests, failures)
    checkout_latency(store)
    duckdb_sql_and_translation_benchmark(store)
    with Tracker(run_dir=cfg.runs_dir, db_path=str(cfg.db_path)) as tracker:
        handoff_contract(store, tracker, steps, digests, failures)
        show_consist_ledger(tracker, store, failures)

    if not verify_from_manifest(cfg.workspace_dir):
        failures.append("Cold manifest verification failed.")

    if failures:
        print("\nVerification FAILED:")
        for f in failures:
            print(f"  - {f}")
        return False

    print("\nAll artifacts verified successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify PILATES Synergy DEMOS popdelta demo outputs"
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd() / "synergy_workspace",
        help="Workspace directory or cold bundle / registry path to verify",
    )
    parser.add_argument(
        "--cold-manifest",
        action="store_true",
        help="Run zero-DB cold manifest verification only",
    )
    parser.add_argument(
        "--alias",
        default="demos-tenure-demo/y2012",
        help="Registry alias to resolve when verifying a local registry directory",
    )
    args = parser.parse_args()
    success = (
        verify_from_manifest(args.workspace, alias=args.alias)
        if args.cold_manifest
        else verify_synergy_demo(workspace_dir=args.workspace)
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
