"""Verification and showcase suite for PILATES Synergy (DEMOS + polaris-tenure).

Performs 7-section verification of the popdelta ledger and Consist provenance:
1. 3-way round trip per step: raw Parquet == checkout == manifest ctd1 digests.
2. Historical time travel: non-HEAD replay (year_2011) vs current_state.
3. Storage efficiency benchmark for the 2-year chain.
4. Column-projected vs full checkout latency.
5. Direct DuckDB SQL on Parquet state + synergy-schema LinkML/Ibis projection.
6. Population handoff summary (verified digests + producer provenance).
7. Consist ledger inspection: runs, artifacts, manifests, spine integrity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import pandas as pd
from consist import Tracker
from consist.digest import digest_table

from pilates.synergy.config import SynergyConfig
from pilates.synergy.steps import read_parquet_table
from pilates.synergy.workarounds import (
    delta_name_for,
    project_demos_to_polaris_tenure_fallback,
)

try:
    from popdelta import PopulationStore
except ImportError:
    PopulationStore = None  # type: ignore[assignment,misc]

try:
    from synergy_schema.pipeline.polaris_tenure_projection import (
        project_demos_to_polaris_tenure,
    )

    _USING_SYNERGY_SCHEMA = True
except ImportError:
    project_demos_to_polaris_tenure = project_demos_to_polaris_tenure_fallback  # type: ignore[assignment]
    _USING_SYNERGY_SCHEMA = False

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
    store: Any,
    output_dir: Path,
    steps: Tuple[str, ...],
    failures: List[str],
) -> Dict[str, Dict[str, str]]:
    """Recomputes ctd1 digests from raw Parquet AND from play_commits(), vs manifest."""
    print(
        "\n=== 1. 3-way round trip per step: raw Parquet == checkout == manifest ctd1 ==="
    )
    all_digests: Dict[str, Dict[str, str]] = {}
    deltas_path = (
        store.deltas_path if hasattr(store, "deltas_path") else (store.path / "deltas")
    )

    for logical_name in steps:
        step_dir = output_dir / logical_name
        p_path = step_dir / "persons.parquet"
        hh_path = step_dir / "households.parquet"
        if not p_path.is_file() or not hh_path.is_file():
            print(f"  (skipped {logical_name}: {step_dir.name}/ Parquet not present)")
            failures.append(
                f"digest chain not verified for {logical_name}: raw Parquet absent"
            )
            continue

        delta = delta_name_for(store, logical_name)
        if delta is None:
            failures.append(f"3-way round trip: no {logical_name} delta committed")
            continue

        manifest_file = deltas_path / delta / "manifest.json"
        meta: dict[str, Any] = {}
        if manifest_file.is_file():
            meta = json.loads(manifest_file.read_text(encoding="utf-8")).get(
                "metadata", {}
            )

        played = store.play_commits(upto=logical_name)
        digests: Dict[str, str] = {}
        for table, id_col, raw_path in (
            ("persons", "person_id", p_path),
            ("households", "household_id", hh_path),
        ):
            raw_df = read_parquet_table(raw_path, id_col=id_col)
            played_df = played.table(table)
            d_raw = digest_table(raw_df, key=[id_col])
            d_play = digest_table(played_df, key=[id_col])
            d_manifest = str(meta.get(f"{table}_digest", "<missing>"))

            if logical_name.startswith("tenure_"):
                cols = [c for c in raw_df.columns if c in played_df.columns]
                d_play_cols = digest_table(played_df[cols], key=[id_col])
                ok = (d_raw == d_play_cols) and (d_play == d_manifest)
            else:
                ok = d_raw == d_play == d_manifest

            digests[table] = d_play
            if not ok:
                failures.append(
                    f"{logical_name} {table}: 3-way mismatch (raw={d_raw} checkout={d_play} manifest={d_manifest})"
                )
            print(
                f"  {logical_name:<12} {table:<11} {len(raw_df):>7,} rows  "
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
    d_head = digest_table(head.table("persons"), key=["person_id"])
    d_head_hh = digest_table(head.table("households"), key=["household_id"])
    replay_2011 = store.play_commits(upto="year_2011")
    d_2011 = digest_table(replay_2011.table("persons"), key=["person_id"])
    replay_end = store.play_commits(upto="tenure_2012")
    d_end = digest_table(replay_end.table("persons"), key=["person_id"])

    if (
        d_end != d_head
        or digest_table(replay_end.table("households"), key=["household_id"])
        != d_head_hh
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
    n_2011, n_end = len(replay_2011.table("persons")), len(replay_end.table("persons"))
    print(
        f"  row drift 2011 -> 2012: persons {n_2011:,} -> {n_end:,} ({n_end - n_2011:+,})"
    )


def storage_benchmark(
    store: Any,
    output_dir: Path,
    steps: Tuple[str, ...],
    failures: List[str],
) -> None:
    """Evaluate on-disk footprint across raw Parquet outputs and popdelta deltas."""
    print("\n=== 3. popdelta Parquet storage efficiency (2-year chain) ===")
    mb = 1024 * 1024
    raw_pq_size = 0.0
    for step_name in steps:
        for t in ("persons", "households"):
            f = output_dir / step_name / f"{t}.parquet"
            if f.is_file():
                raw_pq_size += f.stat().st_size / mb

    if raw_pq_size == 0.0:
        failures.append("storage benchmark: no yearly Parquet outputs present")
        return

    curr_path = (
        store.current_state_path
        if hasattr(store, "current_state_path")
        else (store.path / "current_state")
    )
    total_curr = 0.0
    for t in ("households", "persons"):
        pf = curr_path / f"{t}.parquet"
        if pf.is_file():
            total_curr += pf.stat().st_size / mb

    deltas_path = (
        store.deltas_path if hasattr(store, "deltas_path") else (store.path / "deltas")
    )
    delta_sizes: dict[str, float] = {}
    for name in store.delta_names():
        if (deltas_path / name / "manifest.json").is_file():
            delta_sizes[name] = (
                sum(f.stat().st_size for f in (deltas_path / name).rglob("*.parquet"))
                / mb
            )

    ledger_total = total_curr + sum(delta_sizes.values())
    print(f"  Step Parquet outputs (year + tenure):         {raw_pq_size:8.2f} MB")
    print(f"  Full Parquet state (current_state/):          {total_curr:8.2f} MB")
    for name, size in sorted(delta_sizes.items()):
        print(f"  {name:<18} delta dir: {size:8.2f} MB")
    print(f"  Entire ledger (state + every delta):          {ledger_total:8.2f} MB")


def checkout_latency(store: Any) -> None:
    """Measure column-projected vs full play_commits checkout speed."""
    print(
        "\n=== 4. Column-projected vs full play_commits() checkout (historical year_2011) ==="
    )
    curr_path = (
        store.current_state_path
        if hasattr(store, "current_state_path")
        else (store.path / "current_state")
    )
    p_file = curr_path / "persons.parquet"
    if not p_file.is_file():
        print("  (skipped: current_state/persons.parquet not found)")
        return

    proj_cols = ["person_id", "age", "household_id"]
    n_cols = len(pd.read_parquet(p_file).columns)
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
    """Run direct SQL on popdelta state and measure LinkML projection speed."""
    print(
        "\n=== 5. Direct DuckDB SQL + schema translation benchmark (HEAD = tenure_2012) ==="
    )
    curr_path = (
        store.current_state_path
        if hasattr(store, "current_state_path")
        else (store.path / "current_state")
    )
    hh_pq = curr_path / "households.parquet"
    p_pq = curr_path / "persons.parquet"

    if not hh_pq.is_file() or not p_pq.is_file():
        print("  (skipped: Parquet files not present in current_state/)")
        return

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
    print(stats.to_string(index=False))

    if project_demos_to_polaris_tenure is not None:
        t0 = time.perf_counter()
        proj = project_demos_to_polaris_tenure(hh_pq, p_pq, validate=True)
        translate_ms = (time.perf_counter() - t0) * 1000.0
        label = (
            "synergy-schema Ibis+LinkML projection"
            if _USING_SYNERGY_SCHEMA
            else "Fallback DEMOS->polaris-tenure projection"
        )
        print(
            f"  {label} ({len(proj.households):,} HH, {len(proj.persons):,} P): "
            f"{translate_ms:.1f} ms"
        )


def handoff_contract(
    store: Any,
    tracker: Any,
    steps: Tuple[str, ...],
    digests_by_step: Dict[str, Dict[str, str]],
    failures: List[str],
) -> None:
    """Validate delta manifests stamp the producing Consist run and match digests."""
    print("\n=== 6. Population handoff summary (per step) ===")
    deltas_path = (
        store.deltas_path if hasattr(store, "deltas_path") else (store.path / "deltas")
    )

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
        print(f"    Store / Commit:    popdelta_store @ {delta}")
        print(f"    Persons (ctd1):    {digests.get('persons', '?')}")
        print(f"    Households (ctd1): {digests.get('households', '?')}")
        print(f"    Producer Run:      {prov['run_id']} ({prov['executor']})")
    print("  Profile Version:   ctd1:sha256")


def spine_integrity(
    store: Any,
    staged_root: Path,
    failures: List[str],
    check_pairs: Tuple[Tuple[int, str], ...] = (
        (2010, "tenure_2010"),
        (2011, "tenure_2011"),
    ),
) -> None:
    """Verify each staged DEMOS input exactly matches the ledger commit it was staged from."""
    print("\n  Staged inputs match ledger commits:")
    deltas_path = (
        store.deltas_path if hasattr(store, "deltas_path") else (store.path / "deltas")
    )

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
            read_parquet_table(p_pq, id_col="person_id"), key=["person_id"]
        )
        staged_hh = digest_table(
            read_parquet_table(hh_pq, id_col="household_id"), key=["household_id"]
        )

        ok = (staged_p == meta.get("persons_digest")) and (
            staged_hh == meta.get("households_digest")
        )
        if not ok:
            failures.append(
                f"spine integrity: staged pop_{base_year}/ != {prev_delta} state"
            )
        print(
            f"    pop_{base_year}/ == {prev_delta:<16} {'MATCH' if ok else 'MISMATCH'}  "
            f"(consumed as input by the {base_year} -> {base_year + 1} run)"
        )


def show_consist_ledger(
    tracker: Any,
    store: Any,
    staged_root: Path,
    failures: List[str],
) -> None:
    """Print Consist run list, output artifacts, and manifest-to-run linkage."""
    print("\n=== 7. Consist ledger: runs, artifacts, linkage ===")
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

    print("\n  Tracked output artifacts:")
    for run in runs:
        try:
            art_map = tracker.get_artifacts_for_run(run.id).outputs
            for key, art in art_map.items():
                print(f"    {key:<14} {art.uri}  {str(art.digest)[:40]}...")
        except Exception:
            pass

    print("\n  Delta manifests <-> ledger linkage:")
    deltas_path = (
        store.deltas_path if hasattr(store, "deltas_path") else (store.path / "deltas")
    )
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

    spine_integrity(store, staged_root, failures)


def verify_synergy_demo(
    workspace_dir: Path | str | None = None,
    config: SynergyConfig | None = None,
) -> bool:
    """Run all 7 verification sections on a completed Synergy demo workspace.

    Args:
        workspace_dir: Target workspace directory to verify.
        config: Optional SynergyConfig.

    Returns:
        True if all checks passed, False otherwise.
    """
    if config is not None:
        cfg = config
    elif workspace_dir is not None:
        cfg = SynergyConfig(workspace_dir=Path(workspace_dir))
    else:
        cfg = SynergyConfig()

    popdelta_dir = cfg.popdelta_dir or (cfg.workspace_dir / "popdelta_store")
    if not popdelta_dir.is_dir() or not (popdelta_dir / "store.json").is_file():
        print(f"Error: popdelta store not found at {popdelta_dir}")
        return False

    if PopulationStore is None:
        print("Error: popdelta package is not installed.")
        return False

    store = PopulationStore(popdelta_dir)
    tracker = Tracker(
        run_dir=cfg.runs_dir or (cfg.workspace_dir / "runs"),
        db_path=str(cfg.db_path or (cfg.workspace_dir / "provenance.duckdb")),
    )
    output_dir = cfg.output_dir or (cfg.workspace_dir / "data" / "output")
    staged_root = cfg.staged_dir or (cfg.workspace_dir / "data" / "staged")

    failures: List[str] = []
    digests = verify_roundtrip(store, output_dir, DEFAULT_STEPS, failures)
    time_travel(store, digests, failures)
    storage_benchmark(store, output_dir, DEFAULT_STEPS, failures)
    checkout_latency(store)
    duckdb_sql_and_translation_benchmark(store)
    handoff_contract(store, tracker, DEFAULT_STEPS, digests, failures)
    show_consist_ledger(tracker, store, staged_root, failures)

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
        help="Workspace directory to verify",
    )
    args = parser.parse_args()
    success = verify_synergy_demo(workspace_dir=args.workspace)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
