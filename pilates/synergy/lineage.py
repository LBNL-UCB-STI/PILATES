"""Derived portable lineage and longitudinal transition decomposition for PILATES Synergy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from pilates.synergy.workarounds import atomic_write_json, atomic_write_text

if TYPE_CHECKING:
    from consist import Tracker


CONFORMANCE_SCOPE_NOTE = (
    "LinkML and SQLite structural conformance verified; "
    "POLARIS regional run suitability remains the consumer institution's decision."
)


class TransitionRow(TypedDict):
    """Single row in the longitudinal transition decomposition table."""

    year: int | str
    domain: str
    transition_category: str
    eligible_count: int
    observed_count: int
    evidence_kind: str
    notes: str


class AccountingCheck(TypedDict):
    """Recorded arithmetic identity check for transition decomposition."""

    name: str
    year: int
    lhs: int
    rhs: int
    passed: bool


def _extract_table_ops(tables_payload: Mapping[str, Any]) -> dict[str, list[str]]:
    ops_by_table: dict[str, list[str]] = {}
    for table_name, raw_ops in tables_payload.items():
        table_ops: list[str] = []
        if isinstance(raw_ops, list):
            for entry in raw_ops:
                if isinstance(entry, Mapping):
                    for op_name in entry:
                        table_ops.append(str(op_name))
                elif isinstance(entry, str):
                    table_ops.append(entry)
        ops_by_table[str(table_name)] = table_ops
    return ops_by_table


def build_realization_lineage(
    tracker: Tracker,
    scenario_run_id: str,
    popdelta_dir: Path,
    diagnostics_dir: Path,
    *,
    scenario: str,
    enable_tenure: bool,
    out_path: Path,
) -> Path:
    """Derive portable ``realization_lineage.json`` from Tracker runs, popdelta manifests, and step diagnostics."""
    from popdelta import PopulationStore

    child_runs = tracker.find_runs(parent_id=scenario_run_id)
    run_map = {str(run.id): run for run in child_runs}
    config_map: dict[str, dict[str, Any]] = {}
    for run in child_runs:
        cfg = tracker.get_run_config(run.id, allow_missing=True)
        config_map[str(run.id)] = dict(cfg) if isinstance(cfg, Mapping) else {}

    store = PopulationStore(popdelta_dir)
    commits: list[dict[str, Any]] = []
    for delta_name in store.delta_names():
        manifest_file = store.deltas_path / delta_name / "manifest.json"
        if not manifest_file.is_file():
            continue
        raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        raw_meta = raw_manifest.get("metadata", {})
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        raw_run_id = meta.get("consist_run_id")
        run_id = str(raw_run_id) if raw_run_id is not None else None

        run_obj = run_map.get(run_id) if run_id is not None else None
        if run_obj is None and run_id is not None:
            run_obj = tracker.get_run(run_id)
        run_cfg = config_map.get(run_id, {}) if run_id is not None else {}
        if not run_cfg and run_id is not None:
            loaded_cfg = tracker.get_run_config(run_id, allow_missing=True)
            if isinstance(loaded_cfg, Mapping):
                run_cfg = dict(loaded_cfg)

        raw_seed = run_cfg.get("random_seed")
        raw_image = run_cfg.get("demos_image")
        raw_tables = raw_manifest.get("tables", {})
        logical_digests = {
            tbl: str(meta[f"{tbl}_digest"])
            for tbl in ("persons", "households")
            if f"{tbl}_digest" in meta
        }
        commits.append(
            {
                "delta_name": delta_name,
                "consist_run_id": run_id,
                "parents": [str(p) for p in raw_manifest.get("parents", ())],
                "model_name": run_obj.model_name if run_obj is not None else None,
                "container_image": str(raw_image) if raw_image is not None else None,
                "random_seed": int(raw_seed)
                if isinstance(raw_seed, (int, float))
                else None,
                "logical_digests": logical_digests,
                "popdelta_table_ops": _extract_table_ops(
                    raw_tables if isinstance(raw_tables, Mapping) else {}
                ),
            }
        )

    projections: dict[str, Any] = {}
    facet_selection: dict[str, Any] = {}
    imputations: dict[str, Any] = {}
    demand_sqlite_table_digests: dict[str, str] = {}

    demos_diags = sorted(diagnostics_dir.glob("demos_*.json"))
    if demos_diags:
        last_demos = json.loads(demos_diags[-1].read_text(encoding="utf-8"))
        if "projection_metadata" in last_demos:
            projections["demos_to_core"] = last_demos["projection_metadata"]

    if enable_tenure:
        tenure_diags = sorted(diagnostics_dir.glob("tenure_*.json"))
        if tenure_diags:
            last_tenure = json.loads(tenure_diags[-1].read_text(encoding="utf-8"))
            if "projection_metadata" in last_tenure:
                projections["core_to_polaris_tenure"] = last_tenure[
                    "projection_metadata"
                ]

    demand_diag_path = diagnostics_dir / "polaris_demand.json"
    if demand_diag_path.is_file():
        demand_diag = json.loads(demand_diag_path.read_text(encoding="utf-8"))
        if "projection_metadata" in demand_diag:
            projections["core_to_polaris_demand"] = demand_diag["projection_metadata"]
        if isinstance(demand_diag.get("facet_selection"), Mapping):
            facet_selection = dict(demand_diag["facet_selection"])
        if isinstance(demand_diag.get("imputations"), Mapping):
            imputations = dict(demand_diag["imputations"])
        sqlite_summary = demand_diag.get("sqlite_summary")
        if isinstance(sqlite_summary, Mapping) and isinstance(
            sqlite_summary.get("digests"), Mapping
        ):
            demand_sqlite_table_digests = {
                str(k): str(v) for k, v in sqlite_summary["digests"].items()
            }

    lineage_payload: dict[str, Any] = {
        "schema_version": "synergy.lineage.v1",
        "packing_profile": "synergy.core.wide.v1",
        "scenario": scenario,
        "enable_tenure": enable_tenure,
        "commits": commits,
        "projections": projections,
        "facet_selection": facet_selection,
        "imputations": imputations,
        "demand_sqlite_table_digests": demand_sqlite_table_digests,
        "conformance_scope_note": CONFORMANCE_SCOPE_NOTE,
    }
    return atomic_write_json(lineage_payload, out_path)


def validate_transition_decomposition_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate structural integrity and accounting identities of a transition decomposition payload."""
    errors: list[str] = []
    if payload.get("schema_version") != "synergy.transition_decomposition.v1":
        errors.append(f"Unexpected schema_version: {payload.get('schema_version')!r}")
    if payload.get("accounting_verified") is not True:
        errors.append("accounting_verified is not True")

    checks = payload.get("checks", [])
    if not isinstance(checks, list) or not checks:
        errors.append("No accounting checks recorded in transition decomposition.")
    else:
        for check in checks:
            if not isinstance(check, Mapping):
                errors.append(f"Malformed accounting check entry: {check!r}")
                continue
            if not check.get("passed") or check.get("lhs") != check.get("rhs"):
                errors.append(
                    f"Accounting check {check.get('name')} (year={check.get('year')}): "
                    f"{check.get('lhs')} != {check.get('rhs')}"
                )

    rows = payload.get("rows", [])
    if not isinstance(rows, list) or not rows:
        errors.append("Transition decomposition contains no rows.")
    return errors


def _record_check(
    checks: list[AccountingCheck], name: str, year: int, lhs: int, rhs: int
) -> None:
    checks.append(
        AccountingCheck(
            name=name,
            year=year,
            lhs=lhs,
            rhs=rhs,
            passed=(lhs == rhs),
        )
    )


def build_transition_decomposition(
    diagnostics_dir: Path,
    *,
    out_json_path: Path,
    out_md_path: Path,
    enable_tenure: bool,
) -> tuple[Path, Path]:
    """Compile per-step diagnostics into accounting-checked JSON and Markdown summaries."""
    rows: list[TransitionRow] = []
    checks: list[AccountingCheck] = []

    def add_row(
        year: int | str,
        domain: str,
        category: str,
        eligible: int,
        observed: int,
        evidence: str,
        notes: str,
    ) -> None:
        rows.append(
            TransitionRow(
                year=year,
                domain=domain,
                transition_category=category,
                eligible_count=eligible,
                observed_count=observed,
                evidence_kind=evidence,
                notes=notes,
            )
        )

    for diag_file in sorted(diagnostics_dir.glob("demos_*.json")):
        diag = json.loads(diag_file.read_text(encoding="utf-8"))
        year = int(diag["year"])
        total_hh = int(diag["total_households"])
        total_p = int(diag["total_persons"])
        c = diag["counts"]

        surv_hh, new_hh, rem_hh = (
            int(c["surviving_households"]),
            int(c["new_households"]),
            int(c["removed_households"]),
        )
        surv_p, new_p, rem_p = (
            int(c["surviving_persons"]),
            int(c["new_persons"]),
            int(c["removed_persons"]),
        )
        cont_emp = int(c.get("continuing_employed", 0))
        ent_emp = int(c.get("entered_employment", 0))
        exit_emp = int(c.get("exited_employment", 0))
        cont_non = int(c.get("continuing_nonworker", 0))
        new_emp = int(c.get("new_person_employed", 0))
        new_non = int(c.get("new_person_nonworker", 0))

        _record_check(checks, "demos_household_total", year, surv_hh + new_hh, total_hh)
        _record_check(checks, "demos_person_total", year, surv_p + new_p, total_p)
        _record_check(
            checks,
            "demos_surviving_employment_partition",
            year,
            cont_emp + ent_emp + exit_emp + cont_non,
            surv_p,
        )
        _record_check(
            checks,
            "demos_new_person_employment_partition",
            year,
            new_emp + new_non,
            new_p,
        )

        for category, eligible, observed, evidence, notes in (
            (
                "surviving_households",
                total_hh,
                surv_hh,
                "entity_set_diff",
                "Households present in both base and forecast years.",
            ),
            (
                "new_households",
                total_hh,
                new_hh,
                "entity_set_diff",
                "Newly formed or split households in forecast year.",
            ),
            (
                "removed_households",
                surv_hh + rem_hh,
                rem_hh,
                "entity_set_diff",
                "Prior households dissolved or removed in forecast year.",
            ),
            (
                "surviving_persons",
                total_p,
                surv_p,
                "entity_set_diff",
                "Persons surviving from base year to forecast year.",
            ),
            (
                "new_persons",
                total_p,
                new_p,
                "entity_set_diff",
                "New births or entrants in forecast year.",
            ),
            (
                "removed_persons",
                surv_p + rem_p,
                rem_p,
                "entity_set_diff",
                "Prior persons exiting via mortality or removal.",
            ),
            (
                "entered_employment",
                surv_p,
                ent_emp,
                "entity_set_diff",
                "Surviving persons transitioning non-worker -> worker.",
            ),
            (
                "exited_employment",
                surv_p,
                exit_emp,
                "entity_set_diff",
                "Surviving persons transitioning worker -> non-worker.",
            ),
            (
                "explicit_block_hh",
                total_hh,
                int(c.get("explicit_block_hh", 0)),
                "observed_model_flag",
                "Households carrying an explicit block_id from DEMOS.",
            ),
            (
                "preserved_prior_block_hh",
                total_hh,
                int(c.get("preserved_prior_block_hh", 0)),
                "observed_model_flag",
                "Households retaining prior Core block under matching county_fips.",
            ),
            (
                "invalidated_prior_block_hh",
                total_hh,
                int(c.get("invalidated_prior_block_hh", 0)),
                "observed_model_flag",
                "Households whose prior Core block was invalidated on county_fips change.",
            ),
            (
                "county_only_hh",
                total_hh,
                int(c.get("county_only_hh", 0)),
                "observed_model_flag",
                "Households carrying county_fips only without a sub-county block.",
            ),
        ):
            add_row(year, "DEMOS", category, eligible, observed, evidence, notes)

    if enable_tenure:
        for diag_file in sorted(diagnostics_dir.glob("tenure_*.json")):
            diag = json.loads(diag_file.read_text(encoding="utf-8"))
            year = int(diag["year"])
            total_hh = int(diag["total_households"])
            total_p = int(diag["total_persons"])
            eligible_workers = int(diag["eligible_workers"])
            ineligible_persons = int(diag["ineligible_persons"])

            _record_check(
                checks,
                "tenure_worker_eligibility_partition",
                year,
                eligible_workers + ineligible_persons,
                total_p,
            )

            if diag.get("mode") == "init":
                tenure_rows = (
                    (
                        "initialized_households",
                        total_hh,
                        int(diag["initialized_hh"]),
                        "initialization_policy",
                        "Baseline 2010 time_in_home initialized via estimate_time_in_home.",
                    ),
                    (
                        "initialized_workers",
                        eligible_workers,
                        int(diag["initialized_workers"]),
                        "initialization_policy",
                        "Eligible workers initialized via estimate_time_in_job.",
                    ),
                    (
                        "ineligible_nonworkers_null_time_in_job",
                        total_p,
                        ineligible_persons,
                        "initialization_policy",
                        "Non-workers retain NULL time_in_job in Core.",
                    ),
                )
            else:
                hh_carry = int(diag["hh_carry_prior_count"])
                hh_non_carry = int(diag["hh_reset_non_carry_count"])
                p_carry = int(diag["p_carry_prior_count"])
                p_new_worker = int(diag["p_new_worker_or_job_reset_count"])

                _record_check(
                    checks,
                    "tenure_household_carry_partition",
                    year,
                    hh_carry + hh_non_carry,
                    total_hh,
                )
                _record_check(
                    checks,
                    "tenure_worker_carry_partition",
                    year,
                    p_carry + p_new_worker,
                    eligible_workers,
                )
                tenure_rows = (
                    (
                        "household_relocation_hazard_reset",
                        hh_carry,
                        int(diag["hh_hazard_changed_count"]),
                        "observed_model_flag",
                        "Continuing households triggered check_home_location_change reset to 0.0.",
                    ),
                    (
                        "household_new_or_unlinked_reset",
                        total_hh,
                        hh_non_carry,
                        "entity_set_diff",
                        "New or relocated-county households reset time_in_home to 0.0.",
                    ),
                    (
                        "job_change_hazard_reset",
                        p_carry,
                        int(diag["p_hazard_changed_count"]),
                        "observed_model_flag",
                        "Continuing workers triggered check_work_location_change reset to 0.0.",
                    ),
                    (
                        "new_worker_or_workplace_reset",
                        eligible_workers,
                        p_new_worker,
                        "entity_set_diff",
                        "Newly employed or workplace-changed workers reset time_in_job to 0.0.",
                    ),
                    (
                        "ineligible_nonworkers_null_time_in_job",
                        total_p,
                        ineligible_persons,
                        "initialization_policy",
                        "Non-workers retain NULL time_in_job in Core.",
                    ),
                )

            for category, eligible, observed, evidence, notes in tenure_rows:
                add_row(
                    year,
                    "polaris-tenure",
                    category,
                    eligible,
                    observed,
                    evidence,
                    notes,
                )

    demand_imp: dict[str, Any] = {}
    demand_diag_path = diagnostics_dir / "polaris_demand.json"
    if demand_diag_path.is_file():
        demand_diag = json.loads(demand_diag_path.read_text(encoding="utf-8"))
        imp = demand_diag.get("imputations", {})
        demand_imp = dict(imp) if isinstance(imp, Mapping) else {}
        demand_hh = int(demand_diag.get("total_households", 0) or 0)
        demand_workers = int(demand_diag.get("total_workers", 0) or 0)
        final_year = rows[-1]["year"] if rows else "final"
        for category, eligible, count_key, notes in (
            (
                "defaulted_location_hh",
                demand_hh,
                "defaulted_location_hh_count",
                "Households missing spatial location defaulted at POLARIS Demand boundary.",
            ),
            (
                "defaulted_charging_hh",
                demand_hh,
                "defaulted_charging_hh_count",
                "Households missing residential charging flag defaulted to 0.",
            ),
            (
                "defaulted_time_in_home_hh",
                demand_hh,
                "defaulted_time_in_home_hh_count",
                "Households missing time_in_home defaulted at POLARIS Demand boundary.",
            ),
            (
                "defaulted_time_in_job_workers",
                demand_workers,
                "defaulted_time_in_job_worker_count",
                "Workers missing time_in_job defaulted at POLARIS Demand boundary.",
            ),
        ):
            add_row(
                final_year,
                "core_to_polaris_demand",
                category,
                eligible,
                int(imp.get(count_key, 0)),
                "projection_default",
                notes,
            )

    payload: dict[str, Any] = {
        "schema_version": "synergy.transition_decomposition.v1",
        "enable_tenure": enable_tenure,
        "accounting_verified": all(c["passed"] for c in checks),
        "checks": checks,
        "rows": rows,
    }
    errors = validate_transition_decomposition_payload(payload)
    if errors:
        raise ValueError(
            "Transition decomposition accounting failed:\n" + "\n".join(errors)
        )

    caveats = [
        f"> **Scope:** {CONFORMANCE_SCOPE_NOTE}",
        "> **Verification source:** Rendered from manifest-verified `transition_decomposition_2010_2012.json`.",
        "> **Departure boundary:** `vehicles` is an optional Core facet for `core_to_polaris_demand`; `time_in_home` and `time_in_job` share `household_dwelling` and `person_employment` with required Demand attributes (`tenure`, `housing_unit_type`, `employment_status`), so tenure-only departure is controlled via `enable_tenure=False` rather than `omit_facets`.",
    ]
    if demand_imp:
        caveats.append(
            "> **Demand boundary defaults:** "
            f"`vehicles_facet_empty={demand_imp.get('vehicles_facet_empty')}`, "
            f"`defaulted_location_hh_count={demand_imp.get('defaulted_location_hh_count', 0)}`."
        )

    md_lines = [
        "# Longitudinal Transition Decomposition (2010-2012)",
        "",
        *caveats,
        "",
        "| Year | Domain | Transition Category | Eligible Count | Observed Count | Evidence Kind | Notes |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | :--- |",
        *[
            f"| {row['year']} | {row['domain']} | {row['transition_category']} | "
            f"{row['eligible_count']} | {row['observed_count']} | {row['evidence_kind']} | {row['notes']} |"
            for row in rows
        ],
        "",
    ]

    json_written = atomic_write_json(payload, out_json_path)
    md_written = atomic_write_text("\n".join(md_lines), out_md_path, suffix=".md.tmp")
    return json_written, md_written
