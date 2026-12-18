"""Multi-year DEMOS + polaris-tenure pipeline orchestrator for PILATES Synergy."""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from consist import Artifact, ExecutionOptions, RunResult
from consist.manifest import (
    ByteLocationRecord,
    DirectoryRegistryClient,
    ReceiptSet,
    ValidationReceipt,
    verify_manifest,
)

from pilates.synergy.config import SynergyConfig
from pilates.synergy.lineage import (
    build_realization_lineage,
    build_transition_decomposition,
)
from pilates.synergy.popdelta_driver import PopulationSnapshot, register_popdelta_driver
from pilates.synergy.steps import (
    DEFAULT_TENURE_CONTRACT_PATH,
    DEFAULT_TENURE_SCHEMA_PATH,
    demos_inputs,
    ensure_genesis_store,
    export_polaris_demand_step,
    init_tenure_step,
    run_demos_step,
    update_tenure_step,
)
from pilates.synergy.verify import (
    validate_polaris_demand_sqlite,
    validate_wide_core_popdelta_store,
)
from pilates.synergy.workarounds import check_synergy_dependencies

SCENARIO_NAME = "demos_polaris_2010_2012"
REGISTRY_NAMESPACE = "demos-tenure-demo"


def _format_step_status(label: str, result: RunResult, elapsed_sec: float) -> str:
    status = (
        f"CACHE HIT ({elapsed_sec:.2f}s)"
        if result.cache_hit
        else f"EXECUTED ({elapsed_sec:.2f}s)"
    )
    return f"  {label}: {status}"


def _copy_projection_sql_snapshots(projections_dir: Path) -> None:
    """Copy synergy-schema generated.sql snapshots into outputs/projections/."""
    from synergy_schema.projections.core_to_demos.project import (
        DEFAULT_CORE_TO_DEMOS_SQL_PATH,
    )
    from synergy_schema.projections.core_to_polaris_demand.project import (
        DEFAULT_POLARIS_DEMAND_SQL_PATH,
    )
    from synergy_schema.projections.core_to_polaris_tenure.project import (
        DEFAULT_SQL_PATH as DEFAULT_CORE_TO_POLARIS_TENURE_SQL_PATH,
    )
    from synergy_schema.projections.demos_to_core.project import (
        DEFAULT_DEMOS_TO_CORE_SQL_PATH,
    )

    projections_dir.mkdir(parents=True, exist_ok=True)
    snapshots = (
        ("demos_to_core.sql", DEFAULT_DEMOS_TO_CORE_SQL_PATH),
        ("core_to_demos.sql", DEFAULT_CORE_TO_DEMOS_SQL_PATH),
        ("core_to_polaris_tenure.sql", DEFAULT_CORE_TO_POLARIS_TENURE_SQL_PATH),
        ("core_to_polaris_demand.sql", DEFAULT_POLARIS_DEMAND_SQL_PATH),
    )
    for filename, src in snapshots:
        if src.is_file():
            shutil.copy2(src, projections_dir / filename)


def run_synergy_workflow(config: SynergyConfig | None = None) -> Path:
    """Execute the multi-year DEMOS + polaris-tenure Synergy simulation workflow.

    Args:
        config: Optional SynergyConfig instance. If None, default paths are used.

    Returns:
        Path to the completed workspace directory.
    """
    check_synergy_dependencies()
    cfg = config or SynergyConfig()

    ws = cfg.workspace_dir
    ws.mkdir(parents=True, exist_ok=True)

    popdelta_dir = cfg.popdelta_dir
    checkpoints_dir = cfg.checkpoints_dir
    outputs_dir = cfg.outputs_dir
    summaries_dir = cfg.summaries_dir
    projections_dir = cfg.projections_dir
    registry_dir = cfg.registry_dir
    consist_dir = cfg.consist_dir
    staged_dir = cfg.staged_dir
    runs_dir = cfg.runs_dir
    db_path = cfg.db_path
    assert popdelta_dir is not None
    assert checkpoints_dir is not None
    assert outputs_dir is not None
    assert summaries_dir is not None
    assert projections_dir is not None
    assert registry_dir is not None
    assert consist_dir is not None
    assert staged_dir is not None
    assert runs_dir is not None
    assert db_path is not None
    diagnostics_dir = consist_dir / "diagnostics"

    for directory in (
        checkpoints_dir,
        outputs_dir,
        summaries_dir,
        projections_dir,
        consist_dir,
        staged_dir,
        runs_dir,
        diagnostics_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    # Link data/small_example into workspace so DEMOS relative config paths resolve
    target_data = ws / "data" / "small_example"
    if not target_data.exists() and cfg.data_input_dir.is_dir():
        target_data.parent.mkdir(parents=True, exist_ok=True)
        try:
            target_data.symlink_to(cfg.data_input_dir, target_is_directory=True)
        except (OSError, NotImplementedError):
            shutil.copytree(cfg.data_input_dir, target_data, dirs_exist_ok=True)

    base_tables_path = cfg.data_input_dir / "small_example_tables.h5"
    if not base_tables_path.is_file():
        raise FileNotFoundError(
            f"DEMOS base tables not found at {base_tables_path}. "
            "Please ensure data/small_example is populated from NatLabRockies/DEMOS."
        )

    register_popdelta_driver()
    from consist import Tracker

    print("\n--- [Genesis] popdelta Ledger Initialization ---")
    latest_core_pop: PopulationSnapshot | Artifact = ensure_genesis_store(
        base_tables_path, popdelta_dir, checkpoints_dir=checkpoints_dir
    )
    latest_tenure_pop: PopulationSnapshot | Artifact | None = None
    native_hh: Path | Artifact = (
        checkpoints_dir / "y2010" / "demos_native" / "households.parquet"
    )
    native_p: Path | Artifact = (
        checkpoints_dir / "y2010" / "demos_native" / "persons.parquet"
    )

    mounts = {
        "inputs": str(cfg.data_input_dir),
        "config": str(cfg.config_dir),
        "staged": str(staged_dir),
        "outputs": str(outputs_dir),
        "checkpoints": str(checkpoints_dir),
        "popdelta": str(popdelta_dir),
        "consist": str(consist_dir),
    }
    if DEFAULT_TENURE_CONTRACT_PATH.exists():
        mounts["schemas"] = str(DEFAULT_TENURE_CONTRACT_PATH.parents[1])

    tracker = Tracker(
        run_dir=runs_dir,
        db_path=str(db_path),
        mounts=mounts,
        allow_external_paths=True,
    )
    tenure_depends = [
        p
        for p in (DEFAULT_TENURE_SCHEMA_PATH, DEFAULT_TENURE_CONTRACT_PATH)
        if p.is_file()
    ]

    with tracker, tracker.scenario(SCENARIO_NAME) as sc:
        if cfg.enable_tenure:
            print("\n--- 2010: polaris-tenure step (init) ---")
            t0 = time.perf_counter()
            init_result = sc.run(
                name="polaris_tenure_2010",
                fn=init_tenure_step,
                inputs={"population": latest_core_pop},
                depends_on=tenure_depends,
                execution_options=ExecutionOptions(
                    runtime_kwargs={
                        "popdelta_dir": popdelta_dir,
                        "diagnostics_dir": diagnostics_dir,
                    },
                ),
                config={"forecast_year": 2010, "random_seed": cfg.random_seed},
                year=2010,
            )
            print(
                _format_step_status(
                    "[2010] polaris-tenure", init_result, time.perf_counter() - t0
                )
            )
            latest_tenure_pop = init_result.outputs["population"]

        for base_year, forecast_year in cfg.year_chain:
            print(
                f"\n--- {base_year} -> {forecast_year}: DEMOS (native continuation) ---"
            )
            config_name = f"demos_config_{forecast_year}.toml"

            t0 = time.perf_counter()
            sim_result = sc.run(
                name=f"demos_simulate_{forecast_year}",
                fn=run_demos_step,
                inputs={
                    **demos_inputs(cfg.config_dir, cfg.data_input_dir, config_name),
                    "native_households": native_hh,
                    "native_persons": native_p,
                    "prior_core_population": latest_core_pop,
                },
                execution_options=ExecutionOptions(
                    runtime_kwargs={
                        "popdelta_dir": popdelta_dir,
                        "staged_dir": staged_dir,
                        "checkpoints_dir": checkpoints_dir,
                        "config_dir": cfg.config_dir,
                        "data_input_dir": cfg.data_input_dir,
                        "config_name": config_name,
                        "demos_image": cfg.demos_image,
                        "diagnostics_dir": diagnostics_dir,
                    }
                ),
                config={
                    "base_year": base_year,
                    "forecast_year": forecast_year,
                    "random_seed": cfg.random_seed,
                    "demos_image": cfg.demos_image,
                },
                year=forecast_year,
            )
            print(
                _format_step_status(
                    f"[{base_year} -> {forecast_year}] DEMOS",
                    sim_result,
                    time.perf_counter() - t0,
                )
            )
            latest_core_pop = sim_result.outputs["population"]
            native_hh = sim_result.outputs["native_households"]
            native_p = sim_result.outputs["native_persons"]

            if cfg.enable_tenure:
                if latest_tenure_pop is None:
                    raise RuntimeError(
                        "Tenure enabled without an initialized prior tenure population."
                    )
                print(f"\n--- {forecast_year}: polaris-tenure step (update) ---")
                t1 = time.perf_counter()
                tenure_result = sc.run(
                    name=f"polaris_tenure_{forecast_year}",
                    fn=update_tenure_step,
                    inputs={
                        "demographics_pop": latest_core_pop,
                        "prior_tenure_pop": latest_tenure_pop,
                    },
                    depends_on=tenure_depends,
                    execution_options=ExecutionOptions(
                        runtime_kwargs={
                            "popdelta_dir": popdelta_dir,
                            "diagnostics_dir": diagnostics_dir,
                        },
                    ),
                    config={
                        "forecast_year": forecast_year,
                        "random_seed": cfg.random_seed + forecast_year,
                    },
                    year=forecast_year,
                )
                print(
                    _format_step_status(
                        f"[{forecast_year}] polaris-tenure",
                        tenure_result,
                        time.perf_counter() - t1,
                    )
                )
                latest_tenure_pop = tenure_result.outputs["population"]

        final_year = cfg.year_chain[-1][1] if cfg.year_chain else 2010
        final_ckpt_dir = checkpoints_dir / f"y{final_year}"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)

        demand_art: Artifact | None = None
        demand_sqlite_path = final_ckpt_dir / "Demand.sqlite"
        if cfg.emit_polaris_demand:
            print(f"\n--- {final_year}: POLARIS Demand.sqlite export ---")
            t2 = time.perf_counter()
            demand_source = (
                latest_tenure_pop
                if (cfg.enable_tenure and latest_tenure_pop is not None)
                else latest_core_pop
            )
            demand_res = sc.run(
                name=f"polaris_demand_{final_year}",
                fn=export_polaris_demand_step,
                inputs={"population": demand_source},
                execution_options=ExecutionOptions(
                    runtime_kwargs={
                        "sqlite_out_path": demand_sqlite_path,
                        "diagnostics_dir": diagnostics_dir,
                    },
                ),
                config={"omit_facets": list(cfg.polaris_demand_omit_facets)},
                year=final_year,
            )
            print(
                _format_step_status(
                    f"[{final_year}] POLARIS Demand",
                    demand_res,
                    time.perf_counter() - t2,
                )
            )
            demand_art = demand_res.outputs["demand_sqlite"]

        _copy_projection_sql_snapshots(projections_dir)

        lineage_path = build_realization_lineage(
            tracker,
            sc.run_id,
            popdelta_dir,
            diagnostics_dir,
            scenario=SCENARIO_NAME,
            enable_tenure=cfg.enable_tenure,
            out_path=final_ckpt_dir / "realization_lineage.json",
        )
        decomp_json_path, _decomp_md_path = build_transition_decomposition(
            diagnostics_dir,
            out_json_path=summaries_dir / "transition_decomposition_2010_2012.json",
            out_md_path=summaries_dir / "transition_decomposition_2010_2012.md",
            enable_tenure=cfg.enable_tenure,
        )

        lineage_art = sc.seed_artifact(
            "lineage.realization_summary", lineage_path, driver="json"
        )
        decomp_art = sc.seed_artifact(
            "analysis.transition_decomposition", decomp_json_path, driver="json"
        )

        demos_role = (
            "population.demos_2012"
            if final_year == 2012
            else f"population.demos_{final_year}"
        )
        if not isinstance(latest_core_pop, Artifact):
            raise TypeError(
                f"Expected Artifact for {demos_role}, got {type(latest_core_pop).__name__}"
            )
        export_artifacts: dict[str, Artifact] = {
            demos_role: latest_core_pop,
            "lineage.realization_summary": lineage_art,
            "analysis.transition_decomposition": decomp_art,
        }
        export_role_classes: dict[str, str] = {
            demos_role: "checkpoint",
            "lineage.realization_summary": "checkpoint",
            "analysis.transition_decomposition": "summary",
        }
        if cfg.enable_tenure and isinstance(latest_tenure_pop, Artifact):
            export_artifacts["population.core"] = latest_tenure_pop
            export_role_classes["population.core"] = "checkpoint"
        if demand_art is not None:
            export_artifacts["polaris.demand_sqlite"] = demand_art
            export_role_classes["polaris.demand_sqlite"] = "checkpoint"

        manifest_path = final_ckpt_dir / "manifest.json"
        locations_path = final_ckpt_dir / "manifest.locations.json"
        receipts_path = final_ckpt_dir / "manifest.receipts.json"

        manifest, locations = sc.export_manifest(
            artifacts=export_artifacts,
            role_classes=export_role_classes,
            scenario=SCENARIO_NAME,
            meta={
                "enable_tenure": cfg.enable_tenure,
                "packing_profile": "synergy.core.wide.v1",
                "omit_facets": list(cfg.polaris_demand_omit_facets),
            },
            bundle_root=ws,
            manifest_out=manifest_path,
            locations_out=locations_path,
        )

        report = verify_manifest(manifest, locations, bundle_root=ws)
        if not report.ok:
            raise RuntimeError(
                f"Manifest verification failed at export time: "
                f"missing={report.missing_roles}, failed={report.failed_roles}, "
                f"unverified={report.unverified_roles}"
            )

        demos_delta_target = (
            f"year_{final_year}" if cfg.year_chain else "1_initial_commit"
        )
        demos_val = validate_wide_core_popdelta_store(
            popdelta_dir, delta=demos_delta_target
        )
        validation_targets: list[tuple[str, str, Any]] = [
            (demos_role, "population", demos_val),
        ]
        if "population.core" in manifest.entries:
            validation_targets.append(
                (
                    "population.core",
                    "population",
                    validate_wide_core_popdelta_store(
                        popdelta_dir,
                        delta=f"tenure_{final_year}",
                        reuse_from=demos_val,
                        only_facets=("household_dwelling", "person_employment"),
                    ),
                )
            )
        if "polaris.demand_sqlite" in manifest.entries:
            validation_targets.append(
                (
                    "polaris.demand_sqlite",
                    f"checkpoints/y{final_year}/Demand.sqlite",
                    validate_polaris_demand_sqlite(demand_sqlite_path),
                )
            )

        synergy_receipts: list[ValidationReceipt] = []
        for role, rel_location, val_res in validation_targets:
            details = dict(val_res.to_receipt_details(digest_profile="ctd2"))
            details["store_dir"] = rel_location
            synergy_receipts.append(
                ValidationReceipt(
                    role=role,
                    kind=manifest.entries[role].kind,
                    digest=manifest.entries[role].digest,
                    ok=(val_res.status == "passed"),
                    verifier="synergy_schema.conformance",
                    location_checked=rel_location,
                    details=details,
                )
            )

        receipt_set = ReceiptSet(
            manifest_digest=manifest.canonical_digest,
            receipts=(*report.receipts, *synergy_receipts),
        )
        receipt_set.save(receipts_path)

        failed_domain = [r.role for r in synergy_receipts if not r.ok]
        if failed_domain:
            raise RuntimeError(
                f"Domain conformance failed for role(s) {failed_domain}; "
                "refusing to publish approved alias."
            )

        if cfg.publish_local_registry:
            reg_records: list[ByteLocationRecord] = [
                replace(
                    rec,
                    uri=(ws / rec.uri).resolve().as_uri()
                    if "://" not in rec.uri
                    else rec.uri,
                    site="workspace",
                )
                for rec in locations.records()
            ]
            client = DirectoryRegistryClient(registry_dir)
            client.publish_manifest(
                manifest,
                locations=reg_records,
                receipts=receipt_set,
                namespace=REGISTRY_NAMESPACE,
                alias=f"y{final_year}",
            )

    print("\nSynergy DEMOS popdelta workflow complete.")
    return ws


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PILATES Synergy DEMOS popdelta workflow"
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd() / "synergy_workspace",
        help="Target workspace directory",
    )
    args = parser.parse_args()
    config = SynergyConfig(workspace_dir=args.workspace.expanduser().resolve())
    run_synergy_workflow(config)


if __name__ == "__main__":
    main()
