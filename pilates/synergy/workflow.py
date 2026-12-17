"""Two-year DEMOS + polaris-tenure pipeline orchestrator for PILATES Synergy."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from consist import Artifact, ExecutionOptions, RunResult, Tracker

from pilates.synergy.config import SynergyConfig
from pilates.synergy.popdelta_driver import PopulationSnapshot, register_popdelta_driver
from pilates.synergy.steps import (
    DEFAULT_TENURE_CONTRACT_PATH,
    DEFAULT_TENURE_SCHEMA_PATH,
    demos_inputs,
    ensure_genesis_store,
    init_tenure_step,
    run_demos_step,
    update_tenure_step,
)
from pilates.synergy.workarounds import check_synergy_dependencies


def _format_step_status(label: str, result: RunResult, elapsed_sec: float) -> str:
    status = (
        f"CACHE HIT ({elapsed_sec:.2f}s)"
        if result.cache_hit
        else f"EXECUTED ({elapsed_sec:.2f}s)"
    )
    return f"  {label}: {status}"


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
    if cfg.staged_dir:
        cfg.staged_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output_dir:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.runs_dir:
        cfg.runs_dir.mkdir(parents=True, exist_ok=True)

    # Link data/small_example into workspace so DEMOS relative config paths resolve
    target_data = ws / "data" / "small_example"
    if not target_data.exists() and cfg.data_input_dir.is_dir():
        target_data.parent.mkdir(parents=True, exist_ok=True)
        try:
            target_data.symlink_to(cfg.data_input_dir, target_is_directory=True)
        except (OSError, NotImplementedError):
            shutil.copytree(cfg.data_input_dir, target_data, dirs_exist_ok=True)

    # Validate base tables
    base_tables_path = cfg.data_input_dir / "small_example_tables.h5"
    if not base_tables_path.is_file():
        raise FileNotFoundError(
            f"DEMOS base tables not found at {base_tables_path}. "
            "Please ensure data/small_example is populated from NatLabRockies/DEMOS."
        )

    # Step 0: Register popdelta Consist driver & initialize genesis commit
    register_popdelta_driver()
    popdelta_dir = cfg.popdelta_dir or (ws / "popdelta_store")
    print("\n--- [Genesis] popdelta Ledger Initialization ---")
    current_pop: PopulationSnapshot | Artifact = ensure_genesis_store(
        base_tables_path, popdelta_dir
    )

    # [Without Consist] No Tracker, mounts, scenario, or schema dependency tracking needed;
    # you would just call the functions and subprocess.run(...) directly in a loop.
    mounts = {
        "inputs": str(cfg.data_input_dir),
        "config": str(cfg.config_dir),
        "staged": str(cfg.staged_dir),
        "outputs": str(cfg.output_dir),
        "popdelta": str(popdelta_dir),
    }
    if DEFAULT_TENURE_CONTRACT_PATH.exists():
        mounts["schemas"] = str(DEFAULT_TENURE_CONTRACT_PATH.parents[1])

    tracker = Tracker(
        run_dir=cfg.runs_dir,
        db_path=str(cfg.db_path),
        mounts=mounts,
        allow_external_paths=True,
    )

    tenure_depends = [
        p
        for p in (DEFAULT_TENURE_SCHEMA_PATH, DEFAULT_TENURE_CONTRACT_PATH)
        if p.is_file()
    ]

    with tracker.scenario("demos_polaris_2010_2012") as sc:
        print("\n--- 2010: polaris-tenure step (init) ---")
        t0 = time.perf_counter()
        init_result = sc.run(
            name="polaris_tenure_2010",
            fn=init_tenure_step,
            inputs={"population": current_pop},
            depends_on=tenure_depends,
            execution_options=ExecutionOptions(
                runtime_kwargs={
                    "popdelta_dir": popdelta_dir,
                    "output_dir": cfg.output_dir / "tenure_2010",
                },
            ),
            config={"forecast_year": 2010},
            year=2010,
        )
        print(
            _format_step_status(
                "[2010] polaris-tenure", init_result, time.perf_counter() - t0
            )
        )
        current_pop = init_result.outputs["population"]

        for base_year, forecast_year in cfg.year_chain:
            print(f"\n--- {base_year} -> {forecast_year}: DEMOS (in-memory store) ---")
            config_name = f"demos_config_{forecast_year}.toml"

            t0 = time.perf_counter()
            sim_result = sc.run(
                name=f"demos_simulate_{forecast_year}",
                fn=run_demos_step,
                inputs={
                    **demos_inputs(cfg.config_dir, cfg.data_input_dir, config_name),
                    "population": current_pop,
                },
                execution_options=ExecutionOptions(
                    runtime_kwargs={
                        "popdelta_dir": popdelta_dir,
                        "staged_dir": cfg.staged_dir,
                        "output_dir": cfg.output_dir,
                        "config_dir": cfg.config_dir,
                        "data_input_dir": cfg.data_input_dir,
                        "config_name": config_name,
                        "demos_image": cfg.demos_image,
                    }
                ),
                config={
                    "base_year": base_year,
                    "forecast_year": forecast_year,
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
            current_pop = sim_result.outputs["population"]

            print(f"\n--- {forecast_year}: polaris-tenure step (update) ---")
            t1 = time.perf_counter()
            tenure_result = sc.run(
                name=f"polaris_tenure_{forecast_year}",
                fn=update_tenure_step,
                inputs={"population": current_pop},
                depends_on=tenure_depends,
                execution_options=ExecutionOptions(
                    runtime_kwargs={
                        "popdelta_dir": popdelta_dir,
                        "output_dir": cfg.output_dir / f"tenure_{forecast_year}",
                    },
                ),
                config={"forecast_year": forecast_year},
                year=forecast_year,
            )
            print(
                _format_step_status(
                    f"[{forecast_year}] polaris-tenure",
                    tenure_result,
                    time.perf_counter() - t1,
                )
            )
            current_pop = tenure_result.outputs["population"]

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
    config = SynergyConfig(workspace_dir=args.workspace)
    run_synergy_workflow(config)


if __name__ == "__main__":
    main()
