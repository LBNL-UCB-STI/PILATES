"""Compare 3-way Synergy v2 noninterference using canonical ctd2 digests.

Runs or compares three Synergy workflow realizations from identical inputs and
random seeds:
1. ``tenure_disabled``: ``enable_tenure=False``, ``polaris_demand_omit_facets=()``
2. ``tenure_enabled``: ``enable_tenure=True``, ``polaris_demand_omit_facets=()``
3. ``tenure_enabled_departure``: ``enable_tenure=True``, ``polaris_demand_omit_facets=("vehicles",)``

Usage:
    /Users/zaneedell/miniforge3/envs/PILATES/bin/python scripts/synergy_noninterference_check.py \
        --output-dir /tmp/synergy_noninterference
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from consist.digest import digest_table

from pilates.synergy.config import DEFAULT_YEAR_CHAIN, SynergyConfig
from pilates.synergy.workarounds import (
    atomic_write_json,
    atomic_write_text,
    read_parquet_table,
)
from pilates.synergy.workflow import run_synergy_workflow

ARM_SPECS: tuple[tuple[str, bool, tuple[str, ...], str], ...] = (
    ("tenure_disabled", False, (), "Reference (enable_tenure=False)"),
    ("tenure_enabled", True, (), "Tenure enabled (enable_tenure=True)"),
    (
        "tenure_enabled_departure",
        True,
        ("vehicles",),
        "Tenure enabled + consumer departure (omit vehicles)",
    ),
)


def _demos_native_digests(
    ws: Path, year_chain: tuple[tuple[int, int], ...]
) -> dict[str, dict[str, str]]:
    """Compute canonical ctd2 digests for every year's native DEMOS tables."""
    years = [year_chain[0][0], *(forecast_year for _, forecast_year in year_chain)]
    digests: dict[str, dict[str, str]] = {}
    for year in years:
        native_dir = ws / "checkpoints" / f"y{year}" / "demos_native"
        persons_df = read_parquet_table(
            native_dir / "persons.parquet", id_col="person_id"
        )
        households_df = read_parquet_table(
            native_dir / "households.parquet", id_col="household_id"
        )
        digests[f"y{year}"] = {
            "persons": digest_table(persons_df, profile="ctd2"),
            "households": digest_table(households_df, profile="ctd2"),
        }
    return digests


def _load_lineage_summary(
    ws: Path, year_chain: tuple[tuple[int, int], ...]
) -> dict[str, Any]:
    final_year = year_chain[-1][1]
    lineage_path = ws / "checkpoints" / f"y{final_year}" / "realization_lineage.json"
    return json.loads(lineage_path.read_text(encoding="utf-8"))


def _write_synthetic_inputs(base_dir: Path) -> tuple[Path, Path]:
    """Create minimal synthetic DEMOS H5 and TOML configs for --mock mode."""
    data_dir = base_dir / "input"
    config_dir = base_dir / "config"
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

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

    for year in (2011, 2012):
        (config_dir / f"demos_config_{year}.toml").write_text(
            f"base_year = {year - 1}\nforecast_year = {year}\n",
            encoding="utf-8",
        )
    return data_dir, config_dir


def _mock_execute_demos_container(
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
    p = pd.read_parquet(in_dir / "persons.parquet").copy()
    p["age"] = p["age"] + 1
    if forecast_year == 2011:
        p.loc[p["person_id"] == 201, "worker"] = 1
        p.loc[p["person_id"] == 201, "earning"] = 45000.0
    elif forecast_year == 2012:
        p.loc[p["person_id"] == 301, "worker"] = 0
        p.loc[p["person_id"] == 301, "earning"] = 0.0
    out_year_dir = demos_out_dir / f"year_{forecast_year}"
    out_year_dir.mkdir(parents=True, exist_ok=True)
    hh.to_parquet(out_year_dir / "households.parquet", index=False)
    p.to_parquet(out_year_dir / "persons.parquet", index=False)


def compare_arm_results(
    arm_workspaces: dict[str, Path],
    *,
    year_chain: tuple[tuple[int, int], ...] = DEFAULT_YEAR_CHAIN,
) -> dict[str, Any]:
    """Compare logical ctd2 digests and demand outputs across the 3 experiment arms."""
    arms_report: dict[str, Any] = {}
    for arm_name, enable_tenure, omit_facets, label in ARM_SPECS:
        ws = arm_workspaces[arm_name]
        lineage = _load_lineage_summary(ws, year_chain)
        native_digests = _demos_native_digests(ws, year_chain)
        core_year_digests: dict[str, dict[str, str]] = {}
        for commit in lineage.get("commits", []):
            delta_name = str(commit.get("delta_name", ""))
            logical_name = delta_name.split("_", 1)[-1]
            if logical_name.startswith("year_"):
                core_year_digests[logical_name] = dict(
                    commit.get("logical_digests", {})
                )
        facet_sel = (
            lineage.get("facet_selection", {})
            if isinstance(lineage.get("facet_selection"), dict)
            else {}
        )
        arms_report[arm_name] = {
            "label": label,
            "enable_tenure": enable_tenure,
            "omit_facets": list(omit_facets),
            "departed_facets": list(facet_sel.get("departed_facets", [])),
            "demos_native_ctd2": native_digests,
            "core_year_ctd2": core_year_digests,
            "demand_sqlite_ctd2": dict(lineage.get("demand_sqlite_table_digests", {})),
            "manifest_path": str(
                ws / "checkpoints" / f"y{year_chain[-1][1]}" / "manifest.json"
            ),
        }

    ref = arms_report["tenure_disabled"]
    noninterference_checks: list[dict[str, Any]] = []
    all_passed = True

    for arm_name in ("tenure_enabled", "tenure_enabled_departure"):
        cand = arms_report[arm_name]
        for year_key, ref_tables in ref["demos_native_ctd2"].items():
            cand_tables = cand["demos_native_ctd2"].get(year_key, {})
            for tbl in ("persons", "households"):
                passed = ref_tables[tbl] == cand_tables.get(tbl)
                if not passed:
                    all_passed = False
                noninterference_checks.append(
                    {
                        "arm": arm_name,
                        "scope": f"demos_native/{year_key}/{tbl}",
                        "reference_digest": ref_tables[tbl],
                        "candidate_digest": cand_tables.get(tbl),
                        "passed": passed,
                    }
                )
        for delta_key, ref_tables in ref["core_year_ctd2"].items():
            cand_tables = cand["core_year_ctd2"].get(delta_key, {})
            for tbl in ("persons", "households"):
                passed = ref_tables.get(tbl) == cand_tables.get(tbl)
                if not passed:
                    all_passed = False
                noninterference_checks.append(
                    {
                        "arm": arm_name,
                        "scope": f"core/{delta_key}/{tbl}",
                        "reference_digest": ref_tables.get(tbl),
                        "candidate_digest": cand_tables.get(tbl),
                        "passed": passed,
                    }
                )

    demand_HH_differs = ref["demand_sqlite_ctd2"].get("Household") != arms_report[
        "tenure_enabled"
    ]["demand_sqlite_ctd2"].get("Household")
    demand_P_differs = ref["demand_sqlite_ctd2"].get("Person") != arms_report[
        "tenure_enabled"
    ]["demand_sqlite_ctd2"].get("Person")
    coupling_effective = demand_HH_differs and demand_P_differs
    if not coupling_effective:
        all_passed = False

    return {
        "schema_version": "synergy.noninterference_comparison.v1",
        "year_chain": [list(pair) for pair in year_chain],
        "noninterference_verified": all_passed,
        "tenure_coupling_reaches_demand_sqlite": coupling_effective,
        "arms": arms_report,
        "checks": noninterference_checks,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    arms = report["arms"]
    ref_native = arms["tenure_disabled"]["demos_native_ctd2"]
    final_year_key = sorted(ref_native.keys())[-1]

    lines = [
        "# Synergy v2 Three-Way Noninterference Comparison",
        "",
        f"- **Noninterference verified (`demos_native` + `core/year_*` `ctd2` identity):** `{report['noninterference_verified']}`",
        f"- **Tenure coupling reaches `Demand.sqlite` (`Household` & `Person` `ctd2` differ):** `{report['tenure_coupling_reaches_demand_sqlite']}`",
        "",
        "## Arm Summary (Logical `ctd2` Digests, Final Simulated Year)",
        "",
        "| Experiment Arm | `enable_tenure` | `omit_facets` | `departed_facets` | DEMOS Native (`persons` / `households`) | `Demand.sqlite` (`Household` / `Person`) |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for arm_name, _, _, _ in ARM_SPECS:
        arm = arms[arm_name]
        nat = arm["demos_native_ctd2"][final_year_key]
        dem = arm["demand_sqlite_ctd2"]
        nat_short = f"`{nat['persons'][:23]}...` / `{nat['households'][:23]}...`"
        dem_short = (
            f"`{dem.get('Household', 'n/a')[:23]}...` / "
            f"`{dem.get('Person', 'n/a')[:23]}...`"
        )
        lines.append(
            f"| {arm['label']} | `{arm['enable_tenure']}` | `{arm['omit_facets']}` | "
            f"`{arm['departed_facets']}` | {nat_short} | {dem_short} |"
        )

    lines.extend(
        [
            "",
            "## Check Details",
            "",
            f"Total logical table equality checks passed: "
            f"**{sum(1 for c in report['checks'] if c['passed'])} / {len(report['checks'])}**.",
            "",
            "> `popdelta_chain_v1` physical chain digests differ intentionally across arms because tenure commits and `consist_run_id` differ; logical `ctd2` table digests prove DEMOS native continuation is bit-for-bit invariant.",
            "",
        ]
    )
    return "\n".join(lines)


def run_noninterference_check(
    output_dir: Path,
    *,
    mock: bool = False,
    keep_workspaces: bool = False,
    year_chain: tuple[tuple[int, int], ...] = DEFAULT_YEAR_CHAIN,
    random_seed: int = 100,
) -> dict[str, Any]:
    """Execute the 3-way Synergy experiment and write JSON/Markdown comparison outputs."""
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ws_parent = output_dir / ("workspaces" if keep_workspaces else ".tmp_workspaces")
    ws_parent.mkdir(parents=True, exist_ok=True)

    try:
        mock_inputs: tuple[Path, Path] | None = None
        if mock:
            mock_inputs = _write_synthetic_inputs(ws_parent / "_mock_inputs")

        arm_workspaces: dict[str, Path] = {}
        for arm_name, enable_tenure, omit_facets, _label in ARM_SPECS:
            ws = ws_parent / arm_name
            cfg_kwargs: dict[str, Any] = {
                "workspace_dir": ws,
                "enable_tenure": enable_tenure,
                "polaris_demand_omit_facets": omit_facets,
                "year_chain": year_chain,
                "random_seed": random_seed,
            }
            if mock_inputs is not None:
                cfg_kwargs["data_input_dir"] = mock_inputs[0]
                cfg_kwargs["config_dir"] = mock_inputs[1]
            cfg = SynergyConfig(**cfg_kwargs)

            if mock:
                with patch(
                    "pilates.synergy.steps._execute_demos_container",
                    new=_mock_execute_demos_container,
                ):
                    arm_workspaces[arm_name] = run_synergy_workflow(cfg)
            else:
                arm_workspaces[arm_name] = run_synergy_workflow(cfg)

        report = compare_arm_results(arm_workspaces, year_chain=year_chain)
        atomic_write_json(report, output_dir / "noninterference_comparison.json")
        atomic_write_text(
            _render_markdown(report),
            output_dir / "noninterference_comparison.md",
            suffix=".md.tmp",
        )
        return report
    finally:
        if not keep_workspaces:
            shutil.rmtree(ws_parent, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 3-way Synergy v2 noninterference comparison using ctd2 digests."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/synergy_noninterference"),
        help="Directory where comparison JSON and Markdown artifacts will be written.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic data and mocked DEMOS execution (no Docker required).",
    )
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Retain the 3 per-arm Synergy workspaces under <output-dir>/workspaces.",
    )
    args = parser.parse_args()
    report = run_noninterference_check(
        args.output_dir,
        mock=args.mock,
        keep_workspaces=args.keep_workspaces,
    )
    print(f"Noninterference verified: {report['noninterference_verified']}")
    print(
        "Tenure coupling reaches Demand.sqlite: "
        f"{report['tenure_coupling_reaches_demand_sqlite']}"
    )
    print(f"Artifacts written to: {args.output_dir}")
    if not report["noninterference_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
