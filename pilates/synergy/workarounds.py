"""Workarounds and path resolution helpers for PILATES Synergy workflows.

These helpers isolate upstream gaps and path resolution logic:
- DEMOS local environment: runs DEMOS from local or configured checkouts via
  `DEMOS_PYTHON` rather than requiring a monolithic container.
- popdelta ledger navigation: suffix matching for '<n>_<name>' delta directories
  and on-disk manifest validation.
- Optional dependency detection with actionable guidance.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

EMPTY_VEHICLES = pd.DataFrame(
    {
        "vehicle_id": pd.Series(dtype="int64"),
        "household_id": pd.Series(dtype="int64"),
    }
)

REQUIRED_SYNERGY_PACKAGES: tuple[str, ...] = (
    "popdelta",
    "polaris_tenure",
)


def check_synergy_dependencies() -> None:
    """Check that optional Synergy dependencies are available.

    Raises:
        ImportError: If any of popdelta, synergy_schema, or polaris_tenure is missing.
    """
    missing: list[str] = []
    for pkg in REQUIRED_SYNERGY_PACKAGES:
        if importlib.util.find_spec(pkg) is None:
            missing.append(pkg)

    if missing:
        missing_str = ", ".join(missing)
        raise ImportError(
            f"Missing required PILATES Synergy dependencies: {missing_str}.\n"
            "These packages are unreleased multi-lab packages and not yet on PyPI.\n"
            "To install them into your PILATES environment from sibling clones, run:\n"
            "    pip install pandera\n"
            "    pip install -e ../popdelta\n"
            "    pip install --no-deps -e ../polaris-tenure\n"
            "(or via requirements-synergy.txt after cloning sibling repos)"
        )


def resolve_demos_python(
    override: Path | str | None = None,
    require_exists: bool = False,
) -> Path:
    """Resolve the Python executable used to execute DEMOS.

    Args:
        override: Explicit path to Python binary.
        require_exists: If True, raise FileNotFoundError if the path does not exist.

    Returns:
        Resolved Path to the Python executable.
    """
    if override is not None:
        candidate = Path(override).expanduser().resolve()
        if require_exists and not candidate.is_file():
            raise FileNotFoundError(
                f"DEMOS Python executable not found at specified path: {candidate}"
            )
        return candidate

    env_py = os.environ.get("DEMOS_PYTHON")
    if env_py:
        candidate = Path(env_py).expanduser().resolve()
        if require_exists and not candidate.is_file():
            raise FileNotFoundError(
                f"DEMOS Python executable not found at DEMOS_PYTHON={env_py}"
            )
        return candidate

    for p in (
        Path.home() / "miniforge3" / "envs" / "demos-env" / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / "demos-env" / "bin" / "python",
        Path.home() / "opt" / "anaconda3" / "envs" / "demos-env" / "bin" / "python",
    ):
        if p.is_file():
            return p.resolve()

    which_py = shutil.which("python")
    candidate = Path(which_py or sys.executable).resolve()
    if require_exists and not candidate.is_file():
        raise FileNotFoundError(
            "DEMOS Python executable not found. Please create the 'demos-env' conda "
            "environment with Python 3.10 and pyarrow, or set the DEMOS_PYTHON environment variable."
        )
    return candidate


def resolve_demos_code_dir(
    override: Path | str | None = None,
    require_exists: bool = False,
) -> Path:
    """Resolve the directory containing DEMOS source code.

    Args:
        override: Explicit path to DEMOS source code directory.
        require_exists: If True, raise FileNotFoundError if the directory does not exist.

    Returns:
        Resolved Path to the DEMOS source directory.
    """
    if override is not None:
        candidate = Path(override).expanduser().resolve()
        if require_exists and not candidate.is_dir():
            raise FileNotFoundError(
                f"DEMOS code directory not found at specified path: {candidate}"
            )
        return candidate

    env_dir = os.environ.get("DEMOS_CODE_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if require_exists and not candidate.is_dir():
            raise FileNotFoundError(
                f"DEMOS code directory not found at DEMOS_CODE_DIR={env_dir}"
            )
        return candidate

    for candidate in (
        Path.home() / "git" / "DEMOS" / "demos",
        Path.home() / "git" / "demos" / "demos",
    ):
        if candidate.is_dir():
            return candidate.resolve()

    fallback = (Path.home() / "git" / "DEMOS" / "demos").resolve()
    if require_exists and not fallback.is_dir():
        raise FileNotFoundError(
            "DEMOS code directory not found. Please clone NatLabRockies/DEMOS (branch feat/parquet-io) "
            "or set the DEMOS_CODE_DIR environment variable."
        )
    return fallback


def resolve_data_dir(
    override: Path | str | None = None,
    require_exists: bool = False,
) -> Path:
    """Resolve the directory containing DEMOS input data (e.g. small_example).

    Args:
        override: Explicit path to DEMOS data directory.
        require_exists: If True, raise FileNotFoundError if the directory does not exist.

    Returns:
        Resolved Path to the data directory.
    """
    if override is not None:
        candidate = Path(override).expanduser().resolve()
        if require_exists and not candidate.is_dir():
            raise FileNotFoundError(
                f"DEMOS data directory not found at specified path: {candidate}"
            )
        return candidate

    env_data = os.environ.get("DEMOS_DATA_DIR")
    if env_data:
        candidate = Path(env_data).expanduser().resolve()
        if require_exists and not candidate.is_dir():
            raise FileNotFoundError(
                f"DEMOS data directory not found at DEMOS_DATA_DIR={env_data}"
            )
        return candidate

    local_input = Path(__file__).parent / "data" / "input"
    for candidate in (
        local_input,
        Path.home() / "git" / "DEMOS" / "data" / "small_example",
        Path.home() / "git" / "demos" / "data" / "small_example",
    ):
        if candidate.is_dir():
            return candidate.resolve()

    fallback = local_input.resolve()
    if require_exists and not fallback.is_dir():
        raise FileNotFoundError(
            "DEMOS small_example data directory not found. Download it into "
            "pilates/synergy/data/input or set the DEMOS_DATA_DIR environment variable."
        )
    return fallback


def demos_code_inputs(code_dir: Path) -> list[tuple[str, Path]]:
    """Local DEMOS .py files tracked as identity_inputs for Consist Tracker.exec."""
    if not code_dir.is_dir():
        return []
    return [
        (f"code/{p.relative_to(code_dir)}", p)
        for p in sorted(code_dir.rglob("*.py"))
        if "__pycache__" not in p.parts and not p.name.startswith(".")
    ]


def delta_name_for(store: Any, logical_name: str) -> str | None:
    """Suffix-matches '<n>_<logical>' delta directories in a popdelta PopulationStore.

    Args:
        store: PopulationStore instance (or mock supporting delta_names()).
        logical_name: Suffix name (e.g. 'tenure_2010', 'year_2011').

    Returns:
        Exact delta directory name, or None if not found.

    Raises:
        ValueError: If multiple delta directories match the suffix.
    """
    names: Sequence[str] = store.delta_names()
    matched = [
        d for d in names if d == logical_name or d.split("_", 1)[-1] == logical_name
    ]
    if len(matched) > 1:
        raise ValueError(f"Ambiguous delta reference {logical_name!r}: {matched}")
    return matched[0] if matched else None


def verify_manifest_digests(
    manifest_path: Path,
    p_digest: str,
    hh_digest: str,
    label: str,
) -> None:
    """Validate on-disk manifest digests against newly calculated ctd1 digests.

    Raises:
        ValueError: If the on-disk delta digests do not match current inputs.
    """
    meta: dict[str, Any] = {}
    if manifest_path.is_file():
        meta = json.loads(manifest_path.read_text(encoding="utf-8")).get("metadata", {})

    stored_p = meta.get("persons_digest")
    stored_hh = meta.get("households_digest")
    if stored_p == p_digest and stored_hh == hh_digest:
        return

    mismatches: list[str] = []
    if stored_p != p_digest:
        mismatches.append(f"  persons: stored {stored_p} != current {p_digest}")
    if stored_hh != hh_digest:
        mismatches.append(f"  households: stored {stored_hh} != current {hh_digest}")

    raise ValueError(
        f"Ledger divergence detected for '{label}'!\n"
        + "\n".join(mismatches)
        + "\nSimulation output changed without a fresh output directory or new delta name."
    )


@dataclass(frozen=True)
class FallbackTenureProjection:
    """Lightweight projection result matching ``synergy_schema`` output fields."""

    households: pd.DataFrame
    persons: pd.DataFrame


def project_demos_to_polaris_tenure_fallback(
    households: Path | pd.DataFrame,
    persons: Path | pd.DataFrame,
    *,
    validate: bool = True,
) -> FallbackTenureProjection:
    """Standalone DEMOS -> polaris-tenure projection when ``synergy-schema`` is absent."""
    del validate
    hh = (
        pd.read_parquet(households)
        if isinstance(households, (str, Path))
        else households.copy()
    )
    p = pd.read_parquet(persons) if isinstance(persons, (str, Path)) else persons.copy()
    if "household_id" not in hh.columns:
        hh = hh.reset_index(names="household_id")
    if "person_id" not in p.columns:
        p = p.reset_index(names="person_id")

    p_agg = pd.DataFrame(
        {
            "Number_of_Children": (p["age"] < 18).groupby(p["household_id"]).sum(),
            "Number_of_Females": (p["sex"] == 2).groupby(p["household_id"]).sum(),
            "Number_of_Students": (p["student"] == 1).groupby(p["household_id"]).sum(),
        }
    )
    hh_m = hh.merge(p_agg, on="household_id", how="left")
    hh_out = (
        pd.DataFrame(
            {
                "household_id": hh_m["household_id"],
                "Income": hh_m["income"].fillna(0.0).astype("float64"),
                "Housing_unit_type": np.where(
                    hh_m["sf_detached"].astype(str) == "yes", 1, 2
                ),
                "Own_Home": np.where(hh_m["tenure"].astype(str) == "1", 1, 0),
                "Number_of_Children": hh_m["Number_of_Children"]
                .fillna(0)
                .astype("int64"),
                "Number_of_Females": hh_m["Number_of_Females"]
                .fillna(0)
                .astype("int64"),
                "Number_of_Students": hh_m["Number_of_Students"]
                .fillna(0)
                .astype("int64"),
                "time_in_home": np.maximum(
                    hh_m["time_in_home"].fillna(0.0).astype("float64")
                    if "time_in_home" in hh_m.columns
                    else 0.0,
                    0.0,
                ),
                "timeframe": (
                    hh_m["timeframe"].astype("float64")
                    if "timeframe" in hh_m.columns
                    else 1.0
                ),
            }
        )
        .sort_values("household_id")
        .reset_index(drop=True)
    )

    primary = set(
        p.sort_values(
            ["household_id", "age", "person_id"], ascending=[True, False, True]
        ).drop_duplicates("household_id")["person_id"]
    )
    p_out = (
        pd.DataFrame(
            {
                "person_id": p["person_id"],
                "household_id": p["household_id"],
                "Age": p["age"].fillna(0.0).astype("float64"),
                "Journey_To_Work_Mode": 1,
                "Income": p["earning"].fillna(0.0).astype("float64"),
                "Gender": p["sex"].fillna(0.0).astype("float64"),
                "Is_Fulltime_Worker": (p["worker"].fillna(0) == 1).astype("float64"),
                "Telecommute_Frequency": 0,
                "Employment_Industry_Base": 0,
                "flexible_work": 0.0,
                "is_primary_driver": p["person_id"].isin(primary),
                "time_in_job": np.maximum(
                    p["time_in_job"].fillna(0.0).astype("float64")
                    if "time_in_job" in p.columns
                    else 0.0,
                    0.0,
                ),
                "timeframe": (
                    p["timeframe"].astype("float64")
                    if "timeframe" in p.columns
                    else 1.0
                ),
            }
        )
        .sort_values("person_id")
        .reset_index(drop=True)
    )
    return FallbackTenureProjection(households=hh_out, persons=p_out)
