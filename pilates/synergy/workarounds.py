"""Workarounds and path resolution helpers for PILATES Synergy workflows.

These helpers isolate upstream gaps and path resolution logic:
- DEMOS local environment: runs DEMOS from local or configured checkouts via
  `DEMOS_PYTHON` rather than requiring a monolithic container.
- popdelta ledger navigation: suffix matching for '<n>_<name>' delta directories
  and on-disk manifest validation.
- Optional dependency detection with actionable guidance.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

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
    "synergy_schema",
)


def check_synergy_dependencies() -> None:
    """Check that optional Synergy dependencies are available.

    Raises:
        ImportError: If any of popdelta, polaris_tenure, or synergy_schema is missing.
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
            "    pip install -e ../synergy-schema\n"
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
    """Validate on-disk manifest digests against newly calculated ctd2 digests.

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


def _atomic_write_via_temp(
    dest: Path, suffix: str, writer: Callable[[Path], None]
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent, prefix=f".{dest.stem}_", suffix=suffix
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest


def atomic_write_text(text: str, dest: Path, *, suffix: str = ".tmp") -> Path:
    """Write UTF-8 text atomically to ``dest`` via a temp file + ``os.replace``."""
    return _atomic_write_via_temp(
        dest, suffix, lambda p: p.write_text(text, encoding="utf-8")
    )


def atomic_write_json(payload: Mapping[str, Any], dest: Path) -> Path:
    """Write a JSON mapping atomically to ``dest`` via a temp file + ``os.replace``."""
    return atomic_write_text(
        json.dumps(payload, indent=2, default=str), dest, suffix=".json.tmp"
    )


def atomic_write_parquet(df: pd.DataFrame, dest: Path) -> Path:
    """Write a pandas DataFrame atomically to Parquet at ``dest``."""
    return _atomic_write_via_temp(
        dest, ".parquet.tmp", lambda p: df.to_parquet(p, index=False)
    )


def read_parquet_table(parquet_path: Path, id_col: str) -> pd.DataFrame:
    """Read a Parquet table, ensuring its primary key is a regular int64 column."""
    df = pd.read_parquet(parquet_path)
    if id_col not in df.columns:
        df = df.reset_index(names=id_col)
    if df[id_col].dtype != np.int64:
        df[id_col] = df[id_col].astype(np.int64)
    return df
