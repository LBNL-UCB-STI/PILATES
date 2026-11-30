from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import h5py
import pandas as pd

from pilates.config.models import SettingsLike
from pilates.utils.settings_helper import get as get_setting

USIM_POPULATION_HOUSEHOLDS_TABLE = "usim_population_households_table"
USIM_POPULATION_PERSONS_TABLE = "usim_population_persons_table"
USIM_POPULATION_JOBS_TABLE = "usim_population_jobs_table"
USIM_POPULATION_BLOCKS_TABLE = "usim_population_blocks_table"

logger = logging.getLogger(__name__)


POPULATION_TABLE_BY_KEY: Dict[str, str] = {
    USIM_POPULATION_HOUSEHOLDS_TABLE: "households",
    USIM_POPULATION_PERSONS_TABLE: "persons",
    USIM_POPULATION_JOBS_TABLE: "jobs",
    USIM_POPULATION_BLOCKS_TABLE: "blocks",
}


def create_usim_population_source_snapshot(
    *, source_h5: Path, destination_h5: Path, year: int
) -> Path:
    """Copy and validate one exact-year population-source HDF5 output."""
    source = Path(source_h5)
    destination = Path(destination_h5)
    if not source.is_file():
        raise FileNotFoundError(f"Population-source H5 input does not exist: {source}")
    if source.resolve() == destination.resolve() or (
        destination.exists() and source.samefile(destination)
    ):
        raise ValueError("Population-source H5 destination must differ from source")
    with h5py.File(source, "r") as handle:
        year_group = handle.get(str(year))
        missing = [
            name
            for name in POPULATION_TABLE_BY_KEY.values()
            if name not in handle
            and not (isinstance(year_group, h5py.Group) and name in year_group)
        ]
    if missing:
        raise RuntimeError(
            "UrbanSim population-source snapshot is missing population tables: "
            f"h5_path={source} year={year} "
            f"missing={['/' + name for name in missing]}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    alias_result = ensure_usim_population_year_table_aliases(
        h5_path=str(destination), year=year
    )
    if alias_result["missing_root"]:
        raise RuntimeError("Population-source snapshot aliases are incomplete")
    resolve_usim_population_table_paths(
        h5_path=str(destination), year=year, require_exact_year=True
    )
    return destination


def ensure_usim_population_year_table_aliases(
    *,
    h5_path: str,
    year: int,
) -> Dict[str, list[str]]:
    """
    Ensure UrbanSim population tables exist at both root and year-scoped paths.

    UrbanSim forecast outputs may expose tables under ``/<year>/<table_name>``
    (the native simulation output format) or at root keys such as
    ``/<table_name>`` (the base-year datastore format). Downstream consumers
    may require exact-year paths (e.g. ActivitySim) or root paths (e.g.
    acceptance checkers and legacy tools).

    HDF5 hard links bidirectionalize these aliases so that both namespaces
    reference the same underlying datasets without duplicating table data.
    """
    created: list[str] = []
    existing: list[str] = []
    missing_root: list[str] = []
    with h5py.File(h5_path, "r+") as handle:
        year_group = handle.require_group(str(year))
        for table_name in POPULATION_TABLE_BY_KEY.values():
            year_key = f"/{year}/{table_name}"
            root_key = f"/{table_name}"
            in_year = table_name in year_group
            in_root = table_name in handle

            if not in_year and not in_root:
                missing_root.append(root_key)
                continue

            if in_root and not in_year:
                year_group[table_name] = handle[table_name]
                created.append(year_key)
            elif in_year and not in_root:
                handle[table_name] = year_group[table_name]
                created.append(root_key)
                existing.append(year_key)
            else:
                existing.append(year_key)
    return {
        "created": created,
        "existing": existing,
        "missing_root": missing_root,
    }


def _year_from_usim_model_data_filename(h5_path: str) -> Optional[int]:
    match = re.fullmatch(
        r"model_data_(\d{4})(?:_population_source)?\.h5", Path(h5_path).name
    )
    if match is None:
        return None
    return int(match.group(1))


def _validate_usim_h5_filename_year(*, h5_path: str, year: Optional[int]) -> None:
    filename_year = _year_from_usim_model_data_filename(h5_path)
    if filename_year is None or year is None or filename_year == year:
        return
    raise ValueError(
        "UrbanSim population source H5 filename/year mismatch. "
        f"h5_path={h5_path} filename_year={filename_year} requested_year={year}. "
        f"A year-named model_data_<year>.h5 file must be resolved with its "
        f"matching population year; this usually means the binding layer selected "
        f"the wrong UrbanSim datastore."
    )


def resolve_usim_h5_table_key(
    store: pd.HDFStore,
    *,
    year: Optional[int],
    table: str,
    allow_root_fallback: bool = True,
    nearest_year_fallback: bool = True,
) -> str:
    """
    Resolve an UrbanSim table path inside a datastore H5.

    Prefer an exact year-scoped table when ``year`` is provided, then fall back
    to the root table and finally to the nearest available year-scoped variant.
    """
    if year is not None:
        year_key = f"/{year}/{table}"
        if year_key in store:
            return year_key
    else:
        year_key = f"/{table}"

    root_key = f"/{table}"
    if allow_root_fallback and (table in store or root_key in store):
        return root_key

    if nearest_year_fallback:
        suffix = f"/{table}"
        year_scoped_candidates = []
        for key in store.keys():
            if not key.endswith(suffix):
                continue
            parts = key.strip("/").split("/")
            if len(parts) != 2:
                continue
            year_token, table_token = parts
            if table_token != table or not year_token.isdigit():
                continue
            year_scoped_candidates.append((int(year_token), key))

        if year_scoped_candidates:
            if year is None:
                return min(year_scoped_candidates, key=lambda entry: entry[0])[1]
            prior_or_equal = [
                entry for entry in year_scoped_candidates if entry[0] <= year
            ]
            if prior_or_equal:
                return max(prior_or_equal, key=lambda entry: entry[0])[1]
            return min(year_scoped_candidates, key=lambda entry: entry[0])[1]

    return year_key


def fingerprint_usim_h5_table(
    *,
    h5_path: str,
    year: Optional[int],
    table: str,
    allow_root_fallback: bool = True,
    nearest_year_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Return a stable semantic fingerprint for one UrbanSim H5 table.

    The fingerprint is deliberately table-scoped instead of whole-file scoped:
    ATLAS cache identity depends on the selected population table, not on
    unrelated H5 metadata or tables that ATLAS does not consume for that
    decision point.
    """
    with pd.HDFStore(h5_path, mode="r") as store:
        table_path = resolve_usim_h5_table_key(
            store,
            year=year,
            table=table,
            allow_root_fallback=allow_root_fallback,
            nearest_year_fallback=nearest_year_fallback,
        )
        if table_path not in store:
            available = sorted(store.keys())
            raise KeyError(
                "UrbanSim H5 table fingerprint target is missing. "
                f"h5_path={h5_path} year={year} table={table} "
                f"resolved_table_path={table_path} available={available}"
            )
        frame = store[table_path]

    metadata = {
        "fingerprint_version": "usim_h5_table_v1",
        "requested_year": year,
        "table": table,
        "resolved_table_path": table_path,
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "index_name": None if frame.index.name is None else str(frame.index.name),
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    digest.update(b"\0")
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(
        dtype="uint64",
        copy=False,
    )
    digest.update(row_hashes.tobytes())
    metadata["sha256"] = digest.hexdigest()
    return metadata


def resolve_usim_population_table_paths(
    *,
    h5_path: str,
    year: Optional[int],
    require_exact_year: bool = False,
) -> Dict[str, str]:
    """
    Resolve the exact UrbanSim tables that represent one population slice.
    """
    if require_exact_year and year is None:
        raise ValueError(
            "Exact-year UrbanSim population table resolution requires a year."
        )
    _validate_usim_h5_filename_year(h5_path=h5_path, year=year)
    with pd.HDFStore(h5_path, mode="r") as store:
        resolved = {
            semantic_key: resolve_usim_h5_table_key(
                store,
                year=year,
                table=table_name,
                allow_root_fallback=not require_exact_year,
                nearest_year_fallback=not require_exact_year,
            )
            for semantic_key, table_name in POPULATION_TABLE_BY_KEY.items()
        }
        missing = [
            table_path for table_path in resolved.values() if table_path not in store
        ]
        if missing:
            available = sorted(store.keys())
            raise KeyError(
                "UrbanSim population source is missing required tables. "
                f"h5_path={h5_path} year={year} require_exact_year={require_exact_year} "
                f"missing={missing} available={available}"
            )
        return resolved


def reconcile_usim_population_table_paths(
    *,
    h5_path: str,
    year: Optional[int],
    provided_paths: Optional[Mapping[str, str]] = None,
    require_exact_year: bool = False,
) -> Dict[str, str]:
    """
    Validate optional pre-resolved table paths against the actual H5 contents.

    When stale metadata points at tables that are not present in the bound H5,
    fall back to year-aware resolution for just those missing entries.
    """
    if require_exact_year and year is None:
        raise ValueError(
            "Exact-year UrbanSim population table reconciliation requires a year."
        )
    _validate_usim_h5_filename_year(h5_path=h5_path, year=year)
    normalized_provided = {
        semantic_key: (
            table_path
            if str(table_path).startswith("/")
            else f"/{str(table_path).lstrip('/')}"
        )
        for semantic_key, table_path in (provided_paths or {}).items()
        if table_path
    }
    with pd.HDFStore(h5_path, mode="r") as store:
        resolved: Dict[str, str] = {}
        for semantic_key, table_name in POPULATION_TABLE_BY_KEY.items():
            provided_path = normalized_provided.get(semantic_key)
            exact_year_path = f"/{year}/{table_name}" if year is not None else None
            if provided_path and provided_path in store:
                if (
                    exact_year_path is not None
                    and provided_path != exact_year_path
                    and exact_year_path in store
                ):
                    logger.warning(
                        "Ignoring stale pre-resolved UrbanSim population table "
                        "path for %s: provided=%s selected=%s year=%s",
                        semantic_key,
                        provided_path,
                        exact_year_path,
                        year,
                    )
                    resolved[semantic_key] = exact_year_path
                    continue
                if require_exact_year and exact_year_path is not None:
                    resolved[semantic_key] = exact_year_path
                    continue
                resolved[semantic_key] = provided_path
                continue
            resolved[semantic_key] = resolve_usim_h5_table_key(
                store,
                year=year,
                table=table_name,
                allow_root_fallback=not require_exact_year,
                nearest_year_fallback=not require_exact_year,
            )

        missing = [
            table_path for table_path in resolved.values() if table_path not in store
        ]
        if missing:
            available = sorted(store.keys())
            raise KeyError(
                "UrbanSim population source is missing required tables. "
                f"h5_path={h5_path} year={year} require_exact_year={require_exact_year} "
                f"missing={missing} available={available}"
            )
        return resolved


def resolve_urbansim_region_id(settings: SettingsLike) -> str:
    """Resolve the active UrbanSim region identifier from settings."""
    urbansim_cfg = get_setting(settings, "urbansim")
    region = get_setting(settings, "run.region")
    if urbansim_cfg is not None and region:
        region_map = get_setting(
            urbansim_cfg, "region_mappings.region_to_region_id", {}
        )
        if isinstance(region_map, Mapping) and region in region_map:
            mapped = region_map[region]
            if mapped is not None and str(mapped).strip():
                return str(mapped)

    explicit_region_id = (
        get_setting(urbansim_cfg, "region_id") if urbansim_cfg is not None else None
    )
    if explicit_region_id is not None and str(explicit_region_id).strip():
        return str(explicit_region_id)

    raise ValueError(
        f"Could not resolve UrbanSim region_id for region={region!r} from "
        "urbansim.region_mappings.region_to_region_id or urbansim.region_id."
    )


def get_usim_datastore_fname(
    settings: SettingsLike,
    io: str,
    year: Optional[int] = None,
) -> str:
    """Construct the UrbanSim datastore filename for 'input' or 'output'."""
    if io == "output":
        if year is None:
            raise ValueError("year is required when io='output'")
        output_template = get_setting(settings, "urbansim.output_file_template")
        if not output_template:
            raise ValueError("urbansim.output_file_template is not configured")
        return str(output_template).format(year=year)
    if io == "input":
        input_template = get_setting(settings, "urbansim.input_file_template")
        if not input_template:
            raise ValueError("urbansim.input_file_template is not configured")
        region_id = resolve_urbansim_region_id(settings)
        return str(input_template).format(region_id=region_id)
    raise ValueError(f"Invalid io parameter: {io}. Must be either 'input' or 'output'")
