import logging
import re
import shutil
from pathlib import Path

from consist.digest import file_sha256
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import os
from typing import Tuple, Optional, Dict, Any, Mapping

from pilates.config import PilatesConfig
from pilates.activitysim.outputs import (
    ActivitySimPostprocessOutputs,
    ActivitySimRunOutputs,
)
from pilates.generic.postprocessor import GenericPostprocessor
from pilates.activitysim.outputs import (
    normalize_asim_output_key,
    has_asim_run_marker,
    configured_asim_output_keys,
)
from pilates.activitysim.runner import (
    asim_required_run_output_paths,
    asim_runtime_zarr_path,
    asim_staged_input_paths,
)
from pilates.workflows.artifact_keys import USIM_DATASTORE_H5, ZARR_SKIMS
from pilates.utils.io import is_land_use_enabled
from pilates.utils.settings_helper import get as get_setting
from pilates.workflows.scope import StepScope, resolve_forecast_year
from pilates.workspace import Workspace

logger = logging.getLogger(__name__)


def _postprocess_output_stem(output_key: str) -> str:
    return re.sub(r"_asim_out$", "", output_key)


def _atlas_owns_vehicle_ownership(settings: PilatesConfig) -> bool:
    """Return whether ATLAS, rather than ActivitySim, owns household cars."""

    if not bool(settings.vehicle_ownership_model_enabled):
        return False
    run_cfg = settings.run
    if run_cfg is None:
        return False
    models = run_cfg.models
    if models is None:
        return False
    return models.vehicle_ownership == "atlas"


def _align_overlay_series(series: pd.Series, target_dtype: Any) -> pd.Series:
    """
    Align overlay series dtype to match target column dtype safely.

    Handles conversions between numeric ActivitySim outputs (which may contain
    NaN or -1 for unassigned locations) and target UrbanSim dtypes (such as
    Arrow string arrays, object strings, nullable or non-nullable integers).
    """
    if series.dtype == target_dtype:
        return series

    if pd.api.types.is_string_dtype(target_dtype):
        if pd.api.types.is_numeric_dtype(series.dtype):
            numeric = pd.to_numeric(series, errors="coerce")
            valid_numeric = numeric.dropna()
            if not valid_numeric.empty and (valid_numeric % 1 == 0).all():
                int_candidate = numeric.round().astype("Int64")
                if target_dtype is object or target_dtype == "object":
                    return int_candidate.astype(pd.StringDtype()).astype(object)
                return int_candidate.astype(target_dtype)
        if target_dtype is object or target_dtype == "object":
            return series.astype(object)
        return series.astype(target_dtype)

    if pd.api.types.is_integer_dtype(target_dtype):
        numeric = pd.to_numeric(series, errors="coerce")
        if isinstance(
            target_dtype,
            (pd.Int64Dtype, pd.Int32Dtype, pd.Int16Dtype, pd.Int8Dtype),
        ) or (
            isinstance(target_dtype, pd.ArrowDtype) and target_dtype.kind in ("i", "u")
        ):
            return numeric.round().astype("Int64").astype(target_dtype)
        return numeric.fillna(-1).round().astype(target_dtype)

    if pd.api.types.is_float_dtype(target_dtype):
        return pd.to_numeric(series, errors="coerce").astype(target_dtype)

    return series.astype(target_dtype)


def _read_household_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".gz"}:
        return pd.read_csv(path)
    if path.suffix == "" and path.is_file():
        with path.open("rb") as handle:
            magic = handle.read(4)
        if magic == b"PAR1":
            return pd.read_parquet(path)
        if magic[:2] == b"\x1f\x8b":
            return pd.read_csv(path, compression="gzip")
        return pd.read_csv(path)
    raise ValueError(
        f"Cannot restore ATLAS household cars from unsupported table format: {path}"
    )


def _write_household_table(table: pd.DataFrame, path: Path) -> None:
    if path.suffix == ".parquet":
        table.to_parquet(path)
        return
    if path.suffix in {".csv", ".gz"}:
        table.to_csv(path)
        return
    raise ValueError(
        f"Cannot restore ATLAS household cars to unsupported table format: {path}"
    )


def _household_index(table: pd.DataFrame, *, path: Path) -> pd.DataFrame:
    """Normalize a household table to a unique integer household_id index."""

    if table.index.name == "household_id":
        normalized = table.copy()
    elif "household_id" in table.columns:
        normalized = table.set_index("household_id", drop=True)
    else:
        raise ValueError(
            "ATLAS household cars handoff requires a household_id column or index; "
            f"path={path}"
        )

    numeric_ids = pd.to_numeric(
        pd.Series(normalized.index, index=normalized.index), errors="coerce"
    )
    invalid_ids = numeric_ids.isna() | (numeric_ids % 1 != 0)
    if invalid_ids.any() or normalized.index.has_duplicates:
        invalid_or_duplicate = invalid_ids.to_numpy() | normalized.index.duplicated()
        sample = normalized.index[invalid_or_duplicate].tolist()[:10]
        raise ValueError(
            "ATLAS household cars handoff requires unique integer household_id values; "
            f"path={path} sample={sample}"
        )
    normalized.index = pd.Index(numeric_ids.astype("int64"), name="household_id")
    return normalized


def restore_atlas_household_cars(
    *,
    households_output_path: Path,
    households_input_path: Path,
    allow_subsample: bool = False,
) -> str:
    """Restore ATLAS-owned ``cars`` into ActivitySim's final households table.

    ActivitySim can retain a historical ``auto_ownership`` column even when its
    ownership model is disabled.  The input table is the authoritative handoff
    from ATLAS, so require an exact household-id match and preserve the stale
    ActivitySim column separately for diagnostics.  When ``allow_subsample`` is
    True (e.g., ``iteration > 0`` with ``replan_hh_samp_size > 0``), output
    households may be a strict subset of input households.
    """

    output_households = _household_index(
        _read_household_table(households_output_path), path=households_output_path
    )
    input_households = _household_index(
        _read_household_table(households_input_path), path=households_input_path
    )
    if "cars" not in input_households.columns:
        raise ValueError(
            "ATLAS household cars handoff requires canonical 'cars' in the "
            f"ActivitySim household input; path={households_input_path}"
        )

    missing_from_input = output_households.index.difference(input_households.index)
    missing_from_output = (
        pd.Index([])
        if allow_subsample
        else input_households.index.difference(output_households.index)
    )
    if len(missing_from_input) or len(missing_from_output):
        raise ValueError(
            "ATLAS household cars handoff requires exact household-id coverage; "
            f"output_path={households_output_path} input_path={households_input_path} "
            f"missing_from_input={missing_from_input.tolist()[:10]} "
            f"missing_from_output={missing_from_output.tolist()[:10]}"
        )

    cars = pd.to_numeric(input_households["cars"], errors="coerce")
    invalid_cars = cars.isna() | (cars % 1 != 0) | (cars < 0)
    if invalid_cars.any():
        sample = cars.loc[invalid_cars].head(10).to_dict()
        raise ValueError(
            "ATLAS household cars handoff requires non-negative integer 'cars'; "
            f"input_path={households_input_path} sample={sample}"
        )

    output_households["cars"] = cars.astype("int64").reindex(output_households.index)
    _write_household_table(output_households, households_output_path)
    digest = file_sha256(households_output_path)
    logger.info(
        "Restored ATLAS-authoritative cars into ActivitySim households output: "
        "output=%s input=%s households=%s",
        households_output_path,
        households_input_path,
        len(output_households),
    )
    return digest


def _activitysim_iteration_output_paths(
    settings: PilatesConfig,
    state: StepScope,
    workspace: Workspace,
) -> Dict[str, str]:
    year = getattr(state, "year", getattr(state, "current_year", None))
    if year is None:
        return {}
    iteration = getattr(state, "iteration", getattr(state, "current_inner_iter", 0))
    iteration_dir = (
        Path(workspace.get_asim_output_dir()) / f"year-{year}-iteration-{iteration}"
    )
    return {
        output_key: str(
            iteration_dir / f"{_postprocess_output_stem(output_key)}.parquet"
        )
        for output_key in configured_asim_output_keys(settings)
    }


def _activitysim_archived_input_paths(
    state: StepScope,
    workspace: Workspace,
) -> Dict[str, str]:
    year = getattr(state, "forecast_year", None)
    if year is None:
        year = getattr(state, "year", getattr(state, "current_year", None))
    if year is None:
        return {}
    iteration = getattr(state, "iteration", getattr(state, "current_inner_iter", 0))
    archived_inputs_dir = (
        Path(workspace.get_asim_output_dir())
        / f"inputs-year-{year}-iteration-{iteration}"
    )
    return {
        "asim_input_households_csv_archived": str(
            archived_inputs_dir / "households.csv"
        ),
        "asim_input_persons_csv_archived": str(archived_inputs_dir / "persons.csv"),
        "asim_input_land_use_csv_archived": str(archived_inputs_dir / "land_use.csv"),
        "asim_input_skims_omx_archived": str(archived_inputs_dir / "skims.omx"),
    }


def _next_iter_usim_input_store_path(
    settings: PilatesConfig,
    workspace: Workspace,
    state: StepScope,
) -> Optional[str]:
    """Path of the canonical USIM input store that the asim postprocess writes
    the merged next-iteration input to.

    Must match the filename the urbansim postprocess writes to (see
    ``pilates/urbansim/postprocessor.py:create_next_iter_usim_data``); the two
    postprocessors are sequential and produce successive versions of the same
    artifact. Writing to ``model_data_<year>.h5`` instead would clobber the
    urbansim run output and destroy its ``/<year>/``-prefixed table layout.
    """
    try:
        datastore_name = get_usim_datastore_fname(settings, io="input")
    except Exception:
        return None
    return os.path.join(workspace.get_usim_mutable_data_dir(), datastore_name)


def _load_asim_outputs(
    settings,
    workspace: Workspace,
    state: StepScope,
    fallback_dir: Optional[str] = None,
    raw_outputs: Optional[ActivitySimRunOutputs] = None,
):
    prefix = settings.activitysim.output_tables["prefix"]
    output_tables = settings.activitysim.output_tables["tables"]
    asim_output_dict = {}
    asim_output_dir = workspace.get_asim_output_dir()
    has_bound_raw_outputs = bool(
        raw_outputs is not None
        and raw_outputs.raw_outputs
        and all(os.path.isfile(str(p)) for p in raw_outputs.raw_outputs.values())
    )
    allow_final_pipeline = has_bound_raw_outputs or has_asim_run_marker(
        asim_output_dir, state.current_year, state.current_inner_iter
    )
    if not allow_final_pipeline:
        logger.warning(
            "ASim success marker not found for year %s iteration %s; "
            "skipping final_pipeline outputs.",
            state.current_year,
            state.current_inner_iter,
        )
    for table_name in output_tables:
        bound_path = None
        if raw_outputs is not None and raw_outputs.raw_outputs:
            bound_path = raw_outputs.raw_outputs.get(
                f"{table_name}_asim_out"
            ) or raw_outputs.raw_outputs.get(f"{table_name}_asim_out_temp")
        file_format = settings.activitysim.file_format
        if file_format == "parquet":
            if bound_path is not None and os.path.isfile(str(bound_path)):
                table = pd.read_parquet(bound_path)
            else:
                file_name = "%s%s.parquet" % (prefix, table_name)
                file_path = os.path.join(
                    asim_output_dir, "final_pipeline", table_name, "final.parquet"
                )
                if allow_final_pipeline:
                    try:
                        table = pd.read_parquet(file_path)
                    except FileNotFoundError:
                        if fallback_dir:
                            fallback_path = os.path.join(
                                fallback_dir, f"{table_name}.parquet"
                            )
                            try:
                                table = pd.read_parquet(fallback_path)
                            except FileNotFoundError:
                                logger.warning(
                                    "Parquet file not found: %s (fallback: %s)",
                                    file_path,
                                    fallback_path,
                                )
                                continue
                        else:
                            logger.warning("Parquet file not found: %s", file_path)
                            continue
                else:
                    if fallback_dir:
                        fallback_path = os.path.join(
                            fallback_dir, f"{table_name}.parquet"
                        )
                        try:
                            table = pd.read_parquet(fallback_path)
                        except FileNotFoundError:
                            logger.warning(
                                "Parquet file not found (final_pipeline ignored): %s",
                                fallback_path,
                            )
                            continue
                    else:
                        logger.warning(
                            "Parquet file not found; final_pipeline ignored and no fallback provided: %s",
                            file_path,
                        )
                        continue
        else:
            file_name = "%s%s.csv" % (prefix, table_name)
            file_path = (
                str(bound_path)
                if bound_path is not None and os.path.isfile(str(bound_path))
                else os.path.join(asim_output_dir, file_name)
            )
            if table_name == "persons":
                index_col = "person_id"
            elif table_name == "households":
                index_col = "household_id"
            else:
                index_col = None
            try:
                table = pd.read_csv(file_path, index_col=index_col)
            except FileNotFoundError:
                logger.warning("CSV file not found: %s", file_path)
                continue

        if "block_id" in table.columns:
            table["block_id"] = table["block_id"].astype(str).str.zfill(15)
        if "lcm_county_id" in table.columns:
            table["lcm_county_id"] = table["lcm_county_id"].astype(str).str.zfill(5)

        asim_output_dict[table_name] = table

    return asim_output_dict


from pilates.urbansim.vacancy import (
    clamp_residential_units_table,
    log_vacancy_sanitization_report,
    resolve_urbansim_vacancy_policy,
)
from pilates.utils.usim_h5 import get_usim_datastore_fname


def _normalized_h5_keys(store: pd.HDFStore) -> Dict[str, str]:
    return {key.strip("/"): key for key in store.keys()}


def _detect_h5_prefix(
    store: pd.HDFStore,
    required_tables,
    preferred_prefix=None,
) -> Optional[str]:
    normalized_keys = _normalized_h5_keys(store)
    candidate_prefixes = []
    if preferred_prefix not in (None, ""):
        candidate_prefixes.append(str(preferred_prefix))
    candidate_prefixes.append("")

    discovered_prefixes = []
    for key in normalized_keys:
        if "/" in key:
            discovered_prefixes.append(key.split("/", 1)[0])
    for candidate in discovered_prefixes:
        if candidate not in candidate_prefixes:
            candidate_prefixes.append(candidate)

    for candidate_prefix in candidate_prefixes:
        if all(
            (f"{candidate_prefix}/{table_name}" if candidate_prefix else table_name)
            in normalized_keys
            for table_name in required_tables
        ):
            return candidate_prefix
    return None


def _prepare_updated_tables(
    settings,
    state: StepScope,
    asim_output_dict,
    tables_updated_by_asim,
    population_source_store_path: str,
    prefix=None,
):
    """
    Combines ActivitySim and UrbanSim outputs for tables updated by
    ActivitySim (e.g. households and persons)
    """
    usim_output_store_path = population_source_store_path
    if not os.path.exists(usim_output_store_path):
        raise ValueError(
            "ActivitySim postprocess requires the bound UrbanSim population-source datastore, "
            f"but it does not exist: {usim_output_store_path}"
        )
    with pd.HDFStore(usim_output_store_path, mode="r") as prefix_store:
        resolved_prefix = _detect_h5_prefix(
            prefix_store,
            required_tables=tables_updated_by_asim,
            preferred_prefix=prefix,
        )
    if resolved_prefix is None:
        raise ValueError(
            "ActivitySim postprocess could not resolve required UrbanSim tables "
            f"{list(tables_updated_by_asim)} from bound population-source datastore "
            f"{usim_output_store_path}"
        )
    if resolved_prefix != prefix:
        logger.info(
            "Using UrbanSim datastore %s with table prefix %r for ActivitySim postprocess "
            "(requested prefix %r).",
            usim_output_store_path,
            resolved_prefix,
            prefix,
        )
    usim_output_store = pd.HDFStore(usim_output_store_path, mode="r")
    normalized_usim_keys = _normalized_h5_keys(usim_output_store)

    def _resolve_h5_key(table_name: str) -> str:
        candidates = []
        if resolved_prefix not in (None, ""):
            candidates.append(f"{resolved_prefix}/{table_name}")
        candidates.append(table_name)
        for candidate in candidates:
            actual = normalized_usim_keys.get(candidate.strip("/"))
            if actual:
                return actual
        raise KeyError(
            "UrbanSim datastore {0} does not contain table '{1}'. Available keys: {2}".format(
                usim_output_store_path,
                table_name,
                sorted(normalized_usim_keys),
            )
        )

    # ensure we preserve all columns originally in the urbansim outputs
    required_cols = {}
    usim_tables = {}

    use_asim_auto_ownership = not _atlas_owns_vehicle_ownership(settings)

    def _ensure_index(df: pd.DataFrame, index_col: str) -> pd.DataFrame:
        if df.index.name == index_col:
            return df
        if index_col in df.columns:
            return df.set_index(index_col)
        return df

    def _get_usim_table(table_name: str) -> pd.DataFrame:
        if table_name not in usim_tables:
            h5_key = _resolve_h5_key(table_name)
            usim_tables[table_name] = usim_output_store[h5_key].copy()
        return usim_tables[table_name]

    for table_name in tables_updated_by_asim:
        h5_key = _resolve_h5_key(table_name)
        logger.info("Reading h5 table {0}".format(h5_key))
        required_cols[table_name] = list(usim_output_store[h5_key].columns)

    # This is the inverse process of asim_pre._update_persons_table()
    p_cols_to_include = required_cols["persons"]

    def _normalize_person_household_ids(
        persons_df: pd.DataFrame, target_dtype
    ) -> pd.DataFrame:
        if "household_id" not in persons_df.columns:
            return persons_df

        numeric = pd.to_numeric(persons_df["household_id"], errors="coerce")
        invalid_mask = numeric.isna()
        invalid_mask |= (numeric % 1 != 0).fillna(False)

        if invalid_mask.any():
            dropped = int(invalid_mask.sum())
            sample_person_ids = []
            if persons_df.index.name == "person_id":
                sample_person_ids = persons_df.index[invalid_mask].tolist()[:10]
            elif "person_id" in persons_df.columns:
                sample_person_ids = persons_df.loc[invalid_mask, "person_id"].tolist()[
                    :10
                ]
            logger.warning(
                "Dropping %s ActivitySim persons rows with missing/invalid household_id "
                "before writing the updated UrbanSim persons table. Sample person_ids=%s",
                dropped,
                sample_person_ids,
            )
            persons_df = persons_df.loc[~invalid_mask].copy()
            numeric = numeric.loc[~invalid_mask]

        persons_df.loc[:, "household_id"] = numeric.astype(target_dtype)
        return persons_df

    def _set_from_source(df: pd.DataFrame, target: str, sources) -> bool:
        for source in sources:
            if source in df.columns:
                df[target] = df[source]
                return True
        return False

    def _prepare_asim_persons_overlay(
        persons: pd.DataFrame, usim_persons: pd.DataFrame
    ) -> pd.DataFrame:
        if persons.index.name == "person_id" or "person_id" in persons.columns:
            return _ensure_index(persons, "person_id")

        persons = persons.copy()
        if "member_id" not in persons.columns and "PNUM" in persons.columns:
            persons["member_id"] = persons["PNUM"]

        if not {"household_id", "member_id"} <= set(persons.columns):
            logger.warning(
                "ASim persons output lacks person_id and household/member identifiers; "
                "skipping ASim persons writeback overlays."
            )
            return pd.DataFrame(index=pd.Index([], name="person_id"))

        key_cols = ["household_id", "member_id"]
        persons[key_cols] = (
            persons[key_cols].apply(pd.to_numeric, errors="coerce").astype("Int64")
        )

        logger.warning(
            "ASim persons output is missing person_id; falling back to household_id/member_id "
            "alignment for work/school zone overlays. This alignment is weaker because "
            "member_id can change when preprocess filters or reorders household members."
        )

        usim_lookup = usim_persons.reset_index()[["person_id"] + key_cols].copy()
        usim_lookup[key_cols] = (
            usim_lookup[key_cols].apply(pd.to_numeric, errors="coerce").astype("Int64")
        )
        duplicate_mask = usim_lookup.duplicated(key_cols, keep=False)
        if duplicate_mask.any():
            logger.warning(
                "UrbanSim persons table has %s duplicate household/member pairs; "
                "dropping duplicates before ASim overlay alignment.",
                int(duplicate_mask.sum()),
            )
            usim_lookup = usim_lookup.loc[~duplicate_mask].copy()

        merged = persons.merge(usim_lookup, on=key_cols, how="left")
        missing_person_id = merged["person_id"].isna()
        if missing_person_id.any():
            logger.warning(
                "Dropping %s ASim persons rows that could not be aligned back to UrbanSim person_id "
                "via household_id/member_id.",
                int(missing_person_id.sum()),
            )
            merged = merged.loc[~missing_person_id].copy()

        merged["person_id"] = pd.to_numeric(
            merged["person_id"], errors="coerce"
        ).astype("Int64")
        merged = merged.loc[merged["person_id"].notna()].copy()
        merged["person_id"] = merged["person_id"].astype(int)
        return merged.set_index("person_id")

    if "persons" in asim_output_dict.keys():
        logger.info("Preparing persons table!")
        usim_persons = _ensure_index(_get_usim_table("persons"), "person_id")
        persons_overlay = _prepare_asim_persons_overlay(
            asim_output_dict["persons"], usim_persons
        )

        if not persons_overlay.empty:
            # Phase 1 migration keeps these aliases equivalent. Phase 2 should
            # switch this overlay logic to the canonical ActivitySim names
            # (`workplace_zone_id` / `school_zone_id`) and remove the fallbacks.
            work_zone_source = None
            if _set_from_source(
                persons_overlay, "work_zone_id", ["workplace_zone_id", "workplace_taz"]
            ):
                work_zone_source = "workplace_zone_id"
                if "workplace_zone_id" not in persons_overlay.columns:
                    work_zone_source = "workplace_taz"
            school_zone_source = None
            if "school_zone_id" in persons_overlay.columns:
                school_zone_source = "school_zone_id"
            elif _set_from_source(persons_overlay, "school_zone_id", ["school_taz"]):
                school_zone_source = "school_taz"
            if work_zone_source or school_zone_source:
                logger.debug(
                    "ASim persons zone mapping: work_zone_id <- %s, school_zone_id <- %s",
                    work_zone_source,
                    school_zone_source,
                )

        persons = usim_persons.copy()
        overlay_cols = [
            col
            for col in ("work_zone_id", "school_zone_id")
            if col in p_cols_to_include and col in persons_overlay.columns
        ]
        if overlay_cols:
            common_idx = persons.index.intersection(persons_overlay.index)
            for col in overlay_cols:
                persons.loc[common_idx, col] = _align_overlay_series(
                    persons_overlay.loc[common_idx, col],
                    persons[col].dtype,
                )

        persons = _normalize_person_household_ids(
            persons, usim_persons["household_id"].dtype
        )
        asim_output_dict["persons"] = persons[p_cols_to_include]

    logger.info("Preparing households table!")
    hh_cols_to_include = required_cols["households"]
    if "households" in asim_output_dict.keys():
        usim_households = _ensure_index(_get_usim_table("households"), "household_id")
        households_overlay = _ensure_index(
            asim_output_dict["households"], "household_id"
        )
        households = usim_households.copy()
        if use_asim_auto_ownership and "cars" in required_cols["households"]:
            if "auto_ownership" in households_overlay.columns:
                common_idx = households.index.intersection(households_overlay.index)
                households.loc[common_idx, "cars"] = _align_overlay_series(
                    households_overlay.loc[common_idx, "auto_ownership"],
                    households["cars"].dtype,
                )
            else:
                logger.warning(
                    "ASim households output missing auto_ownership; preserving UrbanSim cars."
                )
        asim_output_dict["households"] = households[required_cols["households"]]
    else:
        logger.warning("Household table not found in ASim outputs!")
    for table_name in tables_updated_by_asim:
        h5_key = _resolve_h5_key(table_name)
        logger.info("Validating data schemas for table {0}.".format(table_name))

        # make sure all required columns are present
        if not all(
            [
                col in asim_output_dict[table_name].columns
                for col in required_cols[table_name]
            ]
        ):
            missing_columns = [
                col
                for col in required_cols[table_name]
                if col not in asim_output_dict[table_name].columns
            ]
            raise KeyError(
                "Not all required columns are in the {0} table! We're missing {1}".format(
                    table_name,
                    missing_columns,
                )
            )
        # make sure data types match
        else:
            dtypes = usim_output_store[h5_key].dtypes.to_dict()
            for col in required_cols[table_name]:
                if asim_output_dict[table_name][col].dtype != dtypes[col]:
                    asim_output_dict[table_name][col] = _align_overlay_series(
                        asim_output_dict[table_name][col],
                        dtypes[col],
                    )
    usim_output_store.close()

    # specific dtype required conversions
    asim_output_dict["households"]["block_id"] = asim_output_dict["households"][
        "block_id"
    ].astype(str)

    return asim_output_dict


def create_usim_input_data(
    settings,
    state: StepScope,
    asim_output_dict,
    tables_updated_by_asim,
    asim_source_paths: list,
    current_input_store_path: str,
    population_source_store_path: Optional[str],
    target_store_path: Optional[str] = None,
    base_input_store_path: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """
    Creates UrbanSim input data for the next iteration.

    Populates an .h5 datastore from three sources in order: 1. ActivitySim
    outputs; 2. UrbanSim outputs; 3. UrbanSim inputs. The three sources will
    have tables in common, so care must be taken to use only the most
    recently updated version of each table. In a given iteration, ActivitySim
    runs last, thus UrbanSim outputs are only passed on if they weren't found
    in the ActivitySim outputs. Likewise, UrbanSim *inputs* are only passed
    on to the next iteration if they were not found in the UrbanSim *outputs*.
    """
    forecast_year = state.forecast_year
    input_store_path = target_store_path or current_input_store_path
    os.makedirs(os.path.dirname(input_store_path), exist_ok=True)
    input_datastore_name = os.path.basename(input_store_path)
    archive_fname = "input_data_for_{0}_outputs.h5".format(forecast_year)
    archive_path = os.path.join(os.path.dirname(input_store_path), archive_fname)

    fallback_to_current_input = not (
        population_source_store_path and os.path.exists(population_source_store_path)
    )
    source_store_path = (
        current_input_store_path
        if fallback_to_current_input
        else population_source_store_path
    )
    source_store_label = (
        "current UrbanSim input datastore"
        if fallback_to_current_input
        else "UrbanSim population-source datastore"
    )

    archived_input_store_path: Optional[str] = None
    prior_step_store_path: Optional[str] = None
    if os.path.exists(input_store_path):
        if os.path.exists(archive_path) and os.path.abspath(
            input_store_path
        ) != os.path.abspath(archive_path):
            prior_step_store_path = os.path.join(
                os.path.dirname(input_store_path),
                f".prior_step_{input_datastore_name}",
            )
            logger.info(
                "Preserving existing pre-UrbanSim archive %s; moving prior step datastore to %s",
                archive_fname,
                os.path.basename(prior_step_store_path),
            )
            os.replace(input_store_path, prior_step_store_path)
            archived_input_store_path = prior_step_store_path
        else:
            logger.info(
                "Moving urbansim inputs from the previous iteration to {0}".format(
                    archive_fname
                )
            )
            os.rename(input_store_path, archive_path)
            archived_input_store_path = archive_path
        if fallback_to_current_input or (
            source_store_path
            and os.path.abspath(source_store_path) == os.path.abspath(input_store_path)
        ):
            source_store_path = archived_input_store_path
    elif os.path.exists(archive_path):
        archived_input_store_path = archive_path
    elif current_input_store_path and os.path.exists(current_input_store_path):
        archived_input_store_path = current_input_store_path
    elif source_store_path and os.path.exists(source_store_path):
        archived_input_store_path = source_store_path
    else:
        logger.warning(
            "No input data found at {0} or {1}. Cannot create next iteration inputs.".format(
                input_store_path, archive_path
            )
        )
        return None, None

    source_prefix = None
    if os.path.exists(source_store_path):
        with pd.HDFStore(source_store_path, mode="r") as source_store:
            source_prefix = _detect_h5_prefix(
                source_store,
                required_tables=["households"],
                preferred_prefix=forecast_year,
            )

    if source_prefix is None:
        logger.warning(
            "No UrbanSim source data found at %s. Cannot create next iteration inputs.",
            source_store_path,
        )
        return None, None

    # If the source file is named
    # model_data_<Y>.h5, it must contain /<Y>/-prefixed tables.  A root-level
    # layout in a year-named file means the file was silently clobbered (e.g.
    # by a postprocessor that wrote a merged canonical-input store to the wrong
    # path).  Fail loud here rather than propagating corrupted inputs.
    _fname_year_match = re.search(
        r"model_data_(\d+)\.h5$", os.path.basename(source_store_path)
    )
    if _fname_year_match:
        _fname_year = _fname_year_match.group(1)
        if str(source_prefix) != _fname_year:
            raise ValueError(
                f"H5 layout mismatch: {source_store_path!r} is named for year "
                f"{_fname_year} but its tables are prefixed with "
                f"{source_prefix!r} instead of '/{_fname_year}/'. "
                "The file may have been overwritten with a root-level merged "
                "store by a postprocessor targeting the wrong output path."
            )

    if fallback_to_current_input:
        logger.info(
            "Falling back to %s for ActivitySim postprocess because forecast output is missing: %s",
            source_store_label,
            source_store_path,
        )

    # 3. Previous UrbanSim output/current data
    usim_output_datastore_name = os.path.basename(source_store_path)
    usim_output_store_path = source_store_path
    if not os.path.exists(usim_output_store_path):
        logger.warning(
            "No UrbanSim source data found at {0}. Cannot create next iteration inputs.".format(
                usim_output_store_path
            )
        )
        return None, None

    logger.info("ActivitySim output tables: %s", list(asim_output_dict.keys()))

    # load last iter UrbanSim input data
    og_input_store = pd.HDFStore(archived_input_store_path, mode="r")

    # load last iter UrbanSim output/current data
    same_source_as_archive = os.path.abspath(usim_output_store_path) == os.path.abspath(
        archived_input_store_path
    )
    usim_output_store = (
        og_input_store
        if same_source_as_archive
        else pd.HDFStore(usim_output_store_path, mode="r")
    )
    table_prefix_year = str(source_prefix)

    logger.info(
        "Merging results back into UrbanSim format and storing as .h5 using %s (%s).",
        usim_output_store_path,
        source_store_label,
    )

    # instantiate empty .h5 store (e.g. custom_mpo_321487234_model_data.h5)
    new_input_store = pd.HDFStore(input_store_path, mode="w")

    def _select_preferred_h5_key_by_table(
        store: pd.HDFStore, preferred_year: object
    ) -> Dict[str, str]:
        preferred_prefix = (
            str(preferred_year).strip("/") if preferred_year not in (None, "") else ""
        )
        candidates_by_table: Dict[str, list[str]] = {}
        for h5_key in store.keys():
            table_name = h5_key.split("/")[-1]
            candidates_by_table.setdefault(table_name, []).append(h5_key)

        selected: Dict[str, str] = {}
        for table_name, keys in candidates_by_table.items():
            exact_prefixed = (
                f"/{preferred_prefix}/{table_name}" if preferred_prefix else None
            )
            if exact_prefixed and exact_prefixed in keys:
                selected[table_name] = exact_prefixed
            elif f"/{table_name}" in keys:
                selected[table_name] = f"/{table_name}"
            else:
                selected[table_name] = sorted(keys)[-1]
        return selected

    try:
        assert len(new_input_store.keys()) == 0

        # Keep track of which tables have already been added (i.e. updated)
        updated_tables = []
        resolved_households_df: Optional[pd.DataFrame] = None
        pending_residential_units_df: Optional[pd.DataFrame] = None

        def _stage_merged_table(
            table_name: str, frame: pd.DataFrame, *, slash_prefix: bool = False
        ) -> None:
            nonlocal resolved_households_df, pending_residential_units_df
            if table_name == "households":
                resolved_households_df = frame
                new_input_store["/" + table_name if slash_prefix else table_name] = (
                    frame
                )
            elif table_name == "residential_units":
                pending_residential_units_df = frame
            else:
                new_input_store["/" + table_name if slash_prefix else table_name] = (
                    frame
                )

        # 1. copy ASIM OUTPUTS into new input data store
        logger.info(
            "Copying ActivitySim outputs to the new Urbansim input store at {0}! "
            "Tables: {1}".format(input_store_path, tables_updated_by_asim)
        )
        for table_name in tables_updated_by_asim:
            logger.info("   Moving {0}".format(table_name))
            _stage_merged_table(
                table_name, asim_output_dict[table_name], slash_prefix=True
            )
            updated_tables.append(table_name)

        # 2. copy USIM OUTPUTS into new input data store if not present already
        logger.info(
            (
                "Passing last set of UrbanSim outputs through to the new "
                "Urbansim input store! {0} -> {1}".format(
                    usim_output_datastore_name, input_store_path
                )
            )
        )
        for h5_key in usim_output_store.keys():
            table_name = h5_key.split("/")[-1]
            if table_name not in updated_tables:
                if os.path.join("/", table_prefix_year, table_name) == h5_key:
                    _stage_merged_table(table_name, usim_output_store[h5_key])
                    updated_tables.append(table_name)
                    logger.info(
                        (
                            "    Passing static UrbanSim table {0} through to the new Urbansim "
                            "input store!"
                        ).format(table_name)
                    )
                else:
                    logger.info(
                        "    Skipping key {0} because it is not formatted correctly".format(
                            h5_key
                        )
                    )
            else:
                logger.info(
                    "    Skipping {0} because it was updated by Asim".format(h5_key)
                )

        # 3. copy USIM INPUTS into new input data store if not present already
        for table_name, h5_key in _select_preferred_h5_key_by_table(
            og_input_store, forecast_year
        ).items():
            if table_name not in updated_tables:
                _stage_merged_table(table_name, og_input_store[h5_key])
                updated_tables.append(table_name)
                logger.info(
                    (
                        "Passing original UrbanSim table {0} through to the new Urbansim "
                        "input store!"
                    ).format(table_name)
                )

        if (
            prior_step_store_path is not None
            and os.path.exists(archive_path)
            and os.path.abspath(archive_path)
            != os.path.abspath(archived_input_store_path)
        ):
            with pd.HDFStore(archive_path, mode="r") as pre_usim_archive_store:
                for table_name, h5_key in _select_preferred_h5_key_by_table(
                    pre_usim_archive_store, forecast_year
                ).items():
                    if table_name not in updated_tables:
                        _stage_merged_table(table_name, pre_usim_archive_store[h5_key])
                        updated_tables.append(table_name)

        if (
            base_input_store_path is not None
            and os.path.exists(base_input_store_path)
            and os.path.abspath(base_input_store_path)
            != os.path.abspath(archived_input_store_path)
            and os.path.abspath(base_input_store_path)
            != os.path.abspath(input_store_path)
        ):
            with pd.HDFStore(base_input_store_path, mode="r") as base_store:
                for table_name, h5_key in _select_preferred_h5_key_by_table(
                    base_store, forecast_year
                ).items():
                    if table_name not in updated_tables:
                        _stage_merged_table(table_name, base_store[h5_key])
                        updated_tables.append(table_name)

        if pending_residential_units_df is not None:
            if resolved_households_df is not None:
                policy, cutoff = resolve_urbansim_vacancy_policy(settings)
                clamped_units, report = clamp_residential_units_table(
                    pending_residential_units_df,
                    resolved_households_df,
                    policy=policy,
                    preserve_year_cutoff=cutoff,
                    context_year=int(forecast_year)
                    if forecast_year is not None
                    else None,
                )
                log_vacancy_sanitization_report(
                    report,
                    stage_label=f"activitysim_postprocess:y{forecast_year}",
                    policy=policy,
                )
                new_input_store["residential_units"] = clamped_units
            else:
                new_input_store["residential_units"] = pending_residential_units_df
    finally:
        og_input_store.close()
        new_input_store.close()
        if not same_source_as_archive:
            usim_output_store.close()
        if prior_step_store_path is not None and os.path.exists(prior_step_store_path):
            os.remove(prior_step_store_path)
        logger.info("Closing all open h5 files")

    return input_store_path, USIM_DATASTORE_H5


class ActivitysimPostprocessor(GenericPostprocessor):
    """
    ActivitySim-specific postprocessor that consolidates all postprocessing steps.
    """

    @staticmethod
    def declared_expected_inputs(
        settings: PilatesConfig, state: "StepScope", workspace: Workspace
    ) -> Dict[str, Any]:
        """
        Declare the input paths/artifacts this postprocessor expects without
        disk checks.
        """
        inputs: Dict[str, Any] = {
            "asim_output_dir": workspace.get_asim_output_dir(),
            **asim_staged_input_paths(workspace),
            **asim_required_run_output_paths(settings, workspace),
        }
        inputs[ZARR_SKIMS] = asim_runtime_zarr_path(workspace)
        return inputs

    def __init__(
        self,
        model_name: str,
        state: "StepScope",
    ):
        super().__init__(model_name, state)

    def postprocess(
        self,
        raw_outputs: ActivitySimRunOutputs,
        workspace: Workspace,
        population_source_h5_path: Optional[str] = None,
        current_input_h5_path: Optional[str] = None,
        households_asim_input_path: Optional[str] = None,
        base_input_h5_path: Optional[str] = None,
        prior_demand_outputs: Optional[Mapping[str, str]] = None,
    ) -> ActivitySimPostprocessOutputs:
        if not isinstance(raw_outputs, ActivitySimRunOutputs):
            raise TypeError(
                "ActivitysimPostprocessor.postprocess expects ActivitySimRunOutputs"
            )
        self.state.set_sub_stage_progress("postprocessor")
        postprocess_kwargs: Dict[str, Any] = {}
        if population_source_h5_path is not None:
            postprocess_kwargs["population_source_h5_path"] = population_source_h5_path
        if current_input_h5_path is not None:
            postprocess_kwargs["current_input_h5_path"] = current_input_h5_path
        if households_asim_input_path is not None:
            postprocess_kwargs["households_asim_input_path"] = (
                households_asim_input_path
            )
        if base_input_h5_path is not None:
            postprocess_kwargs["base_input_h5_path"] = base_input_h5_path
        if prior_demand_outputs is not None:
            postprocess_kwargs["prior_demand_outputs"] = prior_demand_outputs
        return self._postprocess(
            raw_outputs,
            workspace,
            **postprocess_kwargs,
        )

    @staticmethod
    def _build_content_hash_map(raw_outputs: ActivitySimRunOutputs) -> Dict[str, str]:
        hash_map: Dict[str, str] = {}
        for short_name, path in raw_outputs.raw_outputs.items():
            record_hash = raw_outputs.raw_output_hashes.get(short_name)
            if record_hash:
                hash_map[os.path.abspath(str(path))] = record_hash
        source_input_paths = raw_outputs.source_input_paths
        source_input_hashes = raw_outputs.source_input_hashes
        if not source_input_paths and not source_input_hashes:
            logger.debug(
                "ActivitySim postprocess raw outputs are missing source input metadata; "
                "archived input content hashes may be unavailable."
            )
        for short_name, source_path in source_input_paths.items():
            record_hash = source_input_hashes.get(short_name)
            if not record_hash or not source_path:
                continue
            hash_map[os.path.abspath(str(source_path))] = record_hash
        return hash_map

    @staticmethod
    def _resolve_atlas_households_input_path(
        settings: PilatesConfig,
        raw_outputs: ActivitySimRunOutputs,
        households_asim_input_path: Optional[str],
    ) -> Optional[Path]:
        if not _atlas_owns_vehicle_ownership(settings):
            return None
        if households_asim_input_path is None:
            raise ValueError(
                "ActivitySim postprocess requires households_asim_input_path when "
                "ATLAS owns vehicle ownership."
            )
        household_output_key = next(
            (
                raw_key
                for raw_key in raw_outputs.raw_outputs
                if normalize_asim_output_key(re.sub(r"_asim_out_temp$", "", raw_key))
                == "households_asim_out"
            ),
            None,
        )
        if household_output_key is None:
            raise ValueError(
                "ActivitySim postprocess requires a households_asim_out raw output "
                "when ATLAS owns vehicle ownership."
            )
        return Path(households_asim_input_path)

    @staticmethod
    def _archive_iteration_asim_inputs(
        workspace: Workspace,
        raw_outputs: ActivitySimRunOutputs,
        inputs_folder_path: str,
        content_hash_map: Dict[str, str],
        processed_outputs: Dict[str, str],
        processed_output_hashes: Dict[str, str],
    ) -> None:
        asim_data_dir = workspace.get_asim_mutable_data_dir()
        input_files_to_archive = [
            "households.csv",
            "persons.csv",
            "land_use.csv",
        ]
        zarr_used_as_input = bool(raw_outputs.source_input_paths.get(ZARR_SKIMS))
        if not zarr_used_as_input:
            input_files_to_archive.append("skims.omx")

        for input_file in input_files_to_archive:
            source_path = os.path.join(asim_data_dir, input_file)
            if os.path.exists(source_path):
                target_path = os.path.join(inputs_folder_path, input_file)
                shutil.copy(source_path, target_path)
                content_hash = content_hash_map.get(os.path.abspath(source_path))

                archived_key = f"asim_input_{input_file.replace('.', '_')}_archived"
                processed_outputs[archived_key] = target_path
                if content_hash:
                    processed_output_hashes[archived_key] = content_hash
                logger.info(f"Archived ActivitySim input: {input_file}")
            else:
                logger.debug(f"Input file not found, skipping archive: {source_path}")

    def _update_urbansim_datastore_if_enabled(
        self,
        settings: PilatesConfig,
        workspace: Workspace,
        raw_outputs: ActivitySimRunOutputs,
        iteration_folder_path: str,
        forecast_year: int,
        population_source_h5_path: Optional[str],
        current_input_h5_path: Optional[str],
        base_input_h5_path: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        if not is_land_use_enabled(settings):
            return None, None
        if not population_source_h5_path:
            raise ValueError(
                "ActivitySim postprocess requires population_source_h5_path when land use is enabled."
            )
        if not current_input_h5_path:
            raise ValueError(
                "ActivitySim postprocess requires current_input_h5_path when land use is enabled."
            )

        asim_output_dict = _load_asim_outputs(
            settings,
            workspace,
            self.state,
            fallback_dir=iteration_folder_path,
            raw_outputs=raw_outputs,
        )
        source_file_paths = [str(path) for path in raw_outputs.raw_outputs.values()]
        tables_updated_by_asim = ["households", "persons"]
        asim_output_dict = _prepare_updated_tables(
            settings,
            self.state,
            asim_output_dict,
            tables_updated_by_asim,
            population_source_store_path=population_source_h5_path,
            prefix=forecast_year,
        )

        next_usim_input_path, usim_datastore_key = create_usim_input_data(
            settings,
            self.state,
            asim_output_dict,
            tables_updated_by_asim,
            source_file_paths,
            current_input_store_path=current_input_h5_path,
            population_source_store_path=population_source_h5_path,
            target_store_path=_next_iter_usim_input_store_path(
                settings,
                workspace,
                self.state,
            ),
            base_input_store_path=base_input_h5_path,
        )
        if not next_usim_input_path or not usim_datastore_key:
            return None, None
        return next_usim_input_path, usim_datastore_key

    @staticmethod
    def _archive_single_asim_raw_output(
        short_name: str,
        path: Any,
        raw_outputs: ActivitySimRunOutputs,
        iteration_folder_path: str,
        atlas_households_input_path: Optional[Path],
        content_hash_map: Dict[str, str],
        processed_outputs: Dict[str, str],
        processed_output_hashes: Dict[str, str],
        allow_subsample: bool = False,
    ) -> None:
        source = os.path.abspath(str(path))
        clean_name = re.sub(r"_asim_out_temp$", "", short_name)
        output_key = normalize_asim_output_key(clean_name)
        target = os.path.join(
            iteration_folder_path,
            _postprocess_output_stem(output_key) + ".parquet",
        )
        content_hash = raw_outputs.raw_output_hashes.get(short_name)
        restore_atlas_cars = (
            atlas_households_input_path is not None
            and output_key == "households_asim_out"
        )
        if restore_atlas_cars and atlas_households_input_path is not None:
            if os.path.abspath(source) != os.path.abspath(target):
                if not os.path.exists(source):
                    if not os.path.exists(target):
                        logger.debug("ASim output missing, skipping copy: %s", source)
                        return
                else:
                    shutil.copy2(source, target)
            content_hash = restore_atlas_household_cars(
                households_output_path=Path(target),
                households_input_path=atlas_households_input_path,
                allow_subsample=allow_subsample,
            )
            processed_outputs[output_key] = target
            processed_output_hashes[output_key] = content_hash
            return

        if os.path.abspath(source) == os.path.abspath(target):
            processed_outputs[output_key] = target
            if content_hash:
                processed_output_hashes[output_key] = content_hash
            return

        if os.path.exists(target):
            logger.debug("ASim output already archived: %s", target)
            processed_outputs[output_key] = target
            if content_hash is None:
                content_hash = content_hash_map.get(source) or content_hash_map.get(
                    os.path.abspath(target)
                )
            if content_hash:
                processed_output_hashes[output_key] = content_hash
            return

        if not os.path.exists(source):
            logger.debug("ASim output missing, skipping move: %s", source)
            return

        shutil.move(source, target)
        if content_hash is None:
            content_hash = content_hash_map.get(source)
        processed_outputs[output_key] = target
        if content_hash:
            processed_output_hashes[output_key] = content_hash

    @staticmethod
    def _extract_replanned_household_ids(households_path: Path) -> set[Any]:
        schema_names = set(pq.read_schema(households_path).names)
        hh_df = pd.read_parquet(
            households_path,
            columns=["household_id"] if "household_id" in schema_names else [],
        )
        if "household_id" in hh_df.columns:
            return set(hh_df["household_id"].dropna().tolist())
        return set(hh_df.index.dropna().tolist())

    @staticmethod
    def _merge_subsample_table_by_household_id(
        *,
        prior_path: Path,
        target_path: Path,
        replanned_hh_ids: set[Any],
        output_key: str,
    ) -> str:
        if not replanned_hh_ids:
            return file_sha256(target_path)

        pf = pq.ParquetFile(prior_path)
        prior_schema = pf.schema_arrow
        if (
            output_key != "households_asim_out"
            and "household_id" not in prior_schema.names
        ):
            raise ValueError(
                f"Subsample merge for {output_key} requires 'household_id' column in {prior_path}"
            )

        new_df = pd.read_parquet(target_path)
        tmp_target = target_path.with_suffix(".parquet.tmp")
        writer: Optional[pq.ParquetWriter] = None
        writer_schema: Optional[pa.Schema] = None
        try:
            for batch in pf.iter_batches(batch_size=262_144):
                chunk_df = batch.to_pandas()
                if "household_id" in chunk_df.columns:
                    keep_mask = ~chunk_df["household_id"].isin(replanned_hh_ids)
                else:
                    keep_mask = ~chunk_df.index.isin(replanned_hh_ids)
                filtered = chunk_df.loc[keep_mask]
                if not filtered.empty:
                    table = pa.Table.from_pandas(filtered, preserve_index=True)
                    if writer is None:
                        writer_schema = table.schema
                        writer = pq.ParquetWriter(tmp_target, writer_schema)
                    elif table.schema != writer_schema:
                        table = table.cast(writer_schema)
                    writer.write_table(table)
            if not new_df.empty:
                table = pa.Table.from_pandas(new_df, preserve_index=True)
                if writer is None:
                    writer_schema = table.schema
                    writer = pq.ParquetWriter(tmp_target, writer_schema)
                elif table.schema != writer_schema:
                    table = table.cast(writer_schema)
                writer.write_table(table)
            if writer is None:
                writer = pq.ParquetWriter(tmp_target, prior_schema)
        finally:
            if writer is not None:
                writer.close()
        os.replace(tmp_target, target_path)
        return file_sha256(target_path)

    def _postprocess(
        self,
        raw_outputs: ActivitySimRunOutputs,
        workspace: Workspace,
        population_source_h5_path: Optional[str] = None,
        current_input_h5_path: Optional[str] = None,
        households_asim_input_path: Optional[str] = None,
        base_input_h5_path: Optional[str] = None,
        prior_demand_outputs: Optional[Mapping[str, str]] = None,
    ) -> ActivitySimPostprocessOutputs:
        """
        Consolidates all postprocessing steps for ActivitySim.
        This involves taking the raw outputs from the ActivitySim run,
        processing them, and creating the necessary inputs for the next
        models in the workflow (e.g., UrbanSim, BEAM).

        Args:
            raw_outputs (ActivitySimRunOutputs): The raw outputs from the model run.
            workspace (Workspace): The workspace object for path management.

        Returns:
            ActivitySimPostprocessOutputs: Postprocessed output data.
        """
        settings = self.state.full_settings
        year = get_setting(
            self.state, "year", get_setting(self.state, "current_year", None)
        )
        forecast_year = resolve_forecast_year(self.state)
        if forecast_year is None:
            raise RuntimeError(
                "StepScope.forecast_year must be set before ActivitySim postprocess."
            )
        replanning_iteration_number = self.state.current_inner_iter
        logger.info(
            "Running ActivitySim postprocessor for year %s, forecast year %s",
            year,
            forecast_year,
        )

        iteration_folder_name = "year-{0}-iteration-{1}".format(
            year, replanning_iteration_number
        )
        iteration_folder_path = os.path.join(
            workspace.get_asim_output_dir(), iteration_folder_name
        )
        if not os.path.exists(os.path.abspath(iteration_folder_path)):
            os.makedirs(iteration_folder_path, exist_ok=True)

        inputs_folder_name = "inputs-year-{0}-iteration-{1}".format(
            forecast_year, replanning_iteration_number
        )
        inputs_folder_path = os.path.join(
            workspace.get_asim_output_dir(), inputs_folder_name
        )
        if not os.path.exists(os.path.abspath(inputs_folder_path)):
            os.makedirs(inputs_folder_path, exist_ok=True)

        processed_outputs: Dict[str, str] = {}
        processed_output_hashes: Dict[str, str] = {}

        atlas_households_input_path = self._resolve_atlas_households_input_path(
            settings, raw_outputs, households_asim_input_path
        )
        content_hash_map = self._build_content_hash_map(raw_outputs)

        self._archive_iteration_asim_inputs(
            workspace,
            raw_outputs,
            inputs_folder_path,
            content_hash_map,
            processed_outputs,
            processed_output_hashes,
        )

        usim_datastore_h5, usim_datastore_key = (
            self._update_urbansim_datastore_if_enabled(
                settings,
                workspace,
                raw_outputs,
                iteration_folder_path,
                forecast_year,
                population_source_h5_path,
                current_input_h5_path,
                base_input_h5_path=base_input_h5_path,
            )
        )

        replan_samp = int(
            get_setting(settings, "activitysim.replan_hh_samp_size", 0) or 0
        )
        is_subsample = int(replanning_iteration_number or 0) > 0 and replan_samp > 0

        for short_name, path in raw_outputs.raw_outputs.items():
            self._archive_single_asim_raw_output(
                short_name,
                path,
                raw_outputs,
                iteration_folder_path,
                atlas_households_input_path,
                content_hash_map,
                processed_outputs,
                processed_output_hashes,
                allow_subsample=is_subsample,
            )

        if is_subsample and prior_demand_outputs:
            replanned_hh_ids: set[Any] = set()
            hh_target = processed_outputs.get("households_asim_out")
            if hh_target is not None and os.path.exists(hh_target):
                replanned_hh_ids = self._extract_replanned_household_ids(
                    Path(hh_target)
                )
            if replanned_hh_ids:
                for merge_key in (
                    "households_asim_out",
                    "persons_asim_out",
                    "tours_asim_out",
                    "trips_asim_out",
                ):
                    prior_path_str = prior_demand_outputs.get(merge_key)
                    target_path_str = processed_outputs.get(merge_key)
                    if (
                        prior_path_str
                        and target_path_str
                        and os.path.exists(prior_path_str)
                        and os.path.exists(target_path_str)
                        and os.path.abspath(prior_path_str)
                        != os.path.abspath(target_path_str)
                    ):
                        processed_output_hashes[merge_key] = (
                            self._merge_subsample_table_by_household_id(
                                prior_path=Path(prior_path_str),
                                target_path=Path(target_path_str),
                                replanned_hh_ids=replanned_hh_ids,
                                output_key=merge_key,
                            )
                        )

        return ActivitySimPostprocessOutputs(
            usim_datastore_h5=Path(usim_datastore_h5) if usim_datastore_h5 else None,
            asim_output_dir=Path(workspace.get_asim_output_dir()),
            processed_outputs={
                key: Path(path) for key, path in processed_outputs.items()
            },
            processed_output_hashes=processed_output_hashes,
            usim_datastore_key=usim_datastore_key,
        )
