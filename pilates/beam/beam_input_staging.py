from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pilates.beam.config_hocon import (
    BeamConfigHoconError,
    beam_config_env_overrides,
    beam_primary_config_path,
    resolve_beam_config_value,
)
from pilates.config.models import SettingsLike
from pilates.generic.records import FileRecord, RecordStore
from pilates.utils.beam_warmstart import resolve_initial_linkstats_path
from pilates.utils.coupler_helpers import resolve_existing_path
from pilates.utils.io import locate_beam_file
from pilates.utils.settings_helper import get as get_setting
from pilates.workflows.state_helpers import resolve_forecast_year
from pilates.workflows.artifact_keys import (
    ATLAS_VEHICLES2_OUTPUT,
    BEAM_HOUSEHOLDS_IN,
    BEAM_PERSONS_IN,
    BEAM_PLANS_IN,
    LINKSTATS_WARMSTART,
)

logger = logging.getLogger(__name__)
_VEHICLES2_NAME_RE = re.compile(r"^vehicles2_(?P<year>\d{4})\.csv(?:\.gz)?$")

if TYPE_CHECKING:
    from pilates.workspace import Workspace


class BeamDataHelper:
    """
    Centralizes logic for reading, cleaning, and standardizing BEAM input data.
    """

    RENAMES = {
        "plans": {
            "personId": "person_id",
            "personid": "person_id",
            "tripId": "trip_id",
            "tripid": "trip_id",
            "tourId": "tour_id",
            "tourid": "tour_id",
            "activityLocationX": "x",
            "activityLocationY": "y",
            "activitylocationx": "x",
            "activitylocationy": "y",
            "planElementType": "ActivityElement",
            "planelementtype": "ActivityElement",
            "planElementIndex": "PlanElementIndex",
            "planelementindex": "PlanElementIndex",
            "activityType": "ActivityType",
            "activitytype": "ActivityType",
            "legMode": "trip_mode",
            "legmode": "trip_mode",
            "planIndex": "planindex",
            "planScore": "planscore",
            "planSelected": "planselected",
            "vehicleId": "vehicle_id",
            "vehicleid": "vehicle_id",
            "legdeparturetime": "legDepartureTime",
            "legtraveltime": "legTravelTime",
            "legroutetype": "legRouteType",
            "legroutestartlink": "legRouteStartLink",
            "legrouteendlink": "legRouteEndLink",
            "legroutetraveltime": "legRouteTravelTime",
            "legroutedistance": "legRouteDistance",
            "legroutelinks": "legRouteLinks",
            "legvehicleids": "legVehicleIds",
        },
        "households": {"VEHICL": "cars", "auto_ownership": "cars"},
        "persons": {},
    }

    DTYPES = {
        "plans": {
            "PlanElementIndex": pd.Int64Dtype(),
            "planElementIndex": pd.Int64Dtype(),
            "planIndex": pd.Int64Dtype(),
            "planindex": pd.Int64Dtype(),
        },
        "households": {
            "household_id": pd.Int64Dtype(),
            "cars": pd.Int64Dtype(),
            "auto_ownership": pd.Int64Dtype(),
            "VEHICL": pd.Int64Dtype(),
        },
        "persons": {
            "household_id": pd.Int64Dtype(),
            "age": pd.Int64Dtype(),
            "sex": pd.Int64Dtype(),
        },
    }

    PLAN_DEFAULTS = {
        "planindex": 0,
        "planselected": True,
        "planscore": np.nan,
        "legDepartureTime": np.nan,
        "legTravelTime": np.nan,
        "legRouteType": None,
        "legRouteStartLink": None,
        "legRouteEndLink": None,
        "legRouteTravelTime": np.nan,
        "legRouteDistance": np.nan,
        "legRouteLinks": None,
        "legVehicleIds": None,
    }

    @staticmethod
    def coerce_nullable_integer_ids(series: pd.Series) -> pd.Series:
        """Coerce an identifier column to pd.Int64Dtype if all non-null entries represent whole integers.

        Preserves the original series (e.g. string/object) if mixed or alphanumeric strings are present.
        """
        non_null = series.dropna()
        if non_null.empty:
            return series.astype(pd.Int64Dtype())
        numeric_col = pd.to_numeric(series, errors="coerce")
        if numeric_col.notna().sum() == len(non_null):
            numeric_vals = numeric_col.dropna().to_numpy()
            if np.all(numeric_vals == np.floor(numeric_vals)):
                return numeric_col.round().astype(pd.Int64Dtype())
        return series

    @classmethod
    def read_and_clean(
        cls,
        file_path: str,
        table_type: str,
        file_format: str,
    ) -> pd.DataFrame:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        suffixes = [s.lower() for s in Path(file_path).suffixes]
        if any(s in (".parquet", ".pq") for s in suffixes):
            resolved_format = "parquet"
        elif any(s == ".csv" for s in suffixes) or file_path.endswith(".csv.gz"):
            resolved_format = "csv"
        else:
            resolved_format = file_format

        if resolved_format == "parquet":
            df = pd.read_parquet(file_path)
        elif resolved_format == "csv":
            dtype_map = cls.DTYPES.get(table_type, {})
            df = pd.read_csv(file_path, dtype=dtype_map)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

        rename_map = cls.RENAMES.get(table_type, {})
        if table_type == "households" and "cars" in df.columns:
            # ATLAS is the ownership authority in coupled runs.  Preserve an
            # explicit canonical cars field rather than creating duplicate
            # columns and retaining whichever one happened to appear first.
            rename_map = {
                source: target
                for source, target in rename_map.items()
                if target not in df.columns
            }
            ownership_aliases = [
                source
                for source, target in cls.RENAMES["households"].items()
                if target == "cars" and source in df.columns
            ]
            df = df.drop(columns=ownership_aliases)

        if table_type == "plans":
            aliases_to_drop = [
                source
                for source, target in rename_map.items()
                if target in df.columns and source in df.columns and source != target
            ]
            if aliases_to_drop:
                df = df.drop(columns=aliases_to_drop)

        df = df.rename(columns=rename_map)
        df = df.loc[:, ~df.columns.duplicated()].copy()

        if table_type in ("plans", "persons"):
            if "person_id" in df.columns:
                df["person_id"] = cls.coerce_nullable_integer_ids(df["person_id"])

        if table_type == "plans":
            for id_col in ("trip_id", "tour_id"):
                if id_col in df.columns:
                    df[id_col] = cls.coerce_nullable_integer_ids(df[id_col])
            if "activityEndTime" in df.columns:
                if "departure_time" not in df.columns:
                    df["departure_time"] = (
                        pd.to_numeric(df["activityEndTime"], errors="coerce") / 3600.0
                    )
                df = df.drop(columns=["activityEndTime"])
            for col, default_val in cls.PLAN_DEFAULTS.items():
                if col not in df.columns:
                    df[col] = default_val

        index_map = {"households": "household_id", "persons": "person_id"}
        index_col = index_map.get(table_type)
        if index_col and index_col in df.columns:
            df.set_index(index_col, inplace=True, drop=True)

        return df


def copy_vehicles_from_atlas(
    *,
    workspace: Any,
    state: Any,
    resolve_beam_exchange_scenario_folder_fn: Callable[[Any], str],
    source_path: Optional[str] = None,
    require_exact_year: bool = False,
    preferred_format: Optional[str] = None,
) -> Optional[FileRecord]:
    if not source_path:
        raise ValueError(
            "BEAM vehicle staging requires an explicit ATLAS vehicles2 source_path; "
            "workspace/archive vehicle discovery is not supported."
        )
    beam_scenario_folder = resolve_beam_exchange_scenario_folder_fn(workspace)
    os.makedirs(beam_scenario_folder, exist_ok=True)
    beam_vehicles_format = _beam_vehicle_file_format(preferred_format)
    beam_vehicles_path = _beam_vehicle_path(
        beam_scenario_folder,
        file_format=beam_vehicles_format,
    )

    source_metadata: Dict[str, Any] = {}
    atlas_candidates = [source_path]

    atlas_vehicle_file_loc = None
    for candidate in atlas_candidates:
        if not candidate:
            continue
        resolved_candidate = resolve_existing_path(
            candidate,
            workspace=workspace,
        )
        if resolved_candidate is not None and os.path.exists(resolved_candidate):
            atlas_vehicle_file_loc = resolved_candidate
            break

    if atlas_vehicle_file_loc is None:
        logger.warning(
            "ATLAS vehicles2 file not found for BEAM input: %s",
            atlas_candidates[0] if atlas_candidates else None,
        )
        return None

    forecast_year = resolve_forecast_year(state)
    source_year = _source_year_from_vehicles2_path(atlas_vehicle_file_loc)
    if require_exact_year and (
        forecast_year is None or source_year != int(forecast_year)
    ):
        raise ValueError(
            "BEAM preprocess requires exact forecast-year ATLAS vehicles2 input, "
            f"but received source_path={atlas_vehicle_file_loc!r} "
            f"forecast_year={forecast_year!r} parsed_source_year={source_year!r}."
        )
    if not source_metadata:
        source_metadata = {
            "source_semantic_key": ATLAS_VEHICLES2_OUTPUT,
            "source_path": str(atlas_vehicle_file_loc),
            "source_year": source_year,
            "forecast_year": int(forecast_year) if forecast_year is not None else None,
            "source_storage_location": "explicit",
            "source_resolution_mode": (
                "exact_forecast_year"
                if forecast_year is not None and source_year == int(forecast_year)
                else "explicit"
            ),
            "candidate_paths": [str(path) for path in atlas_candidates if path],
        }

    logger.info(
        "Copying atlas vehicles2 file from %s to %s "
        "(workflow_year=%s forecast_year=%s iteration=%s)",
        atlas_vehicle_file_loc,
        beam_vehicles_path,
        getattr(state, "year", None),
        getattr(state, "forecast_year", None),
        getattr(state, "current_inner_iter", None),
    )

    df = _read_vehicle_table(atlas_vehicle_file_loc)
    df = _normalize_beam_vehicle_columns(df)
    _write_vehicle_table(
        df,
        beam_vehicles_path,
        file_format=beam_vehicles_format,
    )
    return FileRecord(
        file_path=beam_vehicles_path,
        description="BEAM vehicles input derived from ATLAS vehicles2",
        short_name="vehicles_beam_in",
        year=getattr(state, "forecast_year", None),
        iteration=getattr(state, "current_inner_iter", None),
        metadata=source_metadata,
    )


def _source_year_from_vehicles2_path(path: str) -> Optional[int]:
    match = _VEHICLES2_NAME_RE.match(Path(path).name)
    if match is None:
        return None
    return int(match.group("year"))


def validate_population_consistency(
    *,
    workspace: Any,
    settings: SettingsLike,
    resolve_beam_exchange_scenario_folder_fn: Callable[[Any], str],
    state: Any = None,
) -> None:
    beam_scenario_folder = resolve_beam_exchange_scenario_folder_fn(workspace)
    file_format = settings.activitysim.file_format if settings.activitysim else "csv"
    households_path = locate_beam_file(beam_scenario_folder, "households", file_format)
    vehicles_path = _find_existing_vehicle_path(
        beam_scenario_folder,
        preferred_format=file_format,
    )

    if (
        households_path is None
        or not os.path.exists(households_path)
        or vehicles_path is None
        or not os.path.exists(vehicles_path)
    ):
        return

    households = BeamDataHelper.read_and_clean(
        households_path, "households", file_format
    )
    vehicles = _read_vehicle_table(vehicles_path)
    report = summarize_population_consistency(households=households, vehicles=vehicles)
    category_report = summarize_vehicle_category_consistency(
        households=households,
        vehicles=vehicles,
        settings=settings,
        workspace=workspace,
    )

    if report["missing_vehicle_households"]:
        raise ValueError(
            "BEAM staged vehicles reference households that are absent from staged "
            "households. This can cause deterministic household vehicle assignment to "
            "misbehave. "
            f"workflow_year={getattr(state, 'year', None)} "
            f"forecast_year={getattr(state, 'forecast_year', None)} "
            f"iteration={getattr(state, 'current_inner_iter', None)} "
            f"missing_households={report['missing_vehicle_households']} "
            f"sample_missing_households={report['sample_missing_vehicle_households']} "
            f"households_path={households_path} vehicles_path={vehicles_path}"
        )

    if report["households_with_car_shortfall"]:
        raise ValueError(
            "BEAM staged households require more cars than are present in the staged "
            "vehicles file. This causes BEAM to fall back to sampled vehicles. "
            f"households_with_car_shortfall={report['households_with_car_shortfall']} "
            f"sample_household_shortfalls={report['sample_household_shortfalls']} "
            f"households_path={households_path} vehicles_path={vehicles_path}"
        )

    if report["households_with_vehicle_count_mismatch"]:
        logger.warning(
            "BEAM staged household/vehicle counts differ even though no shortfall was "
            "detected. sample_household_mismatches=%s households_path=%s vehicles_path=%s",
            report["sample_household_mismatches"],
            households_path,
            vehicles_path,
        )

    if category_report["status"] == "ok":
        if category_report["households_with_car_category_shortfall"]:
            logger.warning(
                "BEAM staged households have fewer staged Car-category vehicles than "
                "required by households.cars. This may trigger BEAM fallback sampling. "
                "households_with_car_category_shortfall=%s unmatched_vehicle_types=%s "
                "non_car_vehicle_rows=%s sample_household_car_shortfalls=%s "
                "sample_unmatched_vehicle_types=%s households_path=%s vehicles_path=%s "
                "vehicle_types_path=%s",
                category_report["households_with_car_category_shortfall"],
                category_report["unmatched_vehicle_types"],
                category_report["non_car_vehicle_rows"],
                category_report["sample_household_car_shortfalls"],
                category_report["sample_unmatched_vehicle_types"],
                households_path,
                vehicles_path,
                category_report["vehicle_types_path"],
            )
        else:
            logger.info(
                "Validated BEAM staged Car-category vehicles: households_with_car_category_shortfall=%s "
                "unmatched_vehicle_types=%s non_car_vehicle_rows=%s vehicle_types_path=%s",
                category_report["households_with_car_category_shortfall"],
                category_report["unmatched_vehicle_types"],
                category_report["non_car_vehicle_rows"],
                category_report["vehicle_types_path"],
            )
    elif category_report["status"] == "missing":
        logger.warning(
            "Skipping advisory BEAM Car-category vehicle validation because the staged "
            "vehicle types file could not be resolved. reason=%s",
            category_report["reason"],
        )
    elif category_report["status"] == "error":
        logger.warning(
            "Skipping advisory BEAM Car-category vehicle validation because vehicle "
            "types loading failed. reason=%s",
            category_report["reason"],
        )

    logger.info(
        "Validated BEAM staged household vehicles: households=%s vehicle_rows=%s "
        "duplicate_vehicle_ids=%s households_with_vehicle_count_mismatch=%s",
        report["total_households"],
        report["total_vehicle_rows"],
        report["duplicate_vehicle_ids"],
        report["households_with_vehicle_count_mismatch"],
    )


def filter_vehicles_to_staged_households(
    *,
    workspace: Any,
    settings: SettingsLike,
    resolve_beam_exchange_scenario_folder_fn: Callable[[Any], str],
    state: Any = None,
) -> Dict[str, Any]:
    beam_scenario_folder = resolve_beam_exchange_scenario_folder_fn(workspace)
    file_format = settings.activitysim.file_format if settings.activitysim else "csv"
    households_path = locate_beam_file(beam_scenario_folder, "households", file_format)
    vehicles_path = _find_existing_vehicle_path(
        beam_scenario_folder,
        preferred_format=file_format,
    )
    if (
        households_path is None
        or not os.path.exists(households_path)
        or vehicles_path is None
        or not os.path.exists(vehicles_path)
    ):
        return {
            "filtered_to_staged_households": False,
            "staged_household_filter_reason": "missing_staged_inputs",
            "staged_household_filter_households_path": households_path,
            "staged_household_filter_vehicles_path": vehicles_path,
        }

    households = BeamDataHelper.read_and_clean(
        households_path, "households", file_format
    )
    vehicles = _read_vehicle_table(vehicles_path)
    vehicle_household_col = None
    for candidate in ("householdId", "household_id"):
        if candidate in vehicles.columns:
            vehicle_household_col = candidate
            break
    if vehicle_household_col is None:
        raise ValueError(
            "BEAM staged vehicles input is missing a household reference column. "
            f"Expected one of ['householdId', 'household_id'], found {vehicles.columns.tolist()}"
        )

    household_ids = _coerce_index_to_int64(
        households.index,
        context="staged households index",
    )
    vehicle_household_ids = _coerce_beam_vehicle_integer_column(
        vehicles[vehicle_household_col],
        column_name=vehicle_household_col,
    )
    keep_mask = vehicle_household_ids.isin(set(household_ids.values))
    removed = int((~keep_mask).sum())
    filter_metadata = {
        "filtered_to_staged_households": True,
        "staged_household_filter_input_vehicle_rows": len(vehicles),
        "staged_household_filter_removed_vehicle_rows": removed,
        "staged_household_filter_remaining_vehicle_rows": int(keep_mask.sum()),
        "staged_household_filter_household_rows": len(households),
        "staged_household_filter_households_path": households_path,
        "staged_household_filter_vehicles_path": vehicles_path,
    }
    if removed == 0:
        return filter_metadata

    filtered = vehicles.loc[keep_mask].copy()
    _write_vehicle_table(
        filtered,
        vehicles_path,
        file_format=_vehicle_file_format_from_path(vehicles_path),
    )
    logger.warning(
        "Filtered BEAM staged vehicles to ActivitySim-staged households. "
        "workflow_year=%s forecast_year=%s iteration=%s removed_vehicle_rows=%s "
        "remaining_vehicle_rows=%s households_path=%s vehicles_path=%s",
        getattr(state, "year", None),
        getattr(state, "forecast_year", None),
        getattr(state, "current_inner_iter", None),
        removed,
        len(filtered),
        households_path,
        vehicles_path,
    )
    return filter_metadata


def _beam_vehicle_file_format(preferred_format: Optional[str]) -> str:
    return "parquet" if preferred_format == "parquet" else "csv.gz"


def _beam_vehicle_path(beam_scenario_folder: str, *, file_format: str) -> str:
    extension = "parquet" if file_format == "parquet" else "csv.gz"
    return os.path.join(beam_scenario_folder, f"vehicles.{extension}")


def _find_existing_vehicle_path(
    beam_scenario_folder: str,
    *,
    preferred_format: Optional[str],
) -> Optional[str]:
    candidate_formats = []
    normalized_preferred = _beam_vehicle_file_format(preferred_format)
    candidate_formats.append(normalized_preferred)
    for fallback in ("parquet", "csv.gz"):
        if fallback not in candidate_formats:
            candidate_formats.append(fallback)
    for candidate_format in candidate_formats:
        candidate_path = _beam_vehicle_path(
            beam_scenario_folder,
            file_format=candidate_format,
        )
        if os.path.exists(candidate_path):
            return candidate_path
    return None


def _read_vehicle_table(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    compression = "gzip" if path.endswith(".gz") else None
    return pd.read_csv(path, compression=compression)


def _write_vehicle_table(df: pd.DataFrame, path: str, *, file_format: str) -> None:
    if file_format == "parquet":
        df.to_parquet(path, index=False)
        return
    df.to_csv(path, compression={"method": "gzip", "mtime": 0}, index=False)


def _vehicle_file_format_from_path(path: str) -> str:
    return "parquet" if path.endswith(".parquet") else "csv.gz"


def _normalize_beam_vehicle_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    rename_map = {}
    if "vehicleId" not in normalized.columns and "vehicle_id" in normalized.columns:
        rename_map["vehicle_id"] = "vehicleId"
    if "householdId" not in normalized.columns and "household_id" in normalized.columns:
        rename_map["household_id"] = "householdId"
    if rename_map:
        normalized = normalized.rename(columns=rename_map)

    required_columns = ("vehicleId", "vehicleTypeId", "householdId")
    missing_columns = [col for col in required_columns if col not in normalized.columns]
    if missing_columns:
        raise ValueError(
            "ATLAS vehicles2 input is missing required columns for BEAM staging: "
            f"{missing_columns}; available columns: {normalized.columns.tolist()}"
        )

    household_ids = _coerce_beam_vehicle_integer_column(
        normalized["householdId"],
        column_name="householdId",
    )
    source_vehicle_ids = _coerce_beam_vehicle_integer_column(
        normalized["vehicleId"],
        column_name="vehicleId",
    )
    duplicate_source_vehicle_mask = source_vehicle_ids.duplicated(keep=False)
    if duplicate_source_vehicle_mask.any():
        logger.warning(
            "ATLAS vehicles2 input used non-global vehicle_id values. PILATES "
            "is replacing BEAM vehicleId with a namespaced string identifier and "
            "preserving the original ATLAS vehicle_id in sourceVehicleId. "
            "duplicate_rows=%s duplicate_ids=%s",
            int(duplicate_source_vehicle_mask.sum()),
            int(source_vehicle_ids[duplicate_source_vehicle_mask].nunique()),
        )

    vehicle_ids = _synthesize_namespaced_vehicle_ids(
        household_ids=household_ids,
        source_vehicle_ids=source_vehicle_ids,
    )
    if vehicle_ids.duplicated().any():
        raise ValueError(
            "Failed to synthesize globally unique BEAM vehicle IDs from ATLAS "
            "household_id and vehicle_id."
        )

    normalized["vehicleId"] = vehicle_ids.astype(str)
    normalized["sourceVehicleId"] = source_vehicle_ids
    normalized["householdId"] = household_ids

    normalized["vehicleTypeId"] = normalized["vehicleTypeId"].astype(str)
    return normalized


def summarize_population_consistency(
    *,
    households: pd.DataFrame,
    vehicles: pd.DataFrame,
) -> Dict[str, Any]:
    household_ids = _coerce_index_to_int64(
        households.index,
        context="staged households index",
    )

    household_cars = _coerce_beam_vehicle_integer_column(
        households["cars"]
        if "cars" in households.columns
        else pd.Series(0, index=households.index),
        column_name="cars",
    ).reindex(households.index, fill_value=0)
    household_cars.index = household_ids.index

    vehicle_household_col = None
    for candidate in ("householdId", "household_id"):
        if candidate in vehicles.columns:
            vehicle_household_col = candidate
            break
    if vehicle_household_col is None:
        raise ValueError(
            "BEAM staged vehicles input is missing a household reference column. "
            f"Expected one of ['householdId', 'household_id'], found {vehicles.columns.tolist()}"
        )

    vehicle_household_ids = _coerce_beam_vehicle_integer_column(
        vehicles[vehicle_household_col],
        column_name=vehicle_household_col,
    )
    vehicle_counts = (
        pd.DataFrame(
            {
                "household_id": vehicle_household_ids,
                "vehicle_row_count": 1,
            }
        )
        .groupby("household_id", sort=False)["vehicle_row_count"]
        .sum()
        .astype("int64")
    )
    household_counts = (
        pd.DataFrame(
            {
                "household_id": household_ids.values,
                "cars": household_cars.values,
            }
        )
        .set_index("household_id")
        .join(vehicle_counts, how="left")
        .fillna({"vehicle_row_count": 0})
    )
    household_counts["vehicle_row_count"] = household_counts[
        "vehicle_row_count"
    ].astype("int64")

    mismatch_mask = household_counts["cars"] != household_counts["vehicle_row_count"]
    shortfall_mask = household_counts["cars"] > household_counts["vehicle_row_count"]
    missing_vehicle_households = pd.Index(vehicle_counts.index).difference(
        pd.Index(household_counts.index)
    )

    duplicate_vehicle_ids = 0
    if "vehicleId" in vehicles.columns:
        duplicate_vehicle_ids = int(
            vehicles["vehicleId"].astype(str).duplicated(keep=False).sum()
        )
    elif "vehicle_id" in vehicles.columns:
        duplicate_vehicle_ids = int(
            vehicles["vehicle_id"].astype(str).duplicated(keep=False).sum()
        )

    mismatch_examples = (
        household_counts.loc[mismatch_mask, ["cars", "vehicle_row_count"]]
        .head(10)
        .reset_index()
        .rename(columns={"index": "household_id"})
        .to_dict(orient="records")
    )
    shortfall_examples = (
        household_counts.loc[shortfall_mask, ["cars", "vehicle_row_count"]]
        .head(10)
        .reset_index()
        .rename(columns={"index": "household_id"})
        .to_dict(orient="records")
    )

    return {
        "total_households": int(len(household_counts)),
        "total_vehicle_rows": int(len(vehicles)),
        "duplicate_vehicle_ids": duplicate_vehicle_ids,
        "households_with_vehicle_count_mismatch": int(mismatch_mask.sum()),
        "households_with_car_shortfall": int(shortfall_mask.sum()),
        "missing_vehicle_households": int(len(missing_vehicle_households)),
        "sample_household_mismatches": mismatch_examples,
        "sample_household_shortfalls": shortfall_examples,
        "sample_missing_vehicle_households": missing_vehicle_households.tolist()[:10],
    }


def summarize_vehicle_category_consistency(
    *,
    households: pd.DataFrame,
    vehicles: pd.DataFrame,
    settings: SettingsLike,
    workspace: Any,
) -> Dict[str, Any]:
    vehicle_types_path = _resolve_beam_vehicle_types_path(
        settings=settings, workspace=workspace
    )
    if vehicle_types_path is None:
        return {
            "status": "missing",
            "reason": "vehicleTypesFilePath unavailable from staged BEAM config",
        }

    if not os.path.exists(vehicle_types_path):
        return {
            "status": "missing",
            "reason": f"resolved vehicle types file is missing: {vehicle_types_path}",
        }

    try:
        vehicle_type_categories = _load_vehicle_type_categories(vehicle_types_path)
    except Exception as exc:
        return {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
        }

    household_ids = _coerce_index_to_int64(
        households.index,
        context="staged households index",
    )
    household_cars = _coerce_beam_vehicle_integer_column(
        households["cars"]
        if "cars" in households.columns
        else pd.Series(0, index=households.index),
        column_name="cars",
    ).reindex(households.index, fill_value=0)

    vehicle_household_col = None
    for candidate in ("householdId", "household_id"):
        if candidate in vehicles.columns:
            vehicle_household_col = candidate
            break
    if vehicle_household_col is None:
        raise ValueError(
            "BEAM staged vehicles input is missing a household reference column. "
            f"Expected one of ['householdId', 'household_id'], found {vehicles.columns.tolist()}"
        )

    vehicle_household_ids = _coerce_beam_vehicle_integer_column(
        vehicles[vehicle_household_col],
        column_name=vehicle_household_col,
    )
    vehicle_type_ids = vehicles["vehicleTypeId"].astype(str)
    categories = vehicle_type_ids.map(vehicle_type_categories)
    car_mask = categories == "Car"

    car_counts = (
        pd.DataFrame(
            {
                "household_id": vehicle_household_ids[car_mask],
                "car_vehicle_row_count": 1,
            }
        )
        .groupby("household_id", sort=False)["car_vehicle_row_count"]
        .sum()
        .astype("int64")
    )
    household_car_counts = (
        pd.DataFrame(
            {
                "household_id": household_ids.values,
                "cars": household_cars.values,
            }
        )
        .set_index("household_id")
        .join(car_counts, how="left")
        .fillna({"car_vehicle_row_count": 0})
    )
    household_car_counts["car_vehicle_row_count"] = household_car_counts[
        "car_vehicle_row_count"
    ].astype("int64")
    shortfall_mask = (
        household_car_counts["cars"] > household_car_counts["car_vehicle_row_count"]
    )
    shortfall_examples = (
        household_car_counts.loc[shortfall_mask, ["cars", "car_vehicle_row_count"]]
        .head(10)
        .reset_index()
        .rename(columns={"index": "household_id"})
        .to_dict(orient="records")
    )
    unmatched_vehicle_type_ids = pd.Index(vehicle_type_ids[categories.isna()].unique())

    return {
        "status": "ok",
        "vehicle_types_path": vehicle_types_path,
        "households_with_car_category_shortfall": int(shortfall_mask.sum()),
        "sample_household_car_shortfalls": shortfall_examples,
        "unmatched_vehicle_types": int(len(unmatched_vehicle_type_ids)),
        "sample_unmatched_vehicle_types": unmatched_vehicle_type_ids.tolist()[:10],
        "non_car_vehicle_rows": int((~car_mask & categories.notna()).sum()),
    }


def _coerce_beam_vehicle_integer_column(
    values: pd.Series,
    *,
    column_name: str,
) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or ((numeric % 1) != 0).any():
        raise ValueError(f"BEAM staging column '{column_name}' must be integer-valued.")
    return numeric.astype("int64")


def _coerce_index_to_int64(index: pd.Index, *, context: str) -> pd.Series:
    numeric = pd.to_numeric(pd.Series(index, index=index), errors="coerce")
    invalid_mask = numeric.isna() | ((numeric % 1) != 0)
    if invalid_mask.any():
        raise ValueError(
            f"{context} must contain integer-valued household ids for BEAM validation."
        )
    return numeric.astype("int64")


def _synthesize_namespaced_vehicle_ids(
    *,
    household_ids: pd.Series,
    source_vehicle_ids: pd.Series,
) -> pd.Series:
    synthesis = pd.DataFrame(
        {
            "householdId": household_ids.astype("int64"),
            "sourceVehicleId": source_vehicle_ids.astype("int64"),
        }
    )
    duplicate_within_household = synthesis.groupby(
        ["householdId", "sourceVehicleId"], sort=False
    ).cumcount()
    base_ids = (
        "hh-"
        + synthesis["householdId"].astype(str)
        + "-veh-"
        + synthesis["sourceVehicleId"].astype(str)
    )
    duplicate_mask = duplicate_within_household > 0
    if duplicate_mask.any():
        base_ids = base_ids.where(
            ~duplicate_mask,
            base_ids + "-dup-" + (duplicate_within_household + 1).astype(str),
        )
    return base_ids.astype(str)


def _resolve_beam_vehicle_types_path(
    *, settings: SettingsLike, workspace: Any
) -> Optional[str]:
    try:
        config_path = beam_primary_config_path(settings, workspace=workspace)
    except Exception:
        return None
    if not config_path.exists():
        return None
    try:
        resolved = resolve_beam_config_value(
            config_path,
            key="beam.agentsim.agents.vehicles.vehicleTypesFilePath",
            env_overrides=beam_config_env_overrides(settings, workspace=workspace),
        )
    except BeamConfigHoconError:
        return None
    if resolved is None:
        return None
    return os.fspath(resolved)


def _load_vehicle_type_categories(vehicle_types_path: str) -> Dict[str, str]:
    vehicle_types = pd.read_csv(vehicle_types_path)
    if (
        "vehicleTypeId" not in vehicle_types.columns
        or "vehicleCategory" not in vehicle_types.columns
    ):
        raise ValueError(
            "BEAM vehicle types file must contain vehicleTypeId and vehicleCategory columns."
        )
    deduped = (
        vehicle_types[["vehicleTypeId", "vehicleCategory"]]
        .dropna(subset=["vehicleTypeId"])
        .drop_duplicates(subset=["vehicleTypeId"], keep="last")
    )
    return dict(
        zip(
            deduped["vehicleTypeId"].astype(str),
            deduped["vehicleCategory"].astype(str),
        )
    )


def format_specific_output_records(
    *,
    file_stem: str,
    file_path: str,
    description_prefix: str,
    state: Any,
) -> List[FileRecord]:
    short_name_map = {
        "plans": BEAM_PLANS_IN,
        "households": BEAM_HOUSEHOLDS_IN,
        "persons": BEAM_PERSONS_IN,
    }
    short_name = short_name_map.get(file_stem, f"{file_stem}_beam_in")
    return [
        FileRecord(
            file_path=file_path,
            description=description_prefix,
            short_name=short_name,
            year=getattr(state, "current_year", None),
            iteration=getattr(state, "current_inner_iter", None),
        )
    ]


def copy_with_compression_asim_file_to_beam(
    *,
    asim_file_path: str,
    beam_file_name: str,
    file_format: str,
    beam_scenario_folder: str,
    state: Any,
) -> List[FileRecord]:
    beam_file_path = locate_beam_file(beam_scenario_folder, beam_file_name, file_format)
    logger.info(
        "Copying asim file %s to beam input scenario file %s",
        asim_file_path,
        beam_file_path,
    )

    if not os.path.exists(asim_file_path):
        raise FileNotFoundError(
            f"ActivitySim input '{beam_file_name}' does not exist: {asim_file_path}"
        )

    table_type = "plans" if "plans" in beam_file_name else beam_file_name
    df = BeamDataHelper.read_and_clean(asim_file_path, table_type, file_format)

    if df.index.name is not None:
        if df.index.name in df.columns:
            out_df = df.reset_index(drop=True)
        else:
            out_df = df.reset_index()
    else:
        out_df = df

    if file_format == "parquet":
        out_df.to_parquet(beam_file_path, index=False)
    else:
        out_df.to_csv(
            beam_file_path,
            compression={"method": "gzip", "mtime": 0},
            index=False,
        )

    return format_specific_output_records(
        file_stem=beam_file_name,
        file_path=beam_file_path,
        description_prefix=f"Copied from ActivitySim output: {beam_file_name}",
        state=state,
    )


def copy_initial_asim_files(
    *,
    asim_file_paths: Dict[str, Tuple[Optional[str], Optional[FileRecord]]],
    file_format: str,
    workspace: "Workspace",
    resolve_beam_exchange_scenario_folder_fn: Callable[["Workspace"], str],
    copy_with_compression_asim_file_to_beam_fn: Callable[..., List[FileRecord]],
) -> List[FileRecord]:
    record_list: List[FileRecord] = []
    asim_to_beam_mapping = [
        ("beam_plans", "plans"),
        ("households", "households"),
        ("persons", "persons"),
    ]
    beam_scenario_folder = resolve_beam_exchange_scenario_folder_fn(workspace)
    os.makedirs(beam_scenario_folder, exist_ok=True)

    for asim_name, beam_name in asim_to_beam_mapping:
        asim_file_path, _asim_file_record = asim_file_paths.get(asim_name, (None, None))
        if asim_file_path:
            records = copy_with_compression_asim_file_to_beam_fn(
                asim_file_path=asim_file_path,
                beam_file_name=beam_name,
                file_format=file_format,
                beam_scenario_folder=beam_scenario_folder,
            )
            if records:
                record_list.extend(records)
        else:
            logger.warning("ActivitySim output file not found: %s", asim_name)

    return record_list


@dataclass(frozen=True)
class _PlanMemoryConfig:
    max_plans_memory: int
    plan_memory_beta: float
    new_plan_selection_policy: str
    new_plan_initial_score: float
    new_plan_adoption_rate: float
    plan_selection_random_seed: int
    plan_memory_unit: str
    current_year: int
    current_inner_iter: int
    replan_hh_samp_size: int


def _resolve_plan_memory_config(
    settings: SettingsLike, state: Any
) -> _PlanMemoryConfig:
    raw_max_memory = (
        get_setting(settings, "beam.max_plans_memory", 5) if settings is not None else 5
    )
    max_plans_memory = max(1, int(raw_max_memory if raw_max_memory is not None else 5))
    raw_beta = (
        get_setting(settings, "beam.plan_memory_beta", 1.0)
        if settings is not None
        else 1.0
    )
    plan_memory_beta = float(raw_beta if raw_beta is not None else 1.0)
    raw_policy = (
        get_setting(settings, "beam.new_plan_selection_policy", "force_new")
        if settings is not None
        else "force_new"
    )
    new_plan_selection_policy = (
        str(raw_policy) if raw_policy is not None else "force_new"
    )
    raw_initial_score = (
        get_setting(settings, "beam.new_plan_initial_score", 0.0)
        if settings is not None
        else 0.0
    )
    new_plan_initial_score = float(
        raw_initial_score if raw_initial_score is not None else 0.0
    )
    raw_adoption_rate = (
        get_setting(settings, "beam.new_plan_adoption_rate", 1.0)
        if settings is not None
        else 1.0
    )
    new_plan_adoption_rate = float(
        raw_adoption_rate if raw_adoption_rate is not None else 1.0
    )
    raw_seed = (
        get_setting(settings, "beam.plan_selection_random_seed", 42)
        if settings is not None
        else 42
    )
    plan_selection_random_seed = int(raw_seed if raw_seed is not None else 42)
    raw_unit = (
        get_setting(settings, "beam.plan_memory_unit", "person")
        if settings is not None
        else "person"
    )
    plan_memory_unit = (
        str(raw_unit).strip().lower() if raw_unit is not None else "person"
    )
    if plan_memory_unit not in {"person", "household"}:
        logger.warning(
            "Unknown plan_memory_unit '%s', defaulting to 'person'",
            plan_memory_unit,
        )
        plan_memory_unit = "person"

    raw_year = get_setting(state, "current_year", 0) if state is not None else 0
    current_year = int(raw_year if raw_year is not None else 0)
    raw_iter = get_setting(state, "current_inner_iter", 0) if state is not None else 0
    current_inner_iter = int(raw_iter if raw_iter is not None else 0)
    raw_samp = (
        get_setting(settings, "activitysim.replan_hh_samp_size", 0)
        if settings is not None
        else 0
    )
    replan_hh_samp_size = int(raw_samp if raw_samp is not None else 0)

    return _PlanMemoryConfig(
        max_plans_memory=max_plans_memory,
        plan_memory_beta=plan_memory_beta,
        new_plan_selection_policy=new_plan_selection_policy,
        new_plan_initial_score=new_plan_initial_score,
        new_plan_adoption_rate=new_plan_adoption_rate,
        plan_selection_random_seed=plan_selection_random_seed,
        plan_memory_unit=plan_memory_unit,
        current_year=current_year,
        current_inner_iter=current_inner_iter,
        replan_hh_samp_size=replan_hh_samp_size,
    )


def _read_required_table(
    path: Optional[str],
    table_type: str,
    source: str,
    file_format: str,
) -> pd.DataFrame:
    if path is None:
        raise FileNotFoundError(f"{source} file for table '{table_type}' not found.")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{source} file for table '{table_type}' not found at {path}."
        )
    return BeamDataHelper.read_and_clean(path, table_type, file_format)


def _load_previous_beam_plans(
    asim_file_paths: Dict[str, Tuple[Optional[str], Optional[FileRecord]]],
    beam_scenario_folder: str,
    file_format: str,
) -> pd.DataFrame:
    beam_plans_out_path, _ = asim_file_paths.get("beam_plans_out", (None, None))
    if beam_plans_out_path and os.path.exists(beam_plans_out_path):
        previous_beam_plans_path = beam_plans_out_path
    else:
        previous_beam_plans_path = locate_beam_file(
            beam_scenario_folder, "plans", file_format
        )

    if os.path.exists(previous_beam_plans_path):
        return BeamDataHelper.read_and_clean(
            previous_beam_plans_path, "plans", file_format
        )
    return pd.DataFrame()


def _merge_population_tables(
    updated_per: pd.DataFrame,
    updated_hh: pd.DataFrame,
    beam_scenario_folder: str,
    file_format: str,
    cfg: _PlanMemoryConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    is_full_replan = (cfg.current_inner_iter == 0) or (cfg.replan_hh_samp_size == 0)
    if is_full_replan:
        return updated_per.copy(), updated_hh.copy()

    beam_persons_path = locate_beam_file(beam_scenario_folder, "persons", file_format)
    beam_households_path = locate_beam_file(
        beam_scenario_folder, "households", file_format
    )
    original_hh = _read_required_table(
        beam_households_path, "households", "BEAM", file_format
    )
    original_per = _read_required_table(
        beam_persons_path, "persons", "BEAM", file_format
    )
    persons_final = pd.concat(
        [updated_per, original_per.loc[~original_per.index.isin(updated_per.index)]]
    )
    households_final = pd.concat(
        [updated_hh, original_hh.loc[~original_hh.index.isin(updated_hh.index)]]
    )
    return persons_final, households_final


def _partition_freight_and_active_passenger_plans(
    original_plans: pd.DataFrame,
    persons_final: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "person_id" in persons_final.columns:
        active_person_ids = set(persons_final["person_id"])
        is_numeric_active = pd.api.types.is_numeric_dtype(
            persons_final["person_id"].dtype
        )
    else:
        active_person_ids = set(persons_final.index)
        is_numeric_active = pd.api.types.is_numeric_dtype(persons_final.index.dtype)

    if original_plans.empty or "person_id" not in original_plans.columns:
        return pd.DataFrame(), pd.DataFrame()

    active_person_ids_str = {str(pid) for pid in active_person_ids}
    pids_str = original_plans["person_id"].astype(str)
    is_freight = (
        pids_str.str.startswith("ft-")
        | pids_str.str.startswith("ft")
        | (
            pd.to_numeric(original_plans["person_id"], errors="coerce").isna()
            & ~pids_str.isin(active_person_ids_str)
        )
    )
    if "trip_mode" in original_plans.columns:
        truck_modes = {"truck", "freight"}
        truck_pids = set(
            original_plans.loc[
                original_plans["trip_mode"].astype(str).str.lower().isin(truck_modes),
                "person_id",
            ]
        )
        if truck_pids:
            is_freight = is_freight | original_plans["person_id"].isin(truck_pids)

    freight_plans = original_plans.loc[is_freight].copy()
    passenger_plans = original_plans.loc[~is_freight].copy()

    if not passenger_plans.empty and is_numeric_active:
        numeric_pids = pd.to_numeric(passenger_plans["person_id"], errors="coerce")
        if numeric_pids.notna().all():
            passenger_plans["person_id"] = numeric_pids.astype(pd.Int64Dtype())

    passenger_plans = passenger_plans.loc[
        passenger_plans["person_id"].isin(active_person_ids)
    ].copy()
    return passenger_plans, freight_plans


def _build_person_to_household_map(persons_final: pd.DataFrame) -> pd.Series:
    if persons_final.empty or "household_id" not in persons_final.columns:
        return pd.Series(dtype=object)
    if "person_id" in persons_final.columns:
        return persons_final.drop_duplicates(
            subset=["person_id"], keep="first"
        ).set_index("person_id")["household_id"]
    return persons_final.loc[
        ~persons_final.index.duplicated(keep="first"), "household_id"
    ]


def _attach_plan_memory_unit_column(
    plans: pd.DataFrame,
    person_to_hh: pd.Series,
    unit_col: str,
) -> pd.DataFrame:
    if plans.empty:
        return plans
    out = plans.copy()
    mapped = out["person_id"].map(person_to_hh)
    missing_mask = mapped.isna()
    if missing_mask.any():
        logger.warning(
            "Household plan memory: %d plan rows lacked household_id; falling back to person_id.",
            int(missing_mask.sum()),
        )
        mapped = mapped.where(~missing_mask, out["person_id"])
    out[unit_col] = mapped
    return out


def _combine_historical_and_new_plans(
    original_plans: pd.DataFrame,
    updated_plans: pd.DataFrame,
    replanned_unit_ids: set[Any],
    unit_col: str = "person_id",
) -> pd.DataFrame:
    if not original_plans.empty:
        if "planindex" not in original_plans.columns:
            original_plans["planindex"] = 0
        if "planscore" not in original_plans.columns:
            original_plans["planscore"] = np.nan
        original_plans["_is_new_plan"] = False
        replanned_old = original_plans.loc[
            original_plans[unit_col].isin(replanned_unit_ids)
        ]
        max_old_idx = (
            replanned_old.groupby(unit_col)["planindex"].max()
            if not replanned_old.empty
            else pd.Series(dtype=int)
        )
    else:
        max_old_idx = pd.Series(dtype=int)

    new_plans = updated_plans.copy()
    new_plans["_is_new_plan"] = True
    new_plans["planscore"] = np.nan
    new_plans["planindex"] = (
        new_plans[unit_col].map(max_old_idx).fillna(-1).astype(int) + 1
    )

    if not original_plans.empty:
        return pd.concat([original_plans, new_plans], ignore_index=True)
    return new_plans


def _prune_plans_to_memory_limit(
    combined_plans: pd.DataFrame,
    max_plans_memory: int,
    unit_col: str = "person_id",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if unit_col == "person_id":
        plan_summary = (
            combined_plans[["person_id", "planindex", "planscore", "_is_new_plan"]]
            .drop_duplicates(subset=["person_id", "planindex"])
            .copy()
        )
    else:
        person_plan_summary = combined_plans[
            [unit_col, "person_id", "planindex", "planscore", "_is_new_plan"]
        ].drop_duplicates(subset=["person_id", "planindex"])
        plan_summary = (
            person_plan_summary.groupby([unit_col, "planindex"], as_index=False)
            .agg(
                planscore=("planscore", lambda s: s.sum(min_count=1)),
                _is_new_plan=("_is_new_plan", "any"),
            )
            .copy()
        )
    plan_summary["removal_score"] = plan_summary["planscore"].fillna(-float("inf"))

    hist_plans = plan_summary.loc[~plan_summary["_is_new_plan"]].copy()
    if not hist_plans.empty:
        hist_plans = hist_plans.sort_values(
            [unit_col, "removal_score", "planindex"],
            ascending=[True, False, False],
        )
        hist_plans["hist_rank"] = hist_plans.groupby(unit_col).cumcount()

        has_new_plan = plan_summary.groupby(unit_col)["_is_new_plan"].any()
        allowed_hist = has_new_plan.map(
            lambda has_new: (
                max(0, max_plans_memory - 1) if has_new else max_plans_memory
            )
        )
        hist_plans["allowed_hist"] = hist_plans[unit_col].map(allowed_hist)
        surviving_hist = hist_plans.loc[
            hist_plans["hist_rank"] < hist_plans["allowed_hist"],
            [unit_col, "planindex", "planscore", "_is_new_plan"],
        ]
    else:
        surviving_hist = pd.DataFrame(
            columns=[unit_col, "planindex", "planscore", "_is_new_plan"]
        )

    surviving_new = plan_summary.loc[
        plan_summary["_is_new_plan"],
        [unit_col, "planindex", "planscore", "_is_new_plan"],
    ]
    surviving_summary = pd.concat([surviving_hist, surviving_new], ignore_index=True)

    surviving_plan_keys = (
        surviving_summary[[unit_col, "planindex"]]
        .drop_duplicates()
        .sort_values([unit_col, "planindex"])
    )
    surviving_plan_keys["new_planindex"] = surviving_plan_keys.groupby(
        unit_col
    ).cumcount()

    pruned_plans = combined_plans.merge(
        surviving_plan_keys,
        on=[unit_col, "planindex"],
        how="inner",
    )
    pruned_plans["planindex"] = pruned_plans["new_planindex"]
    pruned_plans = pruned_plans.drop(columns=["new_planindex"])

    surviving_summary = surviving_summary.merge(
        surviving_plan_keys,
        on=[unit_col, "planindex"],
        how="inner",
    )
    surviving_summary["planindex"] = surviving_summary["new_planindex"]
    surviving_summary = surviving_summary.drop(columns=["new_planindex"])
    surviving_summary = surviving_summary.sort_values(
        [unit_col, "planindex"]
    ).reset_index(drop=True)
    return pruned_plans, surviving_summary


def _resolve_force_new_persons(
    surviving_summary: pd.DataFrame,
    replanned_unit_ids: set[Any],
    cfg: _PlanMemoryConfig,
    rng: np.random.Generator,
    unit_col: str = "person_id",
) -> set[Any]:
    unique_units = sorted(surviving_summary[unit_col].unique())
    replanned_active = sorted(replanned_unit_ids & set(unique_units))

    units_force_new: set[Any] = set()
    if cfg.new_plan_selection_policy == "force_new":
        units_force_new = set(replanned_active)
    elif cfg.new_plan_selection_policy == "probabilistic_new":
        if replanned_active:
            draws = rng.uniform(0.0, 1.0, size=len(replanned_active))
            for uid, u in zip(replanned_active, draws):
                if u < cfg.new_plan_adoption_rate:
                    units_force_new.add(uid)
    elif cfg.new_plan_selection_policy == "exp_beta":
        units_force_new = set()
    else:
        logger.warning(
            "Unknown new_plan_selection_policy '%s', defaulting to 'force_new'",
            cfg.new_plan_selection_policy,
        )
        units_force_new = set(replanned_active)

    has_new_mask = surviving_summary.groupby(unit_col)["_is_new_plan"].any()
    units_with_new = set(has_new_mask[has_new_mask].index)
    return units_force_new & units_with_new


def _apply_exp_beta_selection(
    surviving_summary: pd.DataFrame,
    units_force_new: set[Any],
    plan_memory_beta: float,
    rng: np.random.Generator,
    unit_col: str = "person_id",
) -> None:
    exp_beta_mask = ~surviving_summary[unit_col].isin(units_force_new)
    exp_beta_df = surviving_summary.loc[exp_beta_mask].copy()
    if exp_beta_df.empty:
        return

    scaled = plan_memory_beta * exp_beta_df["effective_score"].astype(float)
    max_scaled = scaled.groupby(exp_beta_df[unit_col]).transform("max")
    weights = np.exp(scaled - max_scaled)
    sum_weights = weights.groupby(exp_beta_df[unit_col]).transform("sum")
    probs = weights / sum_weights
    exp_beta_df["cum_prob"] = probs.groupby(exp_beta_df[unit_col]).cumsum()

    exp_beta_units = sorted(exp_beta_df[unit_col].unique())
    u_draws = rng.uniform(0.0, 1.0, size=len(exp_beta_units))
    u_map = pd.Series(u_draws, index=exp_beta_units)
    exp_beta_df["u"] = np.clip(exp_beta_df[unit_col].map(u_map), 0.0, 1.0 - 1e-12)

    is_candidate = exp_beta_df["cum_prob"] >= exp_beta_df["u"]
    cum_cand = is_candidate.groupby(exp_beta_df[unit_col]).cumsum()
    exp_beta_df["selected"] = cum_cand == 1

    selected_per_unit = exp_beta_df.groupby(unit_col)["selected"].transform("any")
    if not selected_per_unit.all():
        missing = exp_beta_df.loc[~selected_per_unit, unit_col].unique()
        for uid in missing:
            uid_idx = exp_beta_df.index[exp_beta_df[unit_col] == uid]
            exp_beta_df.loc[uid_idx[-1], "selected"] = True

    surviving_summary.loc[exp_beta_df.index, "selected"] = exp_beta_df["selected"]


def _enforce_single_selected_plan_per_person(
    surviving_summary: pd.DataFrame,
    unit_col: str = "person_id",
) -> None:
    unit_sel_counts = surviving_summary.groupby(unit_col)["selected"].sum()
    if not (unit_sel_counts != 1).any():
        return
    for uid, cnt in unit_sel_counts.items():
        uid_indices = surviving_summary.index[surviving_summary[unit_col] == uid]
        if cnt == 0:
            surviving_summary.loc[uid_indices[0], "selected"] = True
        elif cnt > 1:
            selected_indices = surviving_summary.index[
                (surviving_summary[unit_col] == uid) & surviving_summary["selected"]
            ]
            surviving_summary.loc[selected_indices[1:], "selected"] = False


def _select_active_plans(
    combined_plans: pd.DataFrame,
    surviving_summary: pd.DataFrame,
    replanned_unit_ids: set[Any],
    cfg: _PlanMemoryConfig,
    unit_col: str = "person_id",
) -> pd.DataFrame:
    surviving_summary["effective_score"] = surviving_summary["planscore"].fillna(
        cfg.new_plan_initial_score
    )
    seed = int(
        cfg.plan_selection_random_seed
        + cfg.current_year * 1000
        + cfg.current_inner_iter
    )
    rng = np.random.default_rng(seed)

    units_force_new = _resolve_force_new_persons(
        surviving_summary, replanned_unit_ids, cfg, rng, unit_col=unit_col
    )
    surviving_summary["selected"] = False

    force_new_mask = (
        surviving_summary[unit_col].isin(units_force_new)
        & surviving_summary["_is_new_plan"]
    )
    surviving_summary.loc[force_new_mask, "selected"] = True

    _apply_exp_beta_selection(
        surviving_summary,
        units_force_new,
        cfg.plan_memory_beta,
        rng,
        unit_col=unit_col,
    )
    _enforce_single_selected_plan_per_person(surviving_summary, unit_col=unit_col)

    merged = combined_plans.merge(
        surviving_summary[[unit_col, "planindex", "selected"]],
        on=[unit_col, "planindex"],
        how="left",
    )
    merged["planselected"] = merged["selected"].fillna(False).astype(bool)
    return merged.drop(columns=["selected"])


def _finalize_and_merge_freight_plans(
    combined_plans: pd.DataFrame,
    freight_plans: pd.DataFrame,
) -> pd.DataFrame:
    drop_cols = [
        c
        for c in ("_is_new_plan", "_plan_memory_unit_id")
        if c in combined_plans.columns
    ]
    if drop_cols:
        combined_plans = combined_plans.drop(columns=drop_cols)

    sort_cols = ["person_id", "planindex"]
    if "PlanElementIndex" in combined_plans.columns:
        sort_cols.append("PlanElementIndex")

    passenger_plans_sorted = combined_plans.sort_values(sort_cols).reset_index(
        drop=True
    )
    if freight_plans.empty:
        return passenger_plans_sorted

    all_cols = list(passenger_plans_sorted.columns)
    for col in freight_plans.columns:
        if col not in all_cols:
            all_cols.append(col)

    passenger_aligned = passenger_plans_sorted.reindex(columns=all_cols)
    freight_aligned = freight_plans.reindex(columns=all_cols)

    for col, default_val in BeamDataHelper.PLAN_DEFAULTS.items():
        if default_val is not None:
            if col in passenger_aligned.columns:
                passenger_aligned[col] = passenger_aligned[col].fillna(default_val)
            if col in freight_aligned.columns:
                freight_aligned[col] = freight_aligned[col].fillna(default_val)

    if "planselected" in freight_aligned.columns:
        if freight_aligned["planselected"].dtype == object:
            freight_aligned["planselected"] = (
                freight_aligned["planselected"]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )
        else:
            freight_aligned["planselected"] = (
                freight_aligned["planselected"].fillna(True).astype(bool)
            )

    freight_sort_cols = [c for c in sort_cols if c in freight_aligned.columns]
    freight_plans_sorted = freight_aligned.sort_values(freight_sort_cols).reset_index(
        drop=True
    )

    plans_final = pd.concat(
        [passenger_aligned, freight_plans_sorted], ignore_index=True
    )
    plans_final["person_id"] = plans_final["person_id"].astype(str)
    return plans_final


def _write_merged_beam_tables(
    persons_final: pd.DataFrame,
    households_final: pd.DataFrame,
    plans_final: pd.DataFrame,
    beam_scenario_folder: str,
    file_format: str,
    format_specific_output_records_fn: Callable[..., List[FileRecord]],
) -> List[FileRecord]:
    record_list: List[FileRecord] = []
    outputs = [
        (persons_final, "persons"),
        (households_final, "households"),
        (plans_final, "plans"),
    ]

    for df, name in outputs:
        path = locate_beam_file(beam_scenario_folder, name, file_format)
        if df.index.name is not None:
            out_df = (
                df.reset_index(drop=True)
                if df.index.name in df.columns
                else df.reset_index()
            )
        else:
            out_df = df

        if file_format == "parquet":
            out_df.to_parquet(path, index=False)
        else:
            out_df.to_csv(
                path,
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )

        record_list.extend(
            format_specific_output_records_fn(
                file_stem=name,
                file_path=path,
                file_format=file_format,
                description_prefix="Merged BEAM input file",
            )
        )
    return record_list


def merge_replanned_asim_files(
    *,
    asim_file_paths: Dict[str, Tuple[Optional[str], Optional[FileRecord]]],
    file_format: str,
    workspace: Any,
    resolve_beam_exchange_scenario_folder_fn: Callable[[Any], str],
    format_specific_output_records_fn: Callable[..., List[FileRecord]],
    settings: SettingsLike | None = None,
    state: Any = None,
) -> List[FileRecord]:
    logger.info("Merging asim outputs with existing beam input scenario files.")
    beam_scenario_folder = resolve_beam_exchange_scenario_folder_fn(workspace)
    os.makedirs(beam_scenario_folder, exist_ok=True)

    cfg = _resolve_plan_memory_config(settings, state)

    asim_plans_path, _ = asim_file_paths.get("beam_plans", (None, None))
    asim_persons_path, _ = asim_file_paths.get("persons", (None, None))
    asim_households_path, _ = asim_file_paths.get("households", (None, None))

    updated_hh = _read_required_table(
        asim_households_path, "households", "ActivitySim", file_format
    )
    updated_per = _read_required_table(
        asim_persons_path, "persons", "ActivitySim", file_format
    )
    updated_plans = _read_required_table(
        asim_plans_path, "plans", "ActivitySim", file_format
    )

    logger.info(
        "Replanned %d persons and %d households.",
        len(updated_per),
        len(updated_hh),
    )

    raw_original_plans = _load_previous_beam_plans(
        asim_file_paths, beam_scenario_folder, file_format
    )
    persons_final, households_final = _merge_population_tables(
        updated_per, updated_hh, beam_scenario_folder, file_format, cfg
    )
    original_plans, freight_plans = _partition_freight_and_active_passenger_plans(
        raw_original_plans, persons_final
    )

    replanned_person_ids = set(updated_per.index)
    if "person_id" in updated_plans.columns:
        replanned_person_ids = replanned_person_ids | set(updated_plans["person_id"])

    if cfg.plan_memory_unit == "household":
        unit_col = "_plan_memory_unit_id"
        person_to_hh = _build_person_to_household_map(persons_final)
        original_plans = _attach_plan_memory_unit_column(
            original_plans, person_to_hh, unit_col
        )
        updated_plans = _attach_plan_memory_unit_column(
            updated_plans, person_to_hh, unit_col
        )
        replanned_unit_ids: set[Any] = set(updated_hh.index)
        if "household_id" in updated_hh.columns:
            replanned_unit_ids |= set(updated_hh["household_id"].dropna())
        if unit_col in updated_plans.columns:
            replanned_unit_ids |= set(updated_plans[unit_col].dropna())
    else:
        unit_col = "person_id"
        replanned_unit_ids = replanned_person_ids

    combined_plans = _combine_historical_and_new_plans(
        original_plans, updated_plans, replanned_unit_ids, unit_col=unit_col
    )
    combined_plans, surviving_summary = _prune_plans_to_memory_limit(
        combined_plans, cfg.max_plans_memory, unit_col=unit_col
    )
    combined_plans = _select_active_plans(
        combined_plans,
        surviving_summary,
        replanned_unit_ids,
        cfg,
        unit_col=unit_col,
    )
    plans_final = _finalize_and_merge_freight_plans(combined_plans, freight_plans)

    return _write_merged_beam_tables(
        persons_final,
        households_final,
        plans_final,
        beam_scenario_folder,
        file_format,
        format_specific_output_records_fn,
    )


def copy_plans_from_asim(
    *,
    input_records: RecordStore,
    workspace: Any,
    state: Any,
    settings: SettingsLike,
    required_input_data: List[str],
    copy_initial_asim_files_fn: Callable[..., List[FileRecord]],
    merge_replanned_asim_files_fn: Callable[..., List[FileRecord]],
) -> RecordStore:
    if state.full_settings.activitysim is None:
        return RecordStore()

    logger.info("Attempting to copy final ASIM plans from input records.")
    file_format = settings.activitysim.file_format

    base_path = workspace.full_path

    asim_file_paths: Dict[str, Tuple[Optional[str], Optional[FileRecord]]] = {}
    for record in input_records.all_records():
        splt = record.short_name.rsplit("_", 2)
        shortened_name = (
            splt[0] if len(splt) > 1 and str.isdigit(splt[1]) else record.short_name
        )
        if shortened_name.endswith("_asim_out"):
            shortened_name = shortened_name.split("_asim_out")[0]
        if shortened_name == "plans":
            shortened_name = "beam_plans"
        if shortened_name in required_input_data:
            asim_file_paths[shortened_name] = (
                os.path.join(base_path, record.file_path),
                record,
            )
            logger.info(
                "Found ActivitySim output file %s: %s",
                record.short_name,
                record.file_path,
            )

    required_asim_base_names = ("households", "persons", "beam_plans")
    missing_records = [
        name for name in required_asim_base_names if name not in asim_file_paths
    ]
    if missing_records:
        raise ValueError(
            "BEAM requires ActivitySim input records for: "
            f"{', '.join(missing_records)}. "
            "BEAM preprocessing does not discover ActivitySim outputs from the workspace."
        )

    missing_sources: list[str] = []
    for name in required_asim_base_names:
        source_path, _record = asim_file_paths[name]
        if source_path is None or not os.path.exists(source_path):
            missing_sources.append(f"{name}={source_path}")
    if missing_sources:
        raise FileNotFoundError(
            "BEAM received ActivitySim input records whose source files do not exist: "
            f"{', '.join(missing_sources)}"
        )

    replan_iters = getattr(
        getattr(settings, "activitysim", None),
        "replan_iters",
        getattr(settings, "replan_iters", 0),
    )
    beam_settings = getattr(settings, "beam", None)
    discard_plans_every_year = getattr(beam_settings, "discard_plans_every_year", False)
    previous_beam_plans_path, _ = asim_file_paths.get("beam_plans_out", (None, None))

    should_merge = (
        getattr(state, "current_inner_iter", 0) > 0 and replan_iters > 0
    ) or (not discard_plans_every_year and previous_beam_plans_path is not None)

    if not should_merge:
        record_list = copy_initial_asim_files_fn(
            asim_file_paths,
            file_format,
            workspace,
        )
    else:
        record_list = merge_replanned_asim_files_fn(
            asim_file_paths,
            file_format,
            workspace,
        )

    return RecordStore(
        recordList=[record for record in record_list if record is not None]
    )


def handle_linkstats(
    *,
    workspace: Any,
    previous_beam_records: Sequence[FileRecord],
    store: RecordStore,
    state: Any,
    settings: SettingsLike,
) -> None:
    """
    Ensure a single explicit warm-start linkstats record is present.
    """

    def abs_from_record(rec: FileRecord) -> Optional[str]:
        if not rec.file_path:
            return None
        if os.path.isabs(rec.file_path):
            return rec.file_path
        return os.path.abspath(os.path.join(str(workspace.full_path), rec.file_path))

    beam_output_linkstats: Optional[FileRecord] = None
    warmstart_source: Optional[str] = None
    csv_pattern = re.compile(r"^linkstats_\d+_\d+$")
    parquet_pattern = re.compile(r"^linkstats_parquet_\d+_\d+$")

    # 1. Versioned BEAM output record: select the latest
    versioned_beam_records: List[FileRecord] = []
    for rec in previous_beam_records or []:
        short_name = rec.short_name or ""
        if not isinstance(short_name, str) or "_sub" in short_name:
            continue
        if (
            short_name.startswith("linkstats_y")
            or csv_pattern.match(short_name)
            or parquet_pattern.match(short_name)
        ):
            versioned_beam_records.append(rec)
    if versioned_beam_records:
        beam_output_linkstats = versioned_beam_records[-1]
        warmstart_source = "previous_beam_output"

    # 2. Explicit warmstart input record: select the latest without warning
    if beam_output_linkstats is None:
        warmstart_input_records: List[FileRecord] = []
        for rec in previous_beam_records or []:
            if rec.short_name == LINKSTATS_WARMSTART:
                warmstart_input_records.append(rec)
        if warmstart_input_records:
            beam_output_linkstats = warmstart_input_records[-1]
            rec_meta = beam_output_linkstats.metadata or {}
            source_meta = rec_meta.get("source")
            if source_meta:
                warmstart_source = str(source_meta)
            else:
                current_inner_iter = int(getattr(state, "current_inner_iter", 0) or 0)
                warmstart_source = (
                    "initial_inputs"
                    if current_inner_iter == 0
                    else "previous_beam_output"
                )

    # 3. Legacy unversioned record
    if beam_output_linkstats is None:
        for rec in previous_beam_records or []:
            if rec.short_name in {"linkstats", "linkstats_parquet"}:
                beam_output_linkstats = rec
                logger.warning(
                    "[NOT IDEAL] Using an unversioned `%s` record as warm-start input. "
                    "Prefer BEAM outputs logged as `linkstats_<year>_<inner_iter>` "
                    "or `linkstats_parquet_<year>_<inner_iter>` so lineage is unambiguous.",
                    rec.short_name,
                )
                warmstart_source = "previous_beam_output"
                break

    warmstart_abs_path = None
    if beam_output_linkstats is not None:
        warmstart_abs_path = abs_from_record(beam_output_linkstats)

    # 4. Fallback to initial linkstats path
    if warmstart_abs_path is None:
        warmstart_abs_path = resolve_initial_linkstats_path(settings, workspace)
        warmstart_source = "initial_inputs"

    if not warmstart_abs_path or not os.path.exists(warmstart_abs_path):
        logger.warning(
            "[BEAM Preprocessor] Warm-start linkstats file not found (source=%s): %s",
            warmstart_source,
            warmstart_abs_path,
        )
        return

    warmstart_abs_path = os.path.abspath(warmstart_abs_path)
    resolved_warmstart = Path(warmstart_abs_path).resolve()
    try:
        rel_to_ws = str(
            resolved_warmstart.relative_to(Path(workspace.full_path).resolve())
        )
        record_file_path = rel_to_ws
    except ValueError:
        record_file_path = str(resolved_warmstart)

    if hasattr(state, "set"):
        try:
            state.set("beam_warmstart_rel_path", record_file_path)
        except Exception:
            pass

    current_year = getattr(state, "current_year", getattr(state, "forecast_year", None))
    current_inner_iter = getattr(state, "current_inner_iter", None)

    warmstart_record = FileRecord(
        file_path=record_file_path,
        short_name=LINKSTATS_WARMSTART,
        description=f"Warmstart linkstats for BEAM y{current_year} i{current_inner_iter}",
        year=getattr(state, "forecast_year", None),
        iteration=current_inner_iter,
        metadata={
            "semantic_role": "beam_linkstats_warmstart",
            "source": warmstart_source,
        },
    )

    logger.info(
        "[BEAM Preprocessor] Using warm-start linkstats (source=%s): %s",
        warmstart_source,
        record_file_path,
    )
    store.add_record(warmstart_record)
