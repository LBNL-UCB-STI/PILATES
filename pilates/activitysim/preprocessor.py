import logging
import os
import shutil
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Optional, List, Tuple, Union, Dict

import numpy as np
import openmatrix as omx
import pandas as pd
import geopandas as gpd
import yaml

from pilates.config import PilatesConfig
from pilates.activitysim.outputs import ActivitySimPreprocessOutputs
from pilates.activitysim.config_roots import (
    configured_activitysim_sharrow,
    required_activitysim_config_roots,
    sync_activitysim_sharrow_configs,
)
from pilates.generic.preprocessor import GenericPreprocessor
from pilates.generic.records import FileRecord
from pilates.utils import consist_runtime as cr
from pilates.utils.coupler_helpers import artifact_to_path
from pilates.utils.geog import get_zone_from_points, get_block_geoms
from pilates.utils.usim_h5 import reconcile_usim_population_table_paths
from pilates.utils.zone_utils import (
    copy_canonical_zone_source_to_dir,
    load_canonical_zones,
    resolve_canonical_zone_source_path,
)
from pilates.utils.path_utils import find_project_root
from pilates.utils.settings_helper import get as get_setting
from pilates.workflows.artifact_keys import (
    ASIM_HOUSEHOLDS_IN,
    ASIM_LAND_USE_IN,
    ASIM_OMX_SKIMS,
    ASIM_PERSONS_IN,
    FINAL_SKIMS_OMX,
    USIM_POPULATION_BLOCKS_TABLE,
    USIM_POPULATION_HOUSEHOLDS_TABLE,
    USIM_POPULATION_JOBS_TABLE,
    USIM_POPULATION_PERSONS_TABLE,
)
from pilates.workflows.scope import StepScope
from pilates.workspace import Workspace

logger = logging.getLogger(__name__)
_ASIM_ATLAS_DISABLED_VEHICLE_MODEL_NAMES = frozenset(
    {
        "vehicle_ownership",
        "auto_ownership_simulate",
        "vehicle_type_choice",
        "vehicle_type_choice_simulate",
        "vehicle_allocation",
    }
)


#########################
#### Common functions ###
#########################
def _copy_path_if_needed(source_path: str, dest_path: str) -> str:
    source = Path(source_path)
    dest = Path(dest_path)
    try:
        if source.resolve() == dest.resolve():
            logger.info("ActivitySim source already at destination: %s", dest)
            return str(dest)
    except OSError:
        pass
    os.makedirs(os.path.dirname(os.fspath(dest)), exist_ok=True)
    shutil.copy2(os.fspath(source), os.fspath(dest))
    return os.fspath(dest)


def _copytree_if_needed(source_dir: str, dest_dir: str) -> str:
    source = Path(source_dir)
    dest = Path(dest_dir)
    try:
        if source.resolve() == dest.resolve():
            logger.info("ActivitySim tree already at destination: %s", dest)
            return str(dest)
    except OSError:
        pass
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(os.fspath(source), os.fspath(dest))
    return os.fspath(dest)


def _asim_mutable_configs_dir(workspace: "Workspace") -> str:
    get_configs_dir = getattr(workspace, "get_asim_mutable_configs_dir", None)
    if callable(get_configs_dir):
        return get_configs_dir()
    return os.path.join(
        getattr(workspace, "full_path", os.getcwd()), "activitysim", "configs"
    )


def zone_order(settings: PilatesConfig, workspace: "Workspace") -> np.ndarray:
    """
    Retrieves the ordered list of zone keys from the canonical zones file.

    This function reads the authoritative zone definition file to establish
    a consistent, sorted order for zones, which is crucial for creating
    ordered skim matrices.

    Args:
        settings (PilatesConfig): The current PILATES settings object,
            containing configuration for shared resources and geography.
        workspace (Workspace): The current workspace object, providing access to
            various data directories and state.

    Returns:
        np.ndarray: A one-dimensional NumPy array containing the ordered zone keys.
    """
    # Use load_canonical_zones to ensure a sorted, authoritative order.
    canonical_zones_df = load_canonical_zones(settings, workspace)
    # The index of the returned GeoDataFrame contains the sorted canonical zone IDs.
    order = canonical_zones_df.index.values
    return order


def read_skims(
    settings: PilatesConfig,
    mode: str = "a",
    data_dir: Optional[str] = None,
    file_name: str = "skims.omx",
) -> omx.File:
    """
    Opens an OpenMatrix (OMX) file for skims.

    This function provides a convenient way to open OMX skim files, handling
    default paths and different file access modes.

    Args:
        settings (PilatesConfig): The current PILATES settings object.
        mode (str): The file access mode.
            'r' for read-only;
            'w' to write (erases existing file);
            'a' to read/write an existing file (will create it if it doesn't exist).
        data_dir (Optional[str]): The directory where the OMX file is located.
            If None, it defaults to `settings.activitysim.local_mutable_data_folder`.
        file_name (str): The name of the OMX file. Defaults to "skims.omx".

    Returns:
        omx.File: An opened OpenMatrix file object.
    """
    if data_dir is None:
        data_dir = settings.activitysim.local_mutable_data_folder
    path = os.path.join(data_dir, file_name)
    skims = omx.open_file(path, mode=mode)
    return skims


def _should_refresh_skims_copy(source_path: str, dest_path: str) -> bool:
    """
    Decide whether ``source_path`` should be copied over ``dest_path``.

    Refresh when destination is missing, or when source appears newer/different.
    """
    if not os.path.exists(source_path):
        return False
    if not os.path.exists(dest_path):
        return True
    try:
        source_stat = os.stat(source_path)
        dest_stat = os.stat(dest_path)
    except OSError:
        return True

    if source_stat.st_size != dest_stat.st_size:
        return True
    if source_stat.st_mtime_ns > dest_stat.st_mtime_ns:
        return True
    return False


def _ensure_required_asim_config_dirs(
    *,
    configs_dest_dir: str,
    main_configs_dir: str,
) -> None:
    """
    Ensure expected ActivitySim config overlays exist in mutable configs.

    Some region config bundles only ship ``configs``/``configs_extended``.
    ActivitySim compile/run flows may still search ``configs_mp`` and
    ``configs_sh_compile``. When missing, synthesize them by copying from a
    stable base config directory.
    """
    required_dirs = required_asim_config_dirs(main_configs_dir)

    base_candidates = [main_configs_dir, "configs_extended", "configs"]
    base_dir = None
    for candidate in base_candidates:
        candidate_path = os.path.join(configs_dest_dir, candidate)
        if os.path.isdir(candidate_path):
            base_dir = candidate_path
            break

    if base_dir is None:
        raise RuntimeError(
            "ActivitySim mutable configs are missing all base directories. "
            f"Expected one of: {base_candidates} under {configs_dest_dir}"
        )

    for dirname in required_dirs:
        target_dir = os.path.join(configs_dest_dir, dirname)
        if os.path.isdir(target_dir):
            continue
        logger.warning(
            "ActivitySim config directory missing; synthesizing from base config. "
            "missing=%s base=%s",
            target_dir,
            base_dir,
        )
        shutil.copytree(base_dir, target_dir, dirs_exist_ok=True)


def required_asim_config_dirs(main_configs_dir: str) -> list[str]:
    """
    Return the canonical mutable ActivitySim config directories.

    The mutable config tree may contain a scenario-specific main root plus the
    standard overlay directories used by compile/run flows.
    """
    return [
        root.as_posix() for root in required_activitysim_config_roots(main_configs_dir)
    ]


def _is_atlas_vehicle_ownership_enabled(settings: PilatesConfig) -> bool:
    model = get_setting(
        settings,
        "run.models.vehicle_ownership",
        default=get_setting(settings, "vehicle_ownership_model"),
    )
    return str(model).lower() == "atlas"


def _model_name_for_activitysim_disable(model_entry: Any) -> Optional[str]:
    if isinstance(model_entry, str):
        return model_entry
    if isinstance(model_entry, dict) and len(model_entry) == 1:
        return str(next(iter(model_entry)))
    return None


def _disable_activitysim_vehicle_ownership_models_in_file(
    settings_path: Path,
) -> list[str]:
    loaded = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        return []
    models = loaded.get("models")
    if not isinstance(models, list):
        return []

    kept_models = []
    removed: list[str] = []
    for model in models:
        model_name = _model_name_for_activitysim_disable(model)
        if (
            model_name is not None
            and model_name.lower() in _ASIM_ATLAS_DISABLED_VEHICLE_MODEL_NAMES
        ):
            removed.append(model_name)
            continue
        kept_models.append(model)

    if not removed:
        return []

    loaded["models"] = kept_models
    settings_path.write_text(
        yaml.safe_dump(loaded, sort_keys=False),
        encoding="utf-8",
    )
    return removed


def _disable_activitysim_vehicle_ownership_models_for_atlas(
    *,
    settings: PilatesConfig,
    configs_dest_dir: str,
    main_configs_dir: str,
) -> Dict[str, list[str]]:
    """
    Remove ActivitySim ownership model steps when ATLAS is the ownership source.

    ATLAS owns household vehicle ownership in integrated runs. ActivitySim may
    still consume vehicle ownership fields, but it must not recompute them and
    overwrite the post-ATLAS population before BEAM staging.
    """
    if not _is_atlas_vehicle_ownership_enabled(settings):
        return {}

    removed_by_file: Dict[str, list[str]] = {}
    for dirname in required_asim_config_dirs(main_configs_dir):
        settings_path = Path(configs_dest_dir) / dirname / "settings.yaml"
        if not settings_path.exists():
            continue
        removed = _disable_activitysim_vehicle_ownership_models_in_file(settings_path)
        if not removed:
            continue
        removed_by_file[str(settings_path)] = removed
        logger.warning(
            "Disabled ActivitySim vehicle ownership model steps because ATLAS is "
            "the configured ownership source. settings=%s removed_models=%s",
            settings_path,
            removed,
        )
    return removed_by_file


####################################
def _resolve_preprocessor_workers(num_tasks: int) -> int:
    """
    Resolve bounded worker pool size for OD matrix preprocessing.

    Prevents CPU oversubscription and OOM kills on high-core HPC nodes (e.g. 128 cores),
    where cpu_count() - 1 would spawn 127 processes competing with OpenMP threads.
    """
    if num_tasks <= 0:
        return 1
    available_cpus = max(1, cpu_count() - 1)
    env_cap = os.environ.get("PILATES_PREPROCESSOR_WORKERS") or os.environ.get(
        "PILATES_THREADS"
    )
    if env_cap:
        try:
            available_cpus = min(available_cpus, max(1, int(env_cap)))
        except ValueError:
            pass
    workers = min(available_cpus, num_tasks, 16)
    return max(1, workers)


class ActivitysimPreprocessor(GenericPreprocessor):
    """
    ActivitySim-specific preprocessor that consolidates all preprocessing steps.
    """

    @staticmethod
    def declared_expected_inputs(
        settings: PilatesConfig, state: "StepScope", workspace: "Workspace"
    ) -> Dict[str, Union[str, None]]:
        """
        Declare the input paths/artifacts this preprocessor expects without disk checks.
        """
        del state
        region = get_setting(settings, "run.region")
        region_to_region_id = (
            get_setting(settings, "urbansim.region_mappings.region_to_region_id", {})
            or {}
        )
        region_id = (
            region_to_region_id.get(region)
            if isinstance(region_to_region_id, dict)
            else None
        )
        input_template = get_setting(settings, "urbansim.input_file_template")
        usim_input_path = None
        if region_id is not None and input_template:
            usim_input_fname = input_template.format(region_id=region_id)
            usim_stem, usim_ext = os.path.splitext(usim_input_fname)
            # ponytail: declare dedicated *_population_source.h5 destination directly
            usim_input_path = os.path.join(
                workspace.get_usim_mutable_data_dir(),
                f"{usim_stem}_population_source{usim_ext}",
            )

        skims_fname = get_setting(settings, "shared.skims.fname")
        final_skims_path = None
        if region and skims_fname:
            final_skims_path = os.path.join(
                workspace.get_beam_mutable_data_dir(),
                region,
                skims_fname,
            )
        return {
            "asim_mutable_configs_dir": _asim_mutable_configs_dir(workspace),
            "usim_population_source_h5": usim_input_path,
            FINAL_SKIMS_OMX: final_skims_path,
        }

    def __init__(
        self,
        model_name: str,
        state: "StepScope",
    ):
        super().__init__(model_name, state)

    def preprocess(
        self,
        workspace: "Workspace",
        final_skims_omx: Optional[Any] = None,
        allow_workspace_skim_fallback: bool = True,
        prepare_omx_skims: bool = True,
        population_source_h5_path: Optional[str] = None,
        usim_population_households_table: Optional[str] = None,
        usim_population_persons_table: Optional[str] = None,
        usim_population_jobs_table: Optional[str] = None,
        usim_population_blocks_table: Optional[str] = None,
        usim_datastore_h5: Optional[Any] = None,
        usim_datastore_base_h5: Optional[Any] = None,
    ) -> ActivitySimPreprocessOutputs:
        self.state.set_sub_stage_progress("preprocessor")
        preprocess_kwargs: Dict[str, Any] = {}
        if final_skims_omx is not None:
            preprocess_kwargs["final_skims_omx"] = final_skims_omx
        if not allow_workspace_skim_fallback:
            preprocess_kwargs["allow_workspace_skim_fallback"] = False
        if not prepare_omx_skims:
            preprocess_kwargs["prepare_omx_skims"] = False
        if population_source_h5_path is None:
            population_source_h5_path = (
                str(usim_datastore_h5)
                if usim_datastore_h5 is not None
                else (
                    str(usim_datastore_base_h5)
                    if usim_datastore_base_h5 is not None
                    else None
                )
            )
        if population_source_h5_path is not None:
            preprocess_kwargs["population_source_h5_path"] = population_source_h5_path
        resolved_table_paths = {
            "households": usim_population_households_table,
            "persons": usim_population_persons_table,
            "jobs": usim_population_jobs_table,
            "blocks": usim_population_blocks_table,
        }
        if any(path is not None for path in resolved_table_paths.values()):
            preprocess_kwargs["resolved_h5_table_paths"] = {
                key: value
                for key, value in resolved_table_paths.items()
                if value is not None
            }
        return self._preprocess(
            workspace,
            **preprocess_kwargs,
        )

    def _preprocess(
        self,
        workspace: "Workspace",
        final_skims_omx: Optional[Any] = None,
        allow_workspace_skim_fallback: bool = True,
        prepare_omx_skims: bool = True,
        population_source_h5_path: Optional[str] = None,
        resolved_h5_table_paths: Optional[Dict[str, str]] = None,
    ) -> ActivitySimPreprocessOutputs:
        """
        Run all preprocessing steps for ActivitySim in order.
        """
        settings = getattr(self.state, "full_settings", None)
        if settings is None:
            raise ValueError("Workflow state must have a 'full_settings' attribute.")

        logger.info("Starting ActivitysimPreprocessor.preprocess()")

        skims_omx_path: Optional[Path] = None
        if prepare_omx_skims:
            # Record inputs to preprocessor. Raw BEAM skims are a bootstrap input.
            skims_fname = settings.shared.skims.fname
            explicit_skims_path = (
                str(Path(final_skims_omx))
                if final_skims_omx is not None and Path(final_skims_omx).exists()
                else None
            )
            path_to_beam_skims_in_current_run_workspace = (
                explicit_skims_path
                if explicit_skims_path is not None
                else os.path.join(
                    workspace.get_beam_mutable_data_dir(),
                    settings.run.region,
                    skims_fname,
                )
            )

            if explicit_skims_path is not None:
                logger.info(
                    "[ActivitysimPreprocessor] Using explicit final_skims_omx artifact: %s",
                    explicit_skims_path,
                )
            elif final_skims_omx is not None:
                logger.warning(
                    "[ActivitysimPreprocessor] Explicit final_skims_omx artifact did not "
                    "resolve to an existing path: %s. Falling back to legacy BEAM skims discovery.",
                    final_skims_omx,
                )

            if explicit_skims_path is None and not allow_workspace_skim_fallback:
                raise FileNotFoundError(
                    "ActivitySim preprocess requires the resolved final_skims_omx "
                    "handoff after BEAM has run."
                )

            # Ensure BEAM input data is present, even if Initialization was skipped or incomplete
            if explicit_skims_path is None and not os.path.exists(
                path_to_beam_skims_in_current_run_workspace
            ):
                from pilates.activitysim.admission import (
                    ActivitySimInputAdmissionError,
                    has_initial_skims_admission_policy,
                )

                if has_initial_skims_admission_policy(settings):
                    policy = settings.activitysim.admission.initial_skims
                    if policy is not None and policy.mode == "strict":
                        raise ActivitySimInputAdmissionError(
                            "ActivitySim initial skims admission policy is strict, "
                            "but no staged skims exist in workspace and silent fallback "
                            "to production skims is prohibited: "
                            f"{path_to_beam_skims_in_current_run_workspace}"
                        )
                logger.info(
                    "[ActivitysimPreprocessor] BEAM skims not found in current workspace. Copying from production."
                )
                try:
                    from pilates.beam.preprocessor import BeamPreprocessor

                    beam_production_path = BeamPreprocessor._find_beam_production_path(
                        settings, settings.run.region
                    )
                except Exception:
                    beam_production_path = os.path.abspath(
                        os.path.join(
                            find_project_root(),
                            "pilates",
                            "beam",
                            "production",
                            settings.run.region,
                        )
                    )
                dest_dir = os.path.dirname(path_to_beam_skims_in_current_run_workspace)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.copyfile(
                    os.path.join(beam_production_path, skims_fname),
                    path_to_beam_skims_in_current_run_workspace,
                )

            if os.path.exists(path_to_beam_skims_in_current_run_workspace):
                skims_loc = os.path.join(
                    workspace.get_asim_mutable_data_dir(), "skims.omx"
                )
                os.makedirs(os.path.dirname(skims_loc), exist_ok=True)
                if _should_refresh_skims_copy(
                    path_to_beam_skims_in_current_run_workspace, skims_loc
                ):
                    shutil.copyfile(
                        path_to_beam_skims_in_current_run_workspace, skims_loc
                    )
                    logger.info(
                        "Refreshed ActivitySim skims OMX from BEAM source: %s -> %s",
                        path_to_beam_skims_in_current_run_workspace,
                        skims_loc,
                    )
                else:
                    Path(skims_loc).touch()
                    logger.debug(
                        "Reusing existing ActivitySim skims OMX (no BEAM source change): %s",
                        skims_loc,
                    )
            else:
                raise FileNotFoundError(
                    "ActivitySim OMX skims could not be staged because no BEAM "
                    "skims file exists at "
                    f"{path_to_beam_skims_in_current_run_workspace}. "
                    "Legacy raw-BEAM-CSV skim building has been removed."
                )

            resolved_skims_path = artifact_to_path(skims_loc, workspace)
            if resolved_skims_path is not None:
                skims_omx_path = Path(resolved_skims_path)
        else:
            logger.info(
                "[ActivitysimPreprocessor] Skipping OMX skim preparation; "
                "ActivitySim will consume the prior BEAM-updated Zarr skims."
            )

        # 2. Create ActivitySim input data from UrbanSim H5
        logger.info("Using H5 input mode for ActivitySim")
        if not population_source_h5_path:
            raise ValueError(
                "ActivitySim preprocess requires an explicit population_source_h5_path."
            )
        create_kwargs: Dict[str, Any] = {
            "usim_store_path": population_source_h5_path,
        }
        if resolved_h5_table_paths is not None:
            create_kwargs["resolved_h5_table_paths"] = resolved_h5_table_paths
        data_from_usim = create_asim_data_from_h5(
            settings,
            self.state,
            workspace,
            **create_kwargs,
        )

        logger.info("ActivitysimPreprocessor.preprocess() completed.")

        records_by_key = {
            record.short_name: record for record in data_from_usim if record.short_name
        }
        output_values: Dict[str, Union[Path, Dict[str, str]]] = {
            "mutable_data_dir": Path(workspace.get_asim_mutable_data_dir())
        }
        if skims_omx_path is not None:
            output_values["omx_skims"] = skims_omx_path
        input_hashes: Dict[str, str] = {}
        preprocess_record_fields = (
            ("land_use_table", ASIM_LAND_USE_IN),
            ("households_table", ASIM_HOUSEHOLDS_IN),
            ("persons_table", ASIM_PERSONS_IN),
            ("omx_skims", ASIM_OMX_SKIMS),
        )
        for field_name, record_key in preprocess_record_fields:
            record = records_by_key.get(record_key)
            if record is None:
                continue
            record_path = artifact_to_path(record.file_path, workspace)
            if record_path is not None:
                output_values[field_name] = Path(record_path)
            if record.content_hash:
                input_hashes[record_key] = record.content_hash
        output_values["input_hashes"] = input_hashes
        return ActivitySimPreprocessOutputs(**output_values)


#######################################
#### UrbanSim to ActivitySim tables ###
#######################################
def _get_park_cost(
    zones: pd.DataFrame,
    weights: List[float],
    index_cols: List[str],
    output_cols: List[str],
) -> pd.Series:
    """
    Calculates a 'parking cost' metric based on weighted sums of various
    zone-level attributes.

    Args:
        zones (pd.DataFrame): A DataFrame containing zone data with the
            `output_cols` present.
        weights (List[float]): A list of numerical weights to apply to the
            corresponding `index_cols`.
        index_cols (List[str]): A list of column names from `zones` that
            correspond to the `weights`.
        output_cols (List[str]): A list of column names from `zones` that
            will be used in the matrix multiplication with `weights`.

    Returns:
        pd.Series: A pandas Series representing the calculated parking cost
            for each zone, with values clipped at 0 (no negative costs).
    """
    params = pd.Series(weights, index=index_cols)
    cols = zones[output_cols]
    s = cols @ params
    return s.where(s > 0, 0)


def _compute_area_type_metric(zones: pd.DataFrame) -> pd.Series:
    """
    Computes a metric used to classify urban area types based on population,
    employment, and acreage.

    This metric is sensitive to the region and TAZ geometries it was designed
    for (SF Bay Area). Its accuracy should be visually assessed for new regions.

    Args:
        zones (pd.DataFrame): A DataFrame containing zone data with 'TOTPOP',
            'TOTEMP', and 'TOTACRE' columns.

    Returns:
        pd.Series: A pandas Series containing the computed area type metric
            for each zone, with NaN values filled with 0.
    """
    """
    Because of the modifiable areal unit problem, it is probably a good
    idea to visually assess the accuracy of this metric when implementing
    in a new region. The metric was designed using SF Bay Area data and TAZ
    geometries. So what is considered "suburban" by SFMTC standard might be
    "urban" or "urban fringe" in less densesly developed regions, which
    can impact the results of the auto ownership and mode choice models.

    This issue should eventually resolve itself once we are able to re-
    estimate these two models for every new region/implementation. In the
    meantime, we expect that for regions less dense than the SF Bay Area,
    the area types classifications will be overly conservative. If anything,
    this bias results towards higher auto-ownership and larger auto-oriented
    mode shares. However, we haven't found this to be the case.
    """
    zones_df = zones[["TOTPOP", "TOTEMP", "TOTACRE"]].copy()

    metric_vals = ((1 * zones_df["TOTPOP"]) + (2.5 * zones_df["TOTEMP"])) / zones_df[
        "TOTACRE"
    ]

    return metric_vals.fillna(0)


def _compute_area_type(zones: pd.DataFrame) -> pd.Series:
    """
    Classifies zones into urban area types based on the `area_type_metric`.

    The classification uses predefined bins to assign an integer area type:
    0 = regional core, 1 = central business district, 2 = urban business,
    3 = urban, 4 = suburban, 5 = rural.

    Args:
        zones (pd.DataFrame): A DataFrame containing zone data, which must
            include an 'area_type_metric' column.

    Returns:
        pd.Series: A pandas Series (of string type) indicating the classified
            area type for each zone.
    """
    # Integer, 0=regional core, 1=central business district,
    # 2=urban business, 3=urban, 4=suburban, 5=rural
    area_types = pd.cut(
        zones["area_type_metric"],
        [0, 6, 30, 55, 100, 300, float("inf")],
        labels=["5", "4", "3", "2", "1", "0"],
        include_lowest=True,
    ).astype(str)
    return area_types


def _coerce_integer_like_columns(df: pd.DataFrame) -> List[str]:
    """
    Convert float columns that only contain whole numbers back to int64.

    GeoPandas can promote nullable integer columns to float when reading the
    canonical zone source. If those columns are later written as values like
    ``0.0``, ActivitySim may reject them when it reads the CSV with an integer
    dtype.
    """
    coerced: List[str] = []
    for col in df.columns:
        series = df[col]
        if not pd.api.types.is_float_dtype(series):
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        valid = numeric.dropna()
        if valid.empty:
            continue

        values = valid.to_numpy(dtype=float, copy=False)
        if not np.isfinite(values).all():
            continue
        if not np.allclose(values, np.round(values)):
            continue

        df[col] = np.round(numeric.fillna(0)).astype("int64")
        coerced.append(col)

    return coerced


def _log_land_use_table_schema(df: pd.DataFrame) -> None:
    """
    Emit a compact debug summary of the land_use CSV schema.

    This is intended for diagnosing CSV dtype mismatches without changing the
    runtime behavior of the preprocess step.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return

    logger.debug(
        "Land use table schema before CSV write (%d columns):", len(df.columns)
    )
    for start in range(0, len(df.columns), 8):
        parts: List[str] = []
        for pos, col in enumerate(df.columns[start : start + 8], start=start + 1):
            series = df[col]
            nulls = int(series.isna().sum())
            dtype = str(series.dtype)
            annotation = ""
            if pd.api.types.is_float_dtype(series):
                numeric = pd.to_numeric(series, errors="coerce").dropna()
                if not numeric.empty:
                    values = numeric.to_numpy(dtype=float, copy=False)
                    if np.isfinite(values).all() and np.allclose(
                        values, np.round(values)
                    ):
                        annotation = ", integer_like_float"
            parts.append(f"{pos}:{col}({dtype}, nulls={nulls}{annotation})")
        logger.debug("  %s", " | ".join(parts))


def enrollment_tables(
    settings: PilatesConfig,
    zones: gpd.GeoDataFrame,
    enrollment_type: str = "schools",
    asim_zone_id_col: str = "TAZ",
    workspace: Optional["Workspace"] = None,
) -> pd.DataFrame:
    """
    Loads pre-built school or college enrollment data from disk and maps
    enrollment locations to ActivitySim zones if not already mapped.

    Zone-mapped tables are written strictly into the step workspace (never back
    into ``pilates/utils/data/<region>/``).
    """
    if enrollment_type not in ("schools", "colleges"):
        raise KeyError("enrollment_type must be one of ['schools', 'colleges']")

    region = settings.run.region
    local_crs = settings.shared.geography.local_crs

    zone_type = settings.shared.geography.zones.zone_type
    data_dir = Path(__file__).resolve().parent.parent / "utils" / "data" / region
    target_path = data_dir / f"{zone_type}_{enrollment_type}.csv"
    legacy_path = data_dir / f"{enrollment_type}.csv"

    chosen_path: Optional[Path] = None
    if target_path.exists():
        chosen_path = target_path
    elif legacy_path.exists():
        chosen_path = legacy_path

    if chosen_path is None:
        raise FileNotFoundError(
            f"Offline {enrollment_type} enrollment table not found for region '{region}' "
            f"(zone_type='{zone_type}'). Expected one of:\n"
            f"  - {target_path}\n"
            f"  - {legacy_path}\n"
            "Live HTTP downloads from educationdata.urban.org have been removed; "
            f"stage the pre-built {enrollment_type} CSV in {data_dir} before running."
        )

    logger.info(
        "Reading %s enrollment data from disk: %s", enrollment_type, chosen_path
    )
    enrollment = pd.read_csv(chosen_path, dtype={asim_zone_id_col: str})

    if asim_zone_id_col not in enrollment.columns:
        enrollment_df = enrollment[["x", "y"]].copy()
        enrollment_df.index.name = "school_id"
        enrollment[asim_zone_id_col] = get_zone_from_points(
            enrollment_df, zones, local_crs
        )

        enrollment = enrollment.dropna(subset=[asim_zone_id_col])
        enrollment[asim_zone_id_col] = enrollment[asim_zone_id_col].astype(str)
        del enrollment_df
        if workspace is not None:
            workspace_target = (
                Path(workspace.get_asim_mutable_data_dir())
                / f"{zone_type}_{enrollment_type}.csv"
            )
            logger.info(
                "Saving zone-mapped %s enrollment data to step workspace: %s",
                enrollment_type,
                workspace_target,
            )
            workspace_target.parent.mkdir(parents=True, exist_ok=True)
            enrollment.to_csv(workspace_target)

    return enrollment


def ensure_activitysim_mutable_configs(
    settings: PilatesConfig,
    workspace: Optional["Workspace"] = None,
    folder_path: Optional[str] = None,
    *,
    workspace_root: Optional[str | Path] = None,
) -> Path:
    """
    Idempotently prepare ActivitySim mutable data and config directories in the workspace.
    """
    mutable_data_rel = str(
        get_setting(
            settings,
            "activitysim.local_mutable_data_folder",
            "activitysim/data",
        )
        or "activitysim/data"
    )
    mutable_configs_rel = str(
        get_setting(
            settings,
            "activitysim.local_mutable_configs_folder",
            "activitysim/configs",
        )
        or "activitysim/configs"
    )
    root_dir: Optional[str] = (
        str(workspace_root) if workspace_root is not None else None
    )
    if root_dir is None and workspace is not None:
        try:
            root_dir = str(workspace.full_path)
        except AttributeError:
            root_dir = None

    input_dir: Optional[str] = None
    if folder_path is not None:
        input_dir = str(folder_path)
    elif workspace is not None:
        try:
            input_dir = str(workspace.get_asim_mutable_data_dir())
        except AttributeError:
            if root_dir is not None:
                input_dir = os.path.join(root_dir, mutable_data_rel)
            else:
                try:
                    input_dir = os.path.abspath(
                        os.path.join(
                            str(workspace.get_asim_mutable_configs_dir()),
                            "..",
                            "data",
                        )
                    )
                except AttributeError:
                    input_dir = None
    elif root_dir is not None:
        input_dir = os.path.join(root_dir, mutable_data_rel)
    else:
        input_dir = mutable_data_rel

    from pilates.workspace import is_dry_run_workspace

    if is_dry_run_workspace(workspace):
        return Path(input_dir)

    configs_dest_dir: Optional[str] = None
    if workspace is not None and folder_path is None:
        try:
            configs_dest_dir = str(workspace.get_asim_mutable_configs_dir())
        except AttributeError:
            if root_dir is not None:
                configs_dest_dir = os.path.join(root_dir, mutable_configs_rel)
    elif root_dir is not None and folder_path is None:
        configs_dest_dir = os.path.join(root_dir, mutable_configs_rel)

    if configs_dest_dir is None and input_dir is not None:
        configs_dest_dir = os.path.abspath(
            os.path.join(input_dir, "..", "..", mutable_configs_rel)
        )
    if configs_dest_dir is None:
        return Path(mutable_configs_rel)
    if (
        folder_path is None
        and workspace_root is None
        and isinstance(workspace, Workspace)
        and workspace._asim_mutable_staged_dir == configs_dest_dir
        and os.path.isdir(configs_dest_dir)
    ):
        return Path(configs_dest_dir)

    region = get_setting(settings, "run.region")
    project_root = find_project_root(start_path=os.path.dirname(__file__))
    if not project_root:
        project_root = os.path.realpath(os.getcwd())

    def _resolve_inputs_path(path: str) -> str:
        if not path:
            return path
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(project_root, path))

    # --- 1. Handle Canonical Zone Geometries ---
    try:
        zones_config = settings.shared.geography.zones
    except AttributeError:
        zones_config = get_setting(settings, "shared.geography.zones")
    if zones_config is not None and input_dir is not None:
        zone_source_path = resolve_canonical_zone_source_path(settings, workspace)
        if zone_source_path and os.path.exists(zone_source_path):
            zone_fname = os.path.basename(zone_source_path)
            asim_zones_path = os.path.join(input_dir, zone_fname)
            if os.path.abspath(zone_source_path) == os.path.abspath(
                asim_zones_path
            ) or os.path.exists(asim_zones_path):
                logger.info(
                    "Canonical zones already at destination: %s",
                    asim_zones_path,
                )
            else:
                logger.info(
                    "Copying canonical zones from %s to %s",
                    zone_source_path,
                    asim_zones_path,
                )
                copy_canonical_zone_source_to_dir(zone_source_path, input_dir)

    # --- 2. Handle Clipped Geometries (from BEAM) ---
    clipped_geoms_rel_path = get_setting(settings, "activitysim.clipped_geoms_path")
    beam_local_input = get_setting(settings, "beam.local_input_folder")
    beam_router_dir = get_setting(settings, "beam.router_directory")
    if clipped_geoms_rel_path and region and beam_local_input and beam_router_dir:
        beam_prod_dir = _resolve_inputs_path(str(beam_local_input))
        router_dir = os.path.join(beam_prod_dir, str(region), str(beam_router_dir))
        clipped_geoms_source_path = os.path.join(
            router_dir, str(clipped_geoms_rel_path)
        )
        if os.path.exists(clipped_geoms_source_path):
            clipped_fname = os.path.basename(clipped_geoms_source_path)
            asim_clipped_path = os.path.join(input_dir, clipped_fname)
            if not os.path.exists(asim_clipped_path):
                _copy_path_if_needed(clipped_geoms_source_path, asim_clipped_path)

    # --- 3. Handle ActivitySim Configs ---
    main_configs_dir = str(
        get_setting(settings, "activitysim.main_configs_dir", "configs") or "configs"
    )
    local_configs_folder = get_setting(settings, "activitysim.local_configs_folder")
    configs_source_dir = (
        os.path.join(_resolve_inputs_path(str(local_configs_folder)), str(region))
        if local_configs_folder and region
        else None
    )

    has_existing_base = any(
        os.path.isdir(os.path.join(configs_dest_dir, cand))
        for cand in (main_configs_dir, "configs_extended", "configs")
    )
    if (
        not has_existing_base
        and configs_source_dir is not None
        and os.path.isdir(configs_source_dir)
    ):
        logger.info(
            "Copying ActivitySim configs from %s to %s",
            configs_source_dir,
            configs_dest_dir,
        )
        shutil.copytree(configs_source_dir, configs_dest_dir, dirs_exist_ok=True)
        has_existing_base = any(
            os.path.isdir(os.path.join(configs_dest_dir, cand))
            for cand in (main_configs_dir, "configs_extended", "configs")
        )

    if local_configs_folder:
        common_source_dir = os.path.join(
            _resolve_inputs_path(str(local_configs_folder)),
            "common",
        )
        common_dest_dir = os.path.join(configs_dest_dir, "configs_common")
        if os.path.isdir(common_source_dir) and not os.path.isdir(common_dest_dir):
            shutil.copytree(common_source_dir, common_dest_dir, dirs_exist_ok=True)

    if has_existing_base:
        _ensure_required_asim_config_dirs(
            configs_dest_dir=configs_dest_dir,
            main_configs_dir=main_configs_dir,
        )
        _disable_activitysim_vehicle_ownership_models_for_atlas(
            settings=settings,
            configs_dest_dir=configs_dest_dir,
            main_configs_dir=main_configs_dir,
        )
        sync_activitysim_sharrow_configs(
            configs_dest_dir,
            main_configs_dir=main_configs_dir,
            sharrow=configured_activitysim_sharrow(settings),
        )
    elif local_configs_folder:
        os.makedirs(configs_dest_dir, exist_ok=True)

    if (
        folder_path is None
        and workspace_root is None
        and isinstance(workspace, Workspace)
    ):
        workspace._asim_mutable_staged_dir = configs_dest_dir
    return Path(configs_dest_dir)


def _update_persons_table(
    persons: pd.DataFrame,
    households: pd.DataFrame,
    unassigned_households: pd.Series,
    blocks: pd.DataFrame,
    asim_zone_id_col: str = "TAZ",
    settings: Optional[PilatesConfig] = None,
    state: Optional["StepScope"] = None,
) -> pd.DataFrame:
    """
    Updates person attributes and assigns zones for ActivitySim processing.

    This function cleans and enriches the persons DataFrame by:
    - Removing persons belonging to unassigned households.
    - Assigning ActivitySim zone IDs based on household block IDs.
    - Calculating person types (`ptype`), employment status (`pemploy`),
      and student status (`pstudent`) based on age, worker, and student flags.
    - Adding home coordinates (x, y) from block data.
    - Converting and cleaning workplace and school TAZs.
    - Filtering out invalid records (e.g., null zone IDs, invalid ages).
    - Recalculating `member_id` within each household.
    - Clearing school/work locations for specific person types (e.g., workers
      shouldn't have school locations, non-workers/students shouldn't have
      work/school locations).
    - Marking subsets of workers/students for mandatory location re-assignment.

    Args:
        persons (pd.DataFrame): DataFrame containing person records.
        households (pd.DataFrame): DataFrame containing household records,
            including 'block_id'.
        unassigned_households (pd.Series): A Series of household IDs that
            could not be assigned to a location. Persons from these households
            will be dropped.
        blocks (pd.DataFrame): DataFrame containing block/zone information,
            including 'x', 'y' coordinates and the `asim_zone_id_col`.
        asim_zone_id_col (str): Column name for the ActivitySim zone ID
            (e.g., 'TAZ'). Defaults to 'TAZ'.
        settings (PilatesConfig, optional): PILATES settings for configurable
            re-assignment shares.
        state (WorkflowState, optional): Workflow state used to derive
            deterministic sampling seeds.

    Returns:
        pd.DataFrame: DataFrame with updated and cleaned person attributes,
            ready for ActivitySim.
    """

    def _normalize_person_location_columns() -> None:
        """
        Phase 1 of the persons-schema migration: emit canonical ActivitySim
        location columns while preserving the older PILATES aliases.

        Phase 2 should update PILATES internals to prefer the canonical columns
        end-to-end and then remove the transitional aliases `work_zone_id`,
        `workplace_taz`, and `school_taz`.
        """

        canonical_sources = {
            "workplace_zone_id": (
                "workplace_zone_id",
                "workplace_taz",
                "work_zone_id",
            ),
            "school_zone_id": (
                "school_zone_id",
                "school_taz",
            ),
        }

        for canonical_col, source_candidates in canonical_sources.items():
            source_col = next(
                (
                    candidate
                    for candidate in source_candidates
                    if candidate in persons.columns
                ),
                None,
            )
            if source_col is None:
                persons[canonical_col] = -1
                continue
            persons[canonical_col] = (
                pd.to_numeric(persons[source_col], errors="coerce")
                .fillna(-1)
                .astype(int)
            )

        # Keep these aliases temporarily so older PILATES warm-start/postprocess
        # code keeps working while configs move to the canonical ActivitySim names.
        persons["work_zone_id"] = persons["workplace_zone_id"]
        persons["workplace_taz"] = persons["workplace_zone_id"]
        persons["school_taz"] = persons["school_zone_id"]

    # Convert index to int and filter out unassigned persons
    persons.index = persons.index.astype(int)
    unassigned_mask = persons.household_id.isin(unassigned_households)
    logger.info(
        f"Dropping {unassigned_mask.sum()} people from {unassigned_households.shape[0]} unassigned households"
    )

    persons = persons.loc[~unassigned_mask].copy()

    household_zone_map = households["block_id"].map(blocks[asim_zone_id_col])
    persons[asim_zone_id_col] = (
        persons["household_id"].map(household_zone_map).astype(str)
    )

    # Precalculate age ranges and worker/student status
    persons["age"] = persons["age"].fillna(-1)
    age_ranges = {
        "adult": persons.age >= 18,
        "working_age": persons.age.between(18, 64, inclusive="both"),
        "senior": persons.age >= 65,
        "teen": persons.age.between(16, 17, inclusive="both"),
        "child": persons.age.between(6, 15, inclusive="both"),
        "young_child": persons.age.between(0, 5, inclusive="both"),
    }

    # Calculate person types more efficiently
    conditions = [
        (
            age_ranges["adult"] & (persons.worker == 1) & (persons.student != 1)
        ),  # type 1
        (age_ranges["adult"] & (persons.student == 1)),  # type 3
        (
            age_ranges["working_age"] & (persons.worker != 1) & (persons.student != 1)
        ),  # type 4
        (
            age_ranges["senior"] & (persons.worker != 1) & (persons.student != 1)
        ),  # type 5
        age_ranges["teen"],  # type 6
        age_ranges["child"],  # type 7
        age_ranges["young_child"],  # type 8
    ]
    values = [1, 3, 4, 5, 6, 7, 8]
    persons["ptype"] = np.select(conditions, values, default=0)

    # Calculate employment status
    conditions = [
        ((persons.worker == 1) & (persons.age >= 16)),  # type 1
        ((persons.worker == 0) & (persons.age >= 16)),  # type 3
        (persons.age < 16),  # type 4
    ]
    values = [1, 3, 4]
    persons["pemploy"] = np.select(conditions, values, default=0)

    # Calculate student status
    conditions = [
        (persons.age <= 18),  # type 1
        ((persons.student == 1) & (persons.age > 18)),  # type 2
        (persons.student == 0),  # type 3
    ]
    values = [1, 2, 3]
    persons["pstudent"] = np.select(conditions, values, default=0)

    # Add home coordinates efficiently
    home_coords = (
        households[["block_id"]]
        .merge(blocks[["x", "y"]], left_on="block_id", right_index=True)
        .set_index(households.index)
    )
    persons["home_x"] = persons["household_id"].map(home_coords["x"])
    persons["home_y"] = persons["household_id"].map(home_coords["y"])

    _normalize_person_location_columns()

    # Clean numeric fields
    persons["worker"] = pd.to_numeric(persons["worker"], errors="coerce").fillna(0)
    persons["student"] = pd.to_numeric(persons["student"], errors="coerce").fillna(0)

    # Filter invalid records
    mask = ~persons[asim_zone_id_col].isnull() & (persons["age"] >= 1.0)

    persons = persons.loc[mask].dropna().copy()

    # Current ActivitySim configs expect these logsum fields to exist on the
    # input persons table, but they can start empty and be populated by the
    # location models during the run.
    for logsum_col in ("workplace_location_logsum", "school_location_logsum"):
        if logsum_col not in persons.columns:
            persons[logsum_col] = np.nan

    # Reset member IDs
    persons["member_id"] = persons.groupby("household_id").cumcount() + 1

    # Clear school/work locations for specific person types
    workers_mask = persons["ptype"] == 1
    nonwork_mask = persons.ptype.isin([4, 5])

    # Clear school locations for workers
    if "school_zone_id" in persons.columns:
        before_count = (workers_mask & (persons.school_zone_id >= 0)).sum()
        persons.loc[
            workers_mask,
            ["school_zone_id", "school_taz", "school_location_logsum"],
        ] = [-1, -1, np.nan]
        after_count = (workers_mask & (persons.school_zone_id >= 0)).sum()
        logger.info(
            f"Workers with school location: {before_count} before, {after_count} after cleaning"
        )

    # Clear work/school locations for non-workers
    if all(col in persons.columns for col in ["workplace_zone_id", "school_zone_id"]):
        before_school = (nonwork_mask & (persons.school_zone_id > 0)).sum()
        before_work = (nonwork_mask & (persons.workplace_zone_id > 0)).sum()
        persons.loc[
            nonwork_mask,
            [
                "school_zone_id",
                "school_taz",
                "workplace_zone_id",
                "workplace_taz",
                "work_zone_id",
            ],
        ] = -1
        persons.loc[
            nonwork_mask,
            ["school_location_logsum", "workplace_location_logsum"],
        ] = np.nan
        after_school = (nonwork_mask & (persons.school_zone_id > 0)).sum()
        after_work = (nonwork_mask & (persons.workplace_zone_id > 0)).sum()

        logger.info(
            f"Non-workers/students with school location: {before_school} before, {after_school} after"
        )
        logger.info(
            f"Non-workers/students with work location: {before_work} before, {after_work} after"
        )

    persons["needs_workplace_reassignment"] = False
    persons["needs_school_reassignment"] = False

    def _rng_for(offset: int) -> np.random.Generator:
        base_seed = (
            get_setting(settings, "activitysim.random_seed", 0) if settings else 0
        )
        if base_seed is None:
            base_seed = 0
        if isinstance(state, StepScope):
            year = int(state.forecast_year)
            iteration = int(state.iteration or 0)
        elif state is not None:
            year = int(
                get_setting(state, "forecast_year", get_setting(state, "year", 0)) or 0
            )
            iteration = int(
                get_setting(
                    state, "current_inner_iter", get_setting(state, "iteration", 0)
                )
                or 0
            )
        else:
            year = 0
            iteration = 0
        seed = (int(base_seed) + year * 1009 + iteration * 9176 + offset) % (2**32)
        return np.random.default_rng(seed)

    def _mark_sampled_reassignments(
        target_col: str,
        eligible_mask: pd.Series,
        share: float,
        rng: np.random.Generator,
    ) -> None:
        clipped_share = min(max(float(share), 0.0), 1.0)
        if clipped_share <= 0.0:
            return
        eligible_ids = persons.index[eligible_mask]
        sample_size = int(round(len(eligible_ids) * clipped_share))
        sample_size = min(sample_size, len(eligible_ids))
        if sample_size <= 0:
            return
        sampled_ids = rng.choice(
            eligible_ids.to_numpy(), size=sample_size, replace=False
        )
        persons.loc[sampled_ids, target_col] = True

    valid_asim_zone_ids = pd.Index(
        pd.to_numeric(blocks[asim_zone_id_col], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
    )

    def _invalid_location_mask(location_ids: pd.Series) -> pd.Series:
        numeric_location_ids = pd.to_numeric(location_ids, errors="coerce")
        return (
            numeric_location_ids.isna()
            | (numeric_location_ids <= 0)
            | ~numeric_location_ids.isin(valid_asim_zone_ids)
        )

    workplace_share = get_setting(
        settings, "activitysim.workplace_reassignment_share", 0.0
    )
    school_share = get_setting(settings, "activitysim.school_reassignment_share", 0.0)

    if "workplace_zone_id" in persons.columns:
        workplace_location_invalid = _invalid_location_mask(
            persons["workplace_zone_id"]
        )
        invalid_work_mask = (persons["worker"] == 1) & workplace_location_invalid
        valid_work_mask = (persons["worker"] == 1) & ~workplace_location_invalid
        persons.loc[invalid_work_mask, "needs_workplace_reassignment"] = True
        _mark_sampled_reassignments(
            "needs_workplace_reassignment",
            valid_work_mask,
            workplace_share,
            _rng_for(11),
        )
        logger.info(
            "Marked %s workers with invalid workplaces and %s valid workers for reassignment",
            int(invalid_work_mask.sum()),
            int((persons.loc[valid_work_mask, "needs_workplace_reassignment"]).sum()),
        )

    if "school_zone_id" in persons.columns:
        # Align reassignment eligibility with ActivitySim's effective student
        # semantics, which are derived from pstudent/is_student rather than the
        # raw upstream student flag alone.
        effective_student_mask = persons["pstudent"].isin([1, 2])
        school_location_invalid = _invalid_location_mask(persons["school_zone_id"])
        invalid_school_mask = effective_student_mask & school_location_invalid
        valid_school_mask = effective_student_mask & ~school_location_invalid
        persons.loc[invalid_school_mask, "needs_school_reassignment"] = True
        _mark_sampled_reassignments(
            "needs_school_reassignment",
            valid_school_mask,
            school_share,
            _rng_for(23),
        )
        logger.info(
            "Marked %s students with invalid schools and %s valid students for reassignment",
            int(invalid_school_mask.sum()),
            int((persons.loc[valid_school_mask, "needs_school_reassignment"]).sum()),
        )

    return persons


def _update_households_table(
    households: pd.DataFrame, blocks: pd.DataFrame, asim_zone_id_col: str = "TAZ"
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Updates household attributes and assigns zones for ActivitySim processing.

    This function assigns ActivitySim zone IDs to households based on their
    `block_id` and the provided `blocks` DataFrame. It filters out households
    that cannot be assigned a valid zone, creates new column variables like
    `HHT` (household type), and ensures 'cars' is an integer type.

    Args:
        households (pd.DataFrame): DataFrame containing household records.
        blocks (pd.DataFrame): DataFrame containing block/zone information,
            including the `asim_zone_id_col`.
        asim_zone_id_col (str): Column name for the ActivitySim zone ID
            (e.g., 'TAZ'). Defaults to 'TAZ'.

    Returns:
        Tuple[pd.DataFrame, pd.Index]: A tuple containing:
            - pd.DataFrame: The updated and cleaned households DataFrame,
              with `household_id` set as the index.
            - pd.Index: An Index of household IDs that were dropped due to
              not having a valid TAZ.
    """
    # assign zones
    households.index = households.index.astype(int)
    households[asim_zone_id_col] = (
        blocks[asim_zone_id_col].reindex(households["block_id"]).values
    )
    hh_null_taz = (
        ~(households[asim_zone_id_col].astype(float).astype("Int64") > 0)
    ).fillna(True)

    households[asim_zone_id_col] = households[asim_zone_id_col].astype(str)
    logger.info("Dropping {0} households without TAZs".format(hh_null_taz.sum()))
    hh_null_taz_id = households.index[hh_null_taz]

    # CHANGE: Make explicit copy when filtering
    households = households[~hh_null_taz].copy()

    # create new column variables
    s = households.persons
    households.loc[:, "HHT"] = s.where(s == 1, 4)
    households["cars"] = households["cars"].astype(int)

    # clean up dataframe structure
    # TODO: move this to annotate_households.yaml in asim settings
    #     hh_names_dict = {
    #         'persons': 'PERSONS',
    #         'cars': 'VEHICL'}
    #     households = households.rename(columns=hh_names_dict)
    if "household_id" in households.columns:
        households.set_index("household_id", inplace=True)
    else:
        households.index.name = "household_id"

    return households, hh_null_taz_id


def _update_jobs_table(
    jobs: pd.DataFrame,
    blocks: pd.DataFrame,
    settings: PilatesConfig,
    local_crs: str,
    asim_zone_id_col: str = "TAZ",
    workspace: Optional["Workspace"] = None,
) -> Tuple[int, pd.DataFrame]:
    """
    Updates the jobs table by assigning ActivitySim zone IDs and reassigning
    jobs from blocks with no land area.

    This function ensures that all jobs are assigned to a valid ActivitySim
    zone. It also identifies jobs located in blocks with zero land area
    (which can cause issues with density calculations) and reassigns them
    to the nearest valid block with land area.

    Args:
        jobs (pd.DataFrame): DataFrame containing job records.
        blocks (pd.DataFrame): DataFrame containing block information,
            including 'block_id' and 'square_meters_land'.
        settings (PilatesConfig): The current PILATES settings object.
        local_crs (str): The local coordinate reference system string (e.g., "EPSG:3857").
        asim_zone_id_col (str): Column name for the ActivitySim zone ID
            (e.g., 'TAZ'). Defaults to 'TAZ'.
        workspace (Optional[Workspace]): The current workspace object.
            Required if `get_block_geoms` needs to be called.

    Returns:
        Tuple[int, pd.DataFrame]: A tuple containing:
            - int: The number of jobs that were reassigned.
            - pd.DataFrame: The updated jobs DataFrame.
    """
    # assign zones
    jobs[asim_zone_id_col] = blocks[asim_zone_id_col].reindex(jobs["block_id"]).values

    jobs[asim_zone_id_col] = jobs[asim_zone_id_col].astype(str)

    # make sure jobs are only assigned to blocks with land area > 0
    # so that employment density distributions don't contain Inf/NaN
    blocks = blocks[["square_meters_land"]]
    jobs["square_meters_land"] = blocks.reindex(jobs["block_id"])[
        "square_meters_land"
    ].values
    jobs_w_no_land = jobs[jobs["square_meters_land"] == 0]
    blocks_to_reassign = jobs_w_no_land["block_id"].unique()
    num_reassigned = len(blocks_to_reassign)

    if num_reassigned > 0:
        logger.info("Reassigning jobs out of blocks with no land area!")
        blocks_gdf = get_block_geoms(settings, workspace)
        blocks_gdf.set_index("GEOID", inplace=True)
        blocks_gdf["square_meters_land"] = blocks["square_meters_land"].reindex(
            blocks_gdf.index
        )
        blocks_gdf = blocks_gdf.to_crs(local_crs)

        for block_id in blocks_to_reassign:
            candidate_mask = (blocks_gdf.index.values != block_id) & (
                blocks_gdf["square_meters_land"] > 0
            )
            new_block_id = (
                blocks_gdf[candidate_mask]
                .distance(blocks_gdf.loc[block_id, "geometry"])
                .idxmin()
            )

            jobs.loc[jobs["block_id"] == block_id, "block_id"] = new_block_id

    else:
        logger.info("No block IDs to reassign in the jobs table!")

    return num_reassigned, jobs


def _validate_household_person_consistency(
    households: pd.DataFrame,
    persons: pd.DataFrame,
) -> None:
    """
    Ensure ActivitySim household/person inputs satisfy the core membership invariant.

    Every retained household must have at least one retained person, and every
    retained person must point at a retained household.
    """
    if "household_id" not in persons.columns:
        raise ValueError(
            "ActivitySim preprocess produced persons data without a 'household_id' column."
        )

    household_ids = pd.Index(households.index)
    person_household_ids = pd.Index(persons["household_id"]).astype(household_ids.dtype)

    households_with_persons = pd.Index(person_household_ids.unique())
    households_without_persons = household_ids.difference(households_with_persons)
    orphan_person_refs = households_with_persons.difference(household_ids)

    if len(households_without_persons) or len(orphan_person_refs):
        missing_sample = [str(v) for v in households_without_persons[:10]]
        orphan_sample = [str(v) for v in orphan_person_refs[:10]]
        raise ValueError(
            "ActivitySim preprocess produced inconsistent household/person inputs: "
            f"households_without_persons={len(households_without_persons)} "
            f"orphan_person_household_refs={len(orphan_person_refs)} "
            f"households_sample={missing_sample} "
            f"orphan_sample={orphan_sample}"
        )


def _update_blocks_table(
    settings: PilatesConfig,
    year: int,
    blocks: pd.DataFrame,
    households: pd.DataFrame,
    jobs: pd.DataFrame,
    zone_id_col: str,
    workspace: "Workspace",
) -> Tuple[bool, pd.DataFrame]:
    """
    Updates the blocks table with aggregated population, employment, and acreage
    information, and ensures correct zone ID mapping.

    This function calculates total employment (`TOTEMP`), total population (`TOTPOP`),
    and total acreage (`TOTACRE`) for each block based on the provided households
    and jobs data. It also ensures that the blocks table has the correct zone ID
    column (`zone_id_col`) mapped according to the configured zone type.

    Args:
        settings (PilatesConfig): The current PILATES settings object.
        year (int): The simulation year.
        blocks (pd.DataFrame): DataFrame containing block records.
        households (pd.DataFrame): DataFrame containing household records.
        jobs (pd.DataFrame): DataFrame containing job records.
        zone_id_col (str): The name of the column to use for zone IDs in the
            blocks table (e.g., 'TAZ_zone_id', 'block_group_zone_id').
        workspace (Workspace): The current workspace object.

    Returns:
        Tuple[bool, pd.DataFrame]: A tuple containing:
            - bool: `geoid_to_zone_mapping_updated`, True if the zone ID mapping
              was updated in this call, False otherwise.
            - pd.DataFrame: The updated blocks DataFrame.
    """
    blocks["TOTEMP"] = (
        jobs[["block_id", "sector_id"]]
        .groupby("block_id")["sector_id"]
        .count()
        .reindex(blocks.index)
        .fillna(0)
    )

    blocks["TOTPOP"] = (
        households[["block_id", "persons"]]
        .groupby("block_id")["persons"]
        .sum()
        .reindex(blocks.index)
        .fillna(0)
    )

    blocks["TOTACRE"] = blocks["square_meters_land"] / 4046.86

    # update blocks (should only have to be run if asim is loading
    # raw urbansim data that has yet to be touched by pilates)
    geoid_to_zone_mapping_updated = True

    zone_type = get_setting(settings, "shared.geography.zones.zone_type")
    zone_id_col = "{}_zone_id".format(zone_type)

    if zone_id_col not in blocks.columns:
        from pilates.utils.zone_utils import get_block_to_zone_mapping

        mapping = get_block_to_zone_mapping(settings, year, workspace)

        if zone_type == "block":
            logger.info("Mapping block IDs")
            blocks[zone_id_col] = blocks.index.astype(str).replace(mapping)

        elif zone_type == "block_group":
            logger.info("Mapping blocks to block group IDS")
            blocks[zone_id_col] = blocks.block_group_id.astype(str).replace(mapping)

        elif zone_type == "taz":
            logger.info("Mapping block IDs to TAZ")
            blocks[zone_id_col] = blocks.index.astype(str)
            blocks[zone_id_col] = blocks[zone_id_col].replace(mapping)

        geoid_to_zone_mapping_updated = True

    else:
        logger.info(
            "Blocks table already has zone IDs. Make sure skim zones haven't changed."
        )

    blocks[zone_id_col] = blocks[zone_id_col].astype(str)

    return geoid_to_zone_mapping_updated, blocks


def _create_land_use_table(
    settings: PilatesConfig,
    zones: pd.DataFrame,
    households: pd.DataFrame,
    persons: pd.DataFrame,
    jobs: pd.DataFrame,
    blocks: pd.DataFrame,
    asim_zone_id_col: str = "TAZ",
    workspace: Optional["Workspace"] = None,
) -> pd.DataFrame:
    """
    Creates the ActivitySim land use table by aggregating data from various
    sources (zones, households, persons, jobs, blocks, schools, colleges).

    This function consolidates demographic, employment, and enrollment data
    at the zone level, calculates various density metrics, and derives
    parking cost and area type classifications. The resulting DataFrame
    is suitable for use as the `land_use` input table in ActivitySim.

    Args:
        settings (PilatesConfig): The current PILATES settings object.
        zones (pd.DataFrame): A DataFrame containing base zone information.
            Expected to have 'TAZ' as its index.
        households (pd.DataFrame): A DataFrame containing household records.
        persons (pd.DataFrame): A DataFrame containing person records.
        jobs (pd.DataFrame): A DataFrame containing job records.
        blocks (pd.DataFrame): A DataFrame containing block-level information.
        asim_zone_id_col (str): The name of the column representing the
            ActivitySim zone ID (e.g., 'TAZ'). Defaults to 'TAZ'.

    Returns:
        pd.DataFrame: The comprehensive ActivitySim land use table.
    """
    logger.info("Creating land use table.")
    zone_type = get_setting(settings, "shared.geography.zones.zone_type")

    # DIAGNOSTIC LOGGING
    logger.info("=== DIAGNOSTIC INFO FOR LAND USE TABLE ===")
    logger.info(
        f"zones index: name={zones.index.name}, dtype={zones.index.dtype}, len={len(zones)}"
    )
    logger.info(f"zones index sample (first 10): {zones.index[:10].tolist()}")
    logger.info(
        f"persons[{asim_zone_id_col}]: dtype={persons[asim_zone_id_col].dtype if asim_zone_id_col in persons.columns else 'MISSING'}, nunique={persons[asim_zone_id_col].nunique() if asim_zone_id_col in persons.columns else 'N/A'}"
    )
    logger.info(
        f"persons[{asim_zone_id_col}] sample: {persons[asim_zone_id_col].unique()[:10].tolist() if asim_zone_id_col in persons.columns else 'N/A'}"
    )
    logger.info(
        f"households[{asim_zone_id_col}]: dtype={households[asim_zone_id_col].dtype if asim_zone_id_col in households.columns else 'MISSING'}, nunique={households[asim_zone_id_col].nunique() if asim_zone_id_col in households.columns else 'N/A'}"
    )
    logger.info(
        f"households[{asim_zone_id_col}] sample: {households[asim_zone_id_col].unique()[:10].tolist() if asim_zone_id_col in households.columns else 'N/A'}"
    )
    logger.info(
        f"jobs[{asim_zone_id_col}]: dtype={jobs[asim_zone_id_col].dtype if asim_zone_id_col in jobs.columns else 'MISSING'}, nunique={jobs[asim_zone_id_col].nunique() if asim_zone_id_col in jobs.columns else 'N/A'}"
    )
    logger.info(
        f"jobs[{asim_zone_id_col}] sample: {jobs[asim_zone_id_col].unique()[:10].tolist() if asim_zone_id_col in jobs.columns else 'N/A'}"
    )
    logger.info("==========================================")

    schools = enrollment_tables(
        settings,
        zones,
        enrollment_type="schools",
        asim_zone_id_col=asim_zone_id_col,
        workspace=workspace,
    )
    colleges = enrollment_tables(
        settings,
        zones,
        enrollment_type="colleges",
        asim_zone_id_col=asim_zone_id_col,
        workspace=workspace,
    )
    assert zones.index.name == "TAZ"
    assert zones.index.inferred_type == "string", "zone_id dtype should be str"
    for table in [households, persons, jobs, blocks, schools, colleges]:
        assert pd.api.types.is_string_dtype(table[asim_zone_id_col]), (
            "zone_id dtype in should be str"
        )

    # create new column variables
    logger.info("Creating new columns in the land use table.")
    if zone_type != "taz":
        if "STATE" in zones.columns:
            zones.loc[:, "STATE"] = zones["STATE"].astype(str)
        else:
            zones.loc[:, "STATE"] = get_setting(settings, "shared.geography.FIPS")[
                "state"
            ]
        try:
            zones.loc[:, "COUNTY"] = zones["COUNTY"].astype(str)
        except Exception:
            print("Skipping COUNTY")
        try:
            zones.loc[:, "TRACT"] = zones["TRACT"].astype(str)
        except Exception:
            print("Skipping TRACT")
        try:
            zones.loc[:, "BLKGRP"] = zones["BLKGRP"].astype(str)
        except Exception:
            print("Skipping BLKGRP")

    # --- Consolidated Persons Aggregation ---
    logger.info("Aggregating persons data.")
    persons_agg = (
        persons.assign(
            AGE0004=persons["age"].between(0, 4),
            AGE0519=persons["age"].between(5, 19),
            AGE2044=persons["age"].between(20, 44),
            AGE4564=persons["age"].between(45, 64),
            AGE64P=persons["age"] >= 65,
            AGE62P=persons["age"] >= 62,
        )
        .groupby(asim_zone_id_col)[
            ["AGE0004", "AGE0519", "AGE2044", "AGE4564", "AGE64P", "AGE62P"]
        ]
        .sum()
        .fillna(0)
    )
    persons_agg["TOTPOP"] = persons.groupby(asim_zone_id_col).size()

    # --- Consolidated Households Aggregation ---
    logger.info("Aggregating households data.")
    households_agg = (
        households.assign(
            HHINCQ1=(households["income"] < 30000) | (households["income"].isna()),
            HHINCQ2=households["income"].between(30000, 59999),
            HHINCQ3=households["income"].between(60000, 99999),
            HHINCQ4=households["income"] >= 100000,
        )
        .groupby(asim_zone_id_col)[
            ["HHINCQ1", "HHINCQ2", "HHINCQ3", "HHINCQ4", "workers"]
        ]
        .sum()
        .fillna(0)
    )
    households_agg["TOTHH"] = households.groupby(asim_zone_id_col).size()
    households_agg.rename(columns={"workers": "EMPRES"}, inplace=True)

    # --- Consolidated Jobs Aggregation ---
    logger.info("Aggregating jobs data.")
    jobs_agg = (
        jobs.assign(
            RETEMPN=jobs["sector_id"].isin(["44-45"]),
            FPSEMPN=jobs["sector_id"].isin(["52", "54"]),
            HEREMPN=jobs["sector_id"].isin(["61", "62", "71"]),
            AGREMPN=jobs["sector_id"].isin(["11"]),
            MWTEMPN=jobs["sector_id"].isin(["42", "31-33", "32", "48-49"]),
        )
        .groupby(asim_zone_id_col)[
            ["RETEMPN", "FPSEMPN", "HEREMPN", "AGREMPN", "MWTEMPN"]
        ]
        .sum()
        .fillna(0)
    )
    jobs_agg["TOTEMP"] = jobs.groupby(asim_zone_id_col).size().fillna(0)

    # Calculate OTHEMPN from the aggregated sums
    sector_columns = ["RETEMPN", "FPSEMPN", "HEREMPN", "AGREMPN", "MWTEMPN"]
    jobs_agg["OTHEMPN"] = (
        jobs_agg["TOTEMP"] - jobs_agg[sector_columns].sum(axis=1)
    ).fillna(0)

    # --- DIAGNOSTIC: Check aggregated data before join ---
    logger.info("=== PRE-JOIN DIAGNOSTICS ===")
    logger.info(
        f"persons_agg index: dtype={persons_agg.index.dtype}, len={len(persons_agg)}, sample={persons_agg.index[:5].tolist()}"
    )
    logger.info(
        f"households_agg index: dtype={households_agg.index.dtype}, len={len(households_agg)}, sample={households_agg.index[:5].tolist()}"
    )
    logger.info(
        f"jobs_agg index: dtype={jobs_agg.index.dtype}, len={len(jobs_agg)}, sample={jobs_agg.index[:5].tolist()}"
    )
    logger.info(
        f"zones index: dtype={zones.index.dtype}, len={len(zones)}, sample={zones.index[:5].tolist()}"
    )

    # Check overlap
    zones_ids = set(zones.index.astype(str))
    persons_ids = set(persons_agg.index.astype(str))
    # households_ids = set(households_agg.index.astype(str)) # Used only for diagnostic logging
    # jobs_ids = set(jobs_agg.index.astype(str)) # Used only for diagnostic logging

    logger.info(
        f"Zone IDs in zones but not in persons_agg: {len(zones_ids - persons_ids)}"
    )
    logger.info(
        f"Zone IDs in persons_agg but not in zones: {len(persons_ids - zones_ids)}"
    )
    if persons_ids - zones_ids:
        logger.info(f"  Examples: {list(persons_ids - zones_ids)[:10]}")
    logger.info("============================")

    # --- Join all aggregated data to the zones table ---
    logger.info("Joining aggregated data to zones.")
    zones = zones.join([persons_agg, households_agg, jobs_agg])

    # --- DIAGNOSTIC: Check result after join ---
    logger.info("=== POST-JOIN DIAGNOSTICS ===")
    logger.info(f"zones.TOTPOP.sum() = {zones.TOTPOP.sum()}")
    logger.info(f"zones.TOTHH.sum() = {zones.TOTHH.sum()}")
    logger.info(f"zones.TOTEMP.sum() = {zones.TOTEMP.sum()}")
    logger.info(f"Number of zones with TOTPOP > 0: {(zones.TOTPOP > 0).sum()}")
    logger.info("=============================")

    zones.loc[:, "SHPOP62P"] = (
        (zones.AGE62P / zones.TOTPOP).reindex(zones.index).fillna(0)
    )

    zones.loc[:, "TOTACRE"] = (
        blocks[["TOTACRE", asim_zone_id_col]]
        .groupby(asim_zone_id_col)["TOTACRE"]
        .sum()
        .reindex(zones.index)
        .fillna(0)
    )
    zones.loc[:, "HSENROLL"] = (
        schools[["enrollment", asim_zone_id_col]]
        .groupby(asim_zone_id_col)["enrollment"]
        .sum()
        .reindex(zones.index)
        .fillna(0)
    )
    zones.loc[:, "TOPOLOGY"] = 1  # FIXME
    zones.loc[:, "employment_density"] = (zones.TOTEMP / zones.TOTACRE).fillna(0.0)
    zones.loc[:, "pop_density"] = (zones.TOTPOP / zones.TOTACRE).fillna(0.0)
    zones.loc[:, "hh_density"] = (zones.TOTHH / zones.TOTACRE).fillna(0.0)
    zones.loc[:, "hq1_density"] = (zones.HHINCQ1 / zones.TOTACRE).fillna(0.0)
    zones.loc[:, "PRKCST"] = _get_park_cost(
        zones,
        [-1.92168743, 4.89511403, 4.2772001, 0.65784643],
        ["pop_density", "hh_density", "hq1_density", "employment_density"],
        ["employment_density", "pop_density", "hh_density", "hq1_density"],
    )
    zones.loc[:, "OPRKCST"] = _get_park_cost(
        zones,
        [-6.17833544, 17.55155703, 2.0786466],
        ["pop_density", "hh_density", "employment_density"],
        ["employment_density", "pop_density", "hh_density"],
    )
    zones.loc[:, "COLLFTE"] = (
        colleges[[asim_zone_id_col, "full_time_enrollment"]]
        .groupby(asim_zone_id_col)["full_time_enrollment"]
        .sum()
        .reindex(zones.index)
        .fillna(0)
    )
    zones.loc[:, "COLLPTE"] = (
        colleges[[asim_zone_id_col, "part_time_enrollment"]]
        .groupby(asim_zone_id_col)["part_time_enrollment"]
        .sum()
        .reindex(zones.index)
        .fillna(0)
    )
    zones.loc[:, "TERMINAL"] = 0
    zones.loc[:, "area_type_metric"] = _compute_area_type_metric(zones)
    zones.loc[:, "area_type"] = _compute_area_type(zones)
    zones.loc[:, "TERMINAL"] = 0  # FIXME
    zones.loc[:, "COUNTY"] = 1  # FIXME

    for col in zones.columns:
        try:
            zones[col] = zones[col].fillna(0.0)
        except Exception as e:
            logger.info(f"Generated exception when trying to fillna in zones: {e}")

    _log_land_use_table_schema(zones)
    coerced_columns = _coerce_integer_like_columns(zones)
    if coerced_columns:
        logger.info(
            "Coerced integer-like land use columns to int64 before CSV write: %s",
            ", ".join(coerced_columns),
        )

    return zones


def create_asim_data_from_h5(
    settings: PilatesConfig,
    state: "StepScope",
    workspace: "Workspace",
    usim_store_path: str,
    resolved_h5_table_paths: Optional[Dict[str, str]] = None,
) -> List[FileRecord]:
    """
    Create ActivitySim input data from UrbanSim H5 outputs.

    This function reads household, person, job, and block data from UrbanSim's
    H5 output files, processes them to be compatible with ActivitySim's input
    requirements, and then generates the necessary CSV files (households.csv,
    persons.csv, land_use.csv). All generated files are tracked for provenance.

    Args:
        settings (PilatesConfig): PILATES settings dictionary.
        state (WorkflowState): Workflow state.
        workspace (Workspace): Workspace instance.
    Returns:
        List[FileRecord]: List of FileRecord objects for the created CSV files.
    """
    """
    Create ActivitySim input data from UrbanSim H5 outputs.

    Args:
        settings: PILATES settings dictionary
        state: Workflow state
        workspace: Workspace instance
    Returns:
        List of FileRecord objects for the created CSV files
    """
    logger.info("Creating ActivitySim input data from UrbanSim H5")

    output_dir = workspace.get_asim_mutable_data_dir()
    os.makedirs(output_dir, exist_ok=True)
    output_records = []

    # Load canonical zones using the workspace-aware function
    zones = load_canonical_zones(settings, workspace)
    asim_zone_id_col = "TAZ"

    # Get block to zone mapping
    from pilates.utils.zone_utils import get_block_to_zone_mapping

    block_to_zone_map = get_block_to_zone_mapping(settings, state.year, workspace)

    # Load UrbanSim data
    # usim_data_path = get_merged_usim_input_datastore_path( # This variable is not used after assignment.
    #     settings, workspace.get_usim_mutable_data_dir()
    # )
    # usim_data_in from UrbanSim is loaded directly from H5 in this path.
    #     "activitysim_preprocessor",
    #     usim_data_path,
    #     short_name="usim_datastore_h5",
    #     description="UrbanSim H5 data",
    #     model_run_id=model_run_hash,
    # )

    logger.info(
        "ActivitySim preprocess using bound UrbanSim datastore artifact: %s",
        usim_store_path,
    )

    def _requires_exact_population_year() -> bool:
        land_use_enabled = get_setting(settings, "run.models.land_use") is not None
        is_start_year = getattr(state, "is_start_year", None)
        if not land_use_enabled or not callable(is_start_year):
            return False
        try:
            return not bool(is_start_year())
        except Exception:
            return False

    target_year = getattr(state, "forecast_year", None)
    if target_year is None:
        target_year = getattr(state, "year", None)
    resolved_table_keys = reconcile_usim_population_table_paths(
        h5_path=usim_store_path,
        year=target_year,
        require_exact_year=_requires_exact_population_year(),
        provided_paths=(
            None
            if resolved_h5_table_paths is None
            else {
                USIM_POPULATION_HOUSEHOLDS_TABLE: resolved_h5_table_paths.get(
                    "households"
                ),
                USIM_POPULATION_PERSONS_TABLE: resolved_h5_table_paths.get("persons"),
                USIM_POPULATION_JOBS_TABLE: resolved_h5_table_paths.get("jobs"),
                USIM_POPULATION_BLOCKS_TABLE: resolved_h5_table_paths.get("blocks"),
            }
        ),
    )
    resolved_h5_table_paths = {
        "households": resolved_table_keys[USIM_POPULATION_HOUSEHOLDS_TABLE],
        "persons": resolved_table_keys[USIM_POPULATION_PERSONS_TABLE],
        "jobs": resolved_table_keys[USIM_POPULATION_JOBS_TABLE],
        "blocks": resolved_table_keys[USIM_POPULATION_BLOCKS_TABLE],
    }
    logger.info(
        "ActivitySim preprocess UrbanSim tables: households=%s persons=%s jobs=%s blocks=%s",
        resolved_h5_table_paths.get("households"),
        resolved_h5_table_paths.get("persons"),
        resolved_h5_table_paths.get("jobs"),
        resolved_h5_table_paths.get("blocks"),
    )
    store = pd.HDFStore(usim_store_path, mode="r")
    try:
        households = store[resolved_h5_table_paths["households"]]
        persons = store[resolved_h5_table_paths["persons"]]
        jobs = store[resolved_h5_table_paths["jobs"]]
        blocks = store[resolved_h5_table_paths["blocks"]]
    finally:
        store.close()
    _log_activitysim_usim_input_tables(
        h5_path=usim_store_path,
        resolved_table_paths=resolved_h5_table_paths,
        start_year=getattr(state, "start_year", None),
    )

    # Add zone id to blocks table
    blocks[asim_zone_id_col] = blocks.index.map(block_to_zone_map)

    # Update tables
    households, unassigned_households = _update_households_table(
        households, blocks, asim_zone_id_col
    )
    persons = _update_persons_table(
        persons,
        households,
        unassigned_households,
        blocks,
        asim_zone_id_col,
        settings=settings,
        state=state,
    )
    num_reassigned_jobs, jobs = _update_jobs_table(
        jobs,
        blocks,
        settings,
        settings.shared.geography.local_crs,
        asim_zone_id_col,
        workspace,
    )
    geoid_to_zone_mapping_updated, blocks = _update_blocks_table(
        settings, state.year, blocks, households, jobs, asim_zone_id_col, workspace
    )

    _validate_household_person_consistency(households, persons)

    # Create land use table
    land_use = _create_land_use_table(
        settings,
        zones,
        households,
        persons,
        jobs,
        blocks,
        asim_zone_id_col,
        workspace=workspace,
    )

    # Write to CSV and record provenance
    for df, name in [
        (households, "households"),
        (persons, "persons"),
        (land_use, "land_use"),
    ]:
        output_csv_path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(output_csv_path, index=True)
        output_records.append(
            FileRecord(
                file_path=output_csv_path,
                short_name=f"{name}_asim_in",
                description=f"ActivitySim {name} input from UrbanSim H5",
            )
        )

    return output_records


def _load_usim_h5_tables(
    settings: PilatesConfig,
    state: "StepScope",
    usim_store_path: str,
    table_names: Tuple[str, ...],
    resolved_h5_table_paths: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load requested UrbanSim population tables from ``usim_store_path``."""
    land_use_enabled = get_setting(settings, "run.models.land_use") is not None
    require_exact_year = bool(
        land_use_enabled and isinstance(state, StepScope) and not state.is_start_year()
    )
    target_year = (
        state.forecast_year
        if isinstance(state, StepScope)
        else (state.year if state is not None else None)
    )
    resolved_table_keys = reconcile_usim_population_table_paths(
        h5_path=usim_store_path,
        year=target_year,
        require_exact_year=require_exact_year,
        provided_paths=(
            None
            if resolved_h5_table_paths is None
            else {
                USIM_POPULATION_HOUSEHOLDS_TABLE: resolved_h5_table_paths.get(
                    "households"
                ),
                USIM_POPULATION_PERSONS_TABLE: resolved_h5_table_paths.get("persons"),
                USIM_POPULATION_JOBS_TABLE: resolved_h5_table_paths.get("jobs"),
                USIM_POPULATION_BLOCKS_TABLE: resolved_h5_table_paths.get("blocks"),
            }
        ),
    )
    table_key_map = {
        "households": resolved_table_keys[USIM_POPULATION_HOUSEHOLDS_TABLE],
        "persons": resolved_table_keys[USIM_POPULATION_PERSONS_TABLE],
        "jobs": resolved_table_keys[USIM_POPULATION_JOBS_TABLE],
        "blocks": resolved_table_keys[USIM_POPULATION_BLOCKS_TABLE],
    }
    selected_paths = {name: table_key_map[name] for name in table_names}
    logger.info(
        "ActivitySim loading UrbanSim tables (%s) from %s",
        ", ".join(f"{k}={v}" for k, v in selected_paths.items()),
        usim_store_path,
    )
    loaded: Dict[str, pd.DataFrame] = {}
    store = pd.HDFStore(usim_store_path, mode="r")
    try:
        for name, h5_key in selected_paths.items():
            loaded[name] = store[h5_key]
    finally:
        store.close()
    _log_activitysim_usim_input_tables(
        h5_path=usim_store_path,
        resolved_table_paths=selected_paths,
        start_year=state.start_year if isinstance(state, StepScope) else None,
    )
    return loaded


def align_asim_zones(
    settings: PilatesConfig,
    state: "StepScope",
    workspace: "Workspace",
    usim_store_path: str,
    *,
    resolved_h5_table_paths: Optional[Dict[str, str]] = None,
    prepare_omx_skims: bool = True,
    final_skims_omx: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Run once-per-forecast-year zone alignment, job reassignment, land-use aggregation,
    and optional bootstrap OMX skim staging."""
    output_dir = Path(workspace.get_asim_mutable_data_dir())
    output_dir.mkdir(parents=True, exist_ok=True)

    zones = load_canonical_zones(settings, workspace)
    asim_zone_id_col = "TAZ"
    from pilates.utils.zone_utils import get_block_to_zone_mapping

    block_to_zone_map = get_block_to_zone_mapping(settings, state.year, workspace)
    tables = _load_usim_h5_tables(
        settings,
        state,
        usim_store_path,
        ("households", "persons", "jobs", "blocks"),
        resolved_h5_table_paths=resolved_h5_table_paths,
    )
    households = tables["households"]
    persons = tables["persons"]
    jobs = tables["jobs"]
    blocks = tables["blocks"]

    blocks[asim_zone_id_col] = blocks.index.map(block_to_zone_map)
    households, unassigned_households = _update_households_table(
        households, blocks, asim_zone_id_col
    )
    persons = _update_persons_table(
        persons,
        households,
        unassigned_households,
        blocks,
        asim_zone_id_col,
        settings=settings,
        state=state,
    )
    _, jobs = _update_jobs_table(
        jobs,
        blocks,
        settings,
        settings.shared.geography.local_crs,
        asim_zone_id_col,
        workspace,
    )
    _, blocks = _update_blocks_table(
        settings, state.year, blocks, households, jobs, asim_zone_id_col, workspace
    )
    land_use = _create_land_use_table(
        settings,
        zones,
        households,
        persons,
        jobs,
        blocks,
        asim_zone_id_col,
        workspace=workspace,
    )

    land_use_csv = output_dir / "land_use.csv"
    land_use.to_csv(land_use_csv, index=True)

    mapped_jobs_path = output_dir / "mapped_jobs.parquet"
    jobs.to_parquet(mapped_jobs_path, index=True)

    mapped_blocks_path = output_dir / "mapped_blocks.parquet"
    blocks.to_parquet(mapped_blocks_path, index=True)

    outputs: Dict[str, Path] = {
        "land_use_csv": land_use_csv,
        "mapped_jobs": mapped_jobs_path,
        "mapped_blocks": mapped_blocks_path,
    }

    if prepare_omx_skims:
        skims_fname = get_setting(settings, "beam.omx_skims_name", "skims.omx")
        if final_skims_omx is not None:
            path_to_beam_skims = str(final_skims_omx)
        else:
            path_to_beam_skims = os.path.join(
                workspace.get_beam_exchange_dir(), skims_fname
            )
        if not os.path.exists(path_to_beam_skims):
            from pilates.activitysim.admission import (
                ActivitySimInputAdmissionError,
                has_initial_skims_admission_policy,
            )

            if has_initial_skims_admission_policy(settings):
                policy = settings.activitysim.admission.initial_skims
                if policy is not None and policy.mode == "strict":
                    raise ActivitySimInputAdmissionError(
                        "ActivitySim initial skims admission policy is strict, "
                        "but no staged skims exist in workspace and silent fallback "
                        "to production skims is prohibited: "
                        f"{path_to_beam_skims}"
                    )
            try:
                from pilates.beam.preprocessor import BeamPreprocessor

                beam_production_path = BeamPreprocessor._find_beam_production_path(
                    settings, settings.run.region
                )
            except Exception:
                beam_production_path = os.path.abspath(
                    os.path.join(
                        find_project_root(),
                        "pilates",
                        "beam",
                        "production",
                        settings.run.region,
                    )
                )
            os.makedirs(os.path.dirname(path_to_beam_skims), exist_ok=True)
            shutil.copyfile(
                os.path.join(beam_production_path, skims_fname),
                path_to_beam_skims,
            )
        skims_loc = output_dir / "skims.omx"
        if _should_refresh_skims_copy(path_to_beam_skims, str(skims_loc)):
            shutil.copyfile(path_to_beam_skims, skims_loc)
        else:
            skims_loc.touch()
        outputs["skims_omx_in"] = skims_loc

    return outputs


def stage_asim_population(
    settings: PilatesConfig,
    state: "StepScope",
    workspace: "Workspace",
    usim_store_path: str,
    mapped_blocks_path: Union[str, Path],
    *,
    resolved_h5_table_paths: Optional[Dict[str, str]] = None,
) -> Dict[str, Path]:
    """Stage per-iteration ActivitySim ``households.csv`` and ``persons.csv``
    from the latest UrbanSim H5 population and pre-aligned ``mapped_blocks``."""
    output_dir = Path(workspace.get_asim_mutable_data_dir())
    output_dir.mkdir(parents=True, exist_ok=True)
    asim_zone_id_col = "TAZ"

    blocks_path = Path(mapped_blocks_path)
    if blocks_path.suffix.lower() == ".parquet":
        blocks = pd.read_parquet(blocks_path)
    else:
        blocks = pd.read_csv(blocks_path, index_col=0)

    tables = _load_usim_h5_tables(
        settings,
        state,
        usim_store_path,
        ("households", "persons"),
        resolved_h5_table_paths=resolved_h5_table_paths,
    )
    households = tables["households"]
    persons = tables["persons"]

    households, unassigned_households = _update_households_table(
        households, blocks, asim_zone_id_col
    )
    persons = _update_persons_table(
        persons,
        households,
        unassigned_households,
        blocks,
        asim_zone_id_col,
        settings=settings,
        state=state,
    )
    _validate_household_person_consistency(households, persons)

    households_csv = output_dir / "households.csv"
    persons_csv = output_dir / "persons.csv"
    households.to_csv(households_csv, index=True)
    persons.to_csv(persons_csv, index=True)

    return {
        "households_in": households_csv,
        "persons_in": persons_csv,
    }


def _activitysim_preprocess_h5_input_key(
    table_name: str,
    *,
    table_path: str,
    start_year: Optional[Union[str, int]],
) -> str:
    normalized = table_path if table_path.startswith("/") else f"/{table_path}"
    parent = normalized.rsplit("/", 1)[0].strip("/")
    if parent and start_year is not None and parent == str(start_year):
        return f"activitysim_preprocess_usim_{table_name}_table_start_year_input"
    return f"activitysim_preprocess_usim_{table_name}_table_input"


def _log_activitysim_usim_input_tables(
    *,
    h5_path: str,
    resolved_table_paths: Dict[str, str],
    start_year: Optional[Union[str, int]],
) -> None:
    for table_name, table_path in resolved_table_paths.items():
        cr.log_h5_table(
            h5_path,
            key=_activitysim_preprocess_h5_input_key(
                table_name,
                table_path=table_path,
                start_year=start_year,
            ),
            table_path=table_path,
            direction="input",
            description=(
                f"UrbanSim {table_name} table consumed by ActivitySim preprocess"
            ),
            profile_file_schema=True,
            h5_table_name=table_name,
        )
