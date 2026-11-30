import os
import logging
from pathlib import Path
from typing import Optional, Dict, TYPE_CHECKING

import pandas as pd

from pilates.generic.postprocessor import GenericPostprocessor
from pilates.urbansim.outputs import UrbanSimPostprocessOutputs, UrbanSimRunOutputs
from pilates.urbansim.vacancy import (
    clamp_residential_units_table,
    log_vacancy_sanitization_report,
    resolve_urbansim_vacancy_policy,
)
from pilates.utils.io import read_datastore
from pilates.utils.usim_h5 import get_usim_datastore_fname
from pilates.workspace import Workspace
from pilates.workflows.artifact_keys import (
    USIM_INPUT_ARCHIVE_PREFIX,
    USIM_INPUT_MERGED_PREFIX,
)

if TYPE_CHECKING:
    from pilates.workflows.state import WorkflowState

logger = logging.getLogger(__name__)


def _resolve_output_prefix(store: pd.HDFStore, forecast_year: int) -> str:
    year_str = str(forecast_year)
    if f"/{year_str}/households" in store or any(
        key.startswith(f"/{year_str}/") for key in store.keys()
    ):
        return year_str
    return ""


def create_next_iter_usim_data(
    settings,
    forecast_year,
    mutable_data_dir,
    *,
    output_store_path: Optional[str] = None,
):
    """Merge UrbanSim outputs with previous inputs to create the input for the next iteration."""
    input_datastore_name = get_usim_datastore_fname(settings, io="input")
    input_store_path = os.path.join(mutable_data_dir, input_datastore_name)
    archive_fname = f"input_data_for_{forecast_year}_outputs.h5"
    archived_input_store_path = input_store_path.replace(
        input_datastore_name, archive_fname
    )

    if not os.path.exists(input_store_path):
        raise FileNotFoundError(
            f"Input store path {input_store_path} does not exist. Cannot create next iteration data."
        )

    table_prefix_year: Optional[str] = None
    if output_store_path is None:
        opened_store, table_prefix_year = read_datastore(
            settings, forecast_year, mutable_data_dir=mutable_data_dir
        )
        try:
            output_store_path = opened_store.filename
        finally:
            opened_store.close()

    if not os.path.exists(output_store_path):
        raise FileNotFoundError(
            f"UrbanSim output store path {output_store_path} does not exist. Cannot create next iteration data."
        )

    logger.info("Merging results back into new UrbanSim input store!")
    policy, cutoff = resolve_urbansim_vacancy_policy(settings)

    same_source_as_base = os.path.abspath(output_store_path) == os.path.abspath(
        input_store_path
    )
    tmp_merged_path = os.path.join(
        mutable_data_dir,
        f".{input_datastore_name}.merge.{os.getpid()}.h5",
    )
    try:
        with pd.HDFStore(str(input_store_path), "r") as base_store, pd.HDFStore(
            str(tmp_merged_path), "w"
        ) as new_store:
            output_ctx = (
                None
                if same_source_as_base
                else pd.HDFStore(str(output_store_path), "r")
            )
            output_store = base_store if output_ctx is None else output_ctx
            try:
                if table_prefix_year is None:
                    table_prefix_year = _resolve_output_prefix(
                        output_store, forecast_year
                    )

                processed_tables = set()
                resolved_households: Optional[pd.DataFrame] = None
                pending_units: Optional[pd.DataFrame] = None

                # Copy tables from the current run's output
                for h5_key in output_store.keys():
                    table_name = h5_key.split("/")[-1]
                    if os.path.join("/", table_prefix_year, table_name) == h5_key:
                        df = output_store[h5_key]
                        if table_name == "households":
                            resolved_households = df
                            new_store[table_name] = df
                        elif table_name == "residential_units":
                            pending_units = df
                        else:
                            new_store[table_name] = df
                        processed_tables.add(table_name)

                # Copy missing tables from the previous iteration's input store
                for h5_key in base_store.keys():
                    table_name = h5_key.split("/")[-1]
                    if table_name not in processed_tables:
                        logger.info(
                            f"Copying '{table_name}' from archived input to new input store!"
                        )
                        df = base_store[h5_key]
                        if table_name == "households":
                            resolved_households = df
                            new_store[table_name] = df
                        elif table_name == "residential_units":
                            pending_units = df
                        else:
                            new_store[table_name] = df
                        processed_tables.add(table_name)

                if pending_units is not None:
                    if resolved_households is not None:
                        clamped_units, report = clamp_residential_units_table(
                            pending_units,
                            resolved_households,
                            policy=policy,
                            preserve_year_cutoff=cutoff,
                            context_year=int(forecast_year)
                            if forecast_year is not None
                            else None,
                        )
                        log_vacancy_sanitization_report(
                            report,
                            stage_label=f"urbansim_postprocess:y{forecast_year}",
                            policy=policy,
                        )
                        new_store["residential_units"] = clamped_units
                    else:
                        new_store["residential_units"] = pending_units

                if set(new_store.keys()) != set(base_store.keys()):
                    logger.warning(
                        "Mismatch in tables between archived input and new input store after merging."
                    )
                    logger.info(
                        f"New tables: {set(new_store.keys())}. Archived tables: {set(base_store.keys())}."
                    )
            finally:
                if output_ctx is not None:
                    output_ctx.close()

        logger.info(f"Archiving previous iteration's inputs to {archive_fname}")
        os.replace(input_store_path, archived_input_store_path)
        os.replace(tmp_merged_path, input_store_path)
    finally:
        if os.path.exists(tmp_merged_path):
            os.remove(tmp_merged_path)

    logger.info(f"Prepared merged input H5 for next iteration: {input_store_path}")

    return {
        f"{USIM_INPUT_ARCHIVE_PREFIX}{forecast_year}": Path(archived_input_store_path),
        f"{USIM_INPUT_MERGED_PREFIX}{forecast_year}": Path(input_store_path),
    }


class UrbansimPostprocessor(GenericPostprocessor):
    """
    UrbanSim-specific postprocessor that consolidates all postprocessing steps for the UrbanSim land use model.
    This class is responsible for any postprocessing needed after the UrbanSim run, such as updating outputs,
    provenance, or preparing data for downstream models.
    """

    def __init__(
        self,
        model_name: str,
        state: "WorkflowState",
    ):
        super().__init__(model_name, state)

    def _postprocess(
        self,
        raw_outputs: UrbanSimRunOutputs,
        workspace: Workspace,
    ) -> UrbanSimPostprocessOutputs:
        """
        Postprocess UrbanSim outputs.

        Args:
            raw_outputs (UrbanSimRunOutputs): The raw outputs from the model run.
            workspace (Workspace): The workspace object for path management.

        Returns:
            UrbanSimPostprocessOutputs: Postprocessed output data.
        """
        logger.info(
            "[UrbansimPostprocessor] Postprocessing UrbanSim outputs for year %s",
            self.state.current_year,
        )

        settings = self.state.full_settings
        processed_outputs: Dict[str, Path] = {}

        try:
            if settings.run.models.land_use == "urbansim":
                output_paths = create_next_iter_usim_data(
                    settings,
                    self.state.forecast_year,
                    workspace.get_usim_mutable_data_dir(),
                    output_store_path=str(raw_outputs.usim_datastore_h5),
                )
                if output_paths:
                    processed_outputs.update(output_paths)
                logger.info("Prepared UrbanSim data for next iteration")
            else:
                logger.info("Urbansim model is not activated, skipping postprocessing.")

        except Exception as e:
            logger.error(f"Error during UrbanSim postprocessing: {e}")
            raise

        merged_key = f"{USIM_INPUT_MERGED_PREFIX}{self.state.forecast_year}"
        merged_path = processed_outputs.get(merged_key)
        if merged_path is None:
            raise RuntimeError(
                "UrbanSim postprocess did not produce the merged next-iteration datastore "
                f"for year {self.state.forecast_year}"
            )
        return UrbanSimPostprocessOutputs(
            usim_datastore_h5=merged_path,
            processed_outputs=processed_outputs,
        )

    def postprocess(
        self,
        raw_outputs: UrbanSimRunOutputs,
        workspace: Workspace,
    ) -> UrbanSimPostprocessOutputs:
        if not isinstance(raw_outputs, UrbanSimRunOutputs):
            raise TypeError(
                "UrbansimPostprocessor.postprocess expects UrbanSimRunOutputs"
            )
        self.state.set_sub_stage_progress("postprocessor")
        return self._postprocess(raw_outputs, workspace)
