from __future__ import annotations

import os
import posixpath
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Literal

from pilates.impacts.delta_baseline import delta_baseline_container_path
from pilates.utils.io import get_traffic_assignment_model
from pilates.utils.settings_helper import get as get_setting
from pilates.workflows.state_helpers import resolve_forecast_year

BEAM_DATA_CONTAINER_DIR = "/app/beam_data"
BEAM_OUTPUT_CONTAINER_DIR = "/app/impacts_beam_output"
WORKSPACE_CONTAINER_DIR = "/app/workspace"
INPUT_CACHE_CONTAINER_DIR = "/app/impacts_cache"
POSTSIM_INPUT_CONTAINER_DIR = "/app/impacts_postsim_inputs"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _to_container_path(container_root: str, host_path: str, host_root: str) -> str:
    relpath = os.path.relpath(host_path, host_root)
    return posixpath.normpath(posixpath.join(container_root, *Path(relpath).parts))


def _workspace_input_path(workspace: Any, source: Path, mount_name: str) -> str:
    root = Path(workspace.full_path).resolve()
    path = source.resolve()
    if path.is_relative_to(root):
        return (Path(WORKSPACE_CONTAINER_DIR) / path.relative_to(root)).as_posix()
    return f"{POSTSIM_INPUT_CONTAINER_DIR}/{mount_name}"


def resolve_shared_input_cache_folder(settings: Any) -> Path:
    cfg = settings.impacts
    configured = cfg.shared_input_cache_folder
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        Path(settings.run.output_directory).expanduser().resolve()
        / ".pilates-cache"
        / "impacts"
    )


def presim_fleet_manifest_path(settings: Any, workspace: Any, year: int) -> Path:
    label = f"{settings.run.output_run_name}_y{year}"
    return (
        Path(workspace.get_impacts_output_dir())
        / f"impacts_presim--{settings.run.region}--{label}"
        / "activities"
        / "fleet_manifest.yaml"
    )


def presim_fleet_dir_path(settings: Any, workspace: Any, year: int) -> Path:
    label = f"{settings.run.output_run_name}_y{year}"
    return Path(workspace.get_impacts_input_dir()) / "presim" / label / "emfac"


def build_pilates_bridge_settings(
    settings: Any,
    state: Any,
    workspace: Any,
    *,
    stage: Literal["presim", "postsim"],
    beam_output_dir: Path | None = None,
    beam_output_container_dir: str | None = None,
    beam_osm_file: Path | None = None,
    beam_osm_artifact_id: str | None = None,
    population_h5: Path | None = None,
    fleet_manifest: Path | None = None,
    delta_baseline: Path | None = None,
) -> Dict[str, Any]:
    """
    Build the PILATES->IMPACTS bridge settings dict for the given stage,
    consumed by `python -m impacts derive_settings_from_pilates`.
    """
    cfg = settings.impacts
    if cfg is None:
        raise ValueError("Impacts config is missing")

    forecast_year = resolve_forecast_year(state) or settings.run.start_year
    output_run_name = f"{settings.run.output_run_name}_y{forecast_year}"

    geography = settings.shared.geography
    fips = dict(geography.FIPS or {})
    presim_defaults = {"activities": True, "fleet": True}

    impacts_section: Dict[str, Any] = {
        "local_input_folder": _to_container_path(
            WORKSPACE_CONTAINER_DIR,
            workspace.get_impacts_input_dir(),
            workspace.full_path,
        ),
        "local_output_folder": _to_container_path(
            WORKSPACE_CONTAINER_DIR,
            workspace.get_impacts_output_dir(),
            workspace.full_path,
        ),
        "seed": cfg.seed,
        "pipeline": {
            "presim": presim_defaults,
            "postsim": cfg.pipeline_postsim.model_dump(),
        },
    }
    impacts_section = _deep_merge(impacts_section, deepcopy(cfg.overrides))
    impacts_section["shared_input_cache_dir"] = INPUT_CACHE_CONTAINER_DIR
    beam_output = beam_output_dir or Path(workspace.get_beam_output_dir())
    if (
        get_setting(settings, "run.models.impacts")
        and get_traffic_assignment_model(settings) == "beam"
    ):
        impacts_section["pipeline"]["presim"] = presim_defaults
        if stage == "presim":
            path = (
                Path(impacts_section["local_input_folder"]) / "presim" / output_run_name
            )
            impacts_section["local_input_folder"] = path.as_posix()
        else:
            if fleet_manifest is None or not fleet_manifest.is_file():
                raise FileNotFoundError(
                    f"Missing bound IMPACTS fleet manifest: {fleet_manifest}"
                )
            impacts_section["presim_fleet_manifest"] = _workspace_input_path(
                workspace, fleet_manifest, "fleet_manifest.yaml"
            )

    if stage == "postsim":
        if delta_baseline is not None:
            analysis = impacts_section.setdefault("analysis", {})
            container_path = delta_baseline_container_path(delta_baseline)
            if delta_baseline.is_dir():
                analysis.pop("delta_baseline_concentration_distribution_file", None)
                analysis["delta_baseline_output_folder"] = container_path
                if cfg.delta_baseline and cfg.delta_baseline.sha256:
                    analysis["delta_baseline_sha256"] = (
                        cfg.delta_baseline.sha256.lower()
                    )
            else:
                analysis.pop("delta_baseline_output_folder", None)
                analysis.pop("delta_baseline_sha256", None)
                analysis["delta_baseline_concentration_distribution_file"] = (
                    container_path
                )
        impacts_section["pipeline"]["postsim"]["exposure"] = (
            cfg.pipeline_postsim.exposure
        )
        if cfg.pipeline_postsim.exposure:
            if population_h5 is None or not population_h5.is_file():
                raise FileNotFoundError(
                    "IMPACTS exposure requires the UrbanSim HDF5 artifact for "
                    f"forecast year {forecast_year}."
                )
            exposure = impacts_section.setdefault("exposure", {})
            exposure["population_h5"] = _workspace_input_path(
                workspace, population_h5, "urbansim.h5"
            )
        if beam_osm_file is not None:
            if not beam_osm_file.is_file() or not beam_osm_artifact_id:
                raise ValueError(
                    "IMPACTS requires a materialized BEAM OSM artifact and ID."
                )
            emissions = impacts_section.setdefault("emissions", {})
            emissions["osm_network_file"] = _workspace_input_path(
                workspace, beam_osm_file, "network.osm.pbf"
            )
            emissions["osm_network_artifact_id"] = beam_osm_artifact_id

    return {
        "run": {
            "region": settings.run.region,
            "scenario": settings.run.scenario,
            "start_year": forecast_year,
            "output_run_name": output_run_name,
        },
        "shared": {
            "geography": {
                "FIPS": fips,
                "local_crs": geography.local_crs,
            },
        },
        "beam": {
            "local_input_folder": BEAM_DATA_CONTAINER_DIR,
            "local_output_folder": beam_output_container_dir
            or _to_container_path(
                WORKSPACE_CONTAINER_DIR, str(beam_output), workspace.full_path
            ),
            "router_directory": settings.beam.router_directory,
        },
        "impacts": impacts_section,
    }
