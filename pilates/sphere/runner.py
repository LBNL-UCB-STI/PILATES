from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import yaml

from pilates.generic.runner import GenericRunner
from pilates.impacts.settings_bridge import WORKSPACE_CONTAINER_DIR, _to_container_path
from pilates.sphere.outputs import SphereRunOutputs
from pilates.workflows.state_helpers import resolve_forecast_year
from pilates.workspace import Workspace

logger = logging.getLogger(__name__)
INPUT_CONTAINER_DIR = "/app/sphere_inputs"


class SphereRunner(
    GenericRunner[Mapping[str, Path | None], SphereRunOutputs, Workspace]
):
    """Runs SPHERE on the people and concentrations from IMPACTS postsim."""

    def _run(
        self, inputs: Mapping[str, Path | None], workspace: Workspace
    ) -> SphereRunOutputs:
        settings = self.state.full_settings
        cfg = settings.sphere
        year = resolve_forecast_year(self.state) or settings.run.start_year
        output_dir = Path(workspace.get_sphere_output_dir(year))
        bridge_path = output_dir / "pilates_bridge.yaml"
        settings_path = output_dir / "settings.yaml"
        output_container_dir = _to_container_path(
            WORKSPACE_CONTAINER_DIR, str(output_dir), workspace.full_path
        )

        volumes = {workspace.full_path: {"bind": WORKSPACE_CONTAINER_DIR, "mode": "rw"}}
        container_inputs = {}
        for name, source in inputs.items():
            if name == "reference_concentrations" and source and source.is_dir():
                logger.warning(
                    "SPHERE needs a Parquet file as impacts.delta_baseline. Skipping "
                    "the comparison with the folder %s.",
                    source,
                )
                source = None
            if source is None:
                continue
            if not source.is_file():
                raise FileNotFoundError(f"Missing SPHERE input {name}: {source}")
            target = f"{INPUT_CONTAINER_DIR}/{name}{''.join(source.suffixes[-1:])}"
            volumes[str(source)] = {"bind": target, "mode": "ro"}
            container_inputs[name] = target

        bridge = {
            "run": {
                "region": settings.run.region,
                "start_year": year,
                "output_run_name": settings.run.output_run_name,
            },
            "sphere": {
                **cfg.model_dump(include={"analysis_geo", "n_sim", "seed"}),
                "output_dir": output_container_dir,
                "inputs": container_inputs,
            },
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        bridge_path.write_text(
            yaml.safe_dump(bridge, sort_keys=False), encoding="utf-8"
        )

        _, image = self.get_model_and_image(settings, "sphere")
        manifest = output_dir / "sphere_manifest.yaml"
        container_settings = f"{output_container_dir}/{settings_path.name}"
        for command, source, output in (
            (
                "derive_settings_from_pilates "
                f"--pilates-settings {output_container_dir}/{bridge_path.name} "
                f"--output {container_settings}",
                bridge_path,
                settings_path,
            ),
            (f"sphere run --config {container_settings}", settings_path, manifest),
        ):
            if not self.run_container(
                client=None,
                settings=settings,
                image=image,
                volumes=volumes,
                command=command,
                model_name=self.model_name,
                working_dir=WORKSPACE_CONTAINER_DIR,
                input_artifacts=[str(source)],
                output_paths=[str(output)],
                lineage_mode="none",
            ):
                raise RuntimeError(f"SPHERE container failed: {command}")

        return SphereRunOutputs(
            output_dir=output_dir,
            manifest=manifest,
            totals=output_dir / "totals_all.csv",
        )
