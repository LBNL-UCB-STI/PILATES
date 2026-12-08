from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, Tuple

from pilates.workflows.artifact_keys import SPHERE_MANIFEST, SPHERE_TOTALS
from pilates.workflows.outputs_base import StepOutputsBase


@dataclass
class SphereRunOutputs(StepOutputsBase):
    """Health impact tables. SPHERE writes the manifest last."""

    primary_output_attr: ClassVar[str] = "totals"
    declared_outputs: ClassVar[Tuple[str, ...]] = (SPHERE_MANIFEST, SPHERE_TOTALS)
    record_keys: ClassVar[Dict[str, str]] = {
        "manifest": SPHERE_MANIFEST,
        "totals": SPHERE_TOTALS,
    }
    record_descriptions: ClassVar[Dict[str, str]] = {
        "manifest": "SPHERE run manifest",
        "totals": "SPHERE health impact totals",
    }
    required_path_fields: ClassVar[Tuple[str, ...]] = (
        "output_dir",
        "manifest",
        "totals",
    )

    output_dir: Path
    manifest: Path
    totals: Path
