"""SPHERE health impact configuration."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SphereConfig(BaseModel):
    """Settings passed to the external SPHERE model."""

    model_config = ConfigDict(extra="forbid")

    local_output_folder: str = Field(
        "sphere/output", description="Workspace-relative output folder"
    )
    baseline_outcomes_file: str = Field(
        ...,
        description=(
            "Host path of the baseline health rates CSV. It includes restricted data, "
            "so it is mounted read-only and never copied into the run."
        ),
    )
    analysis_geo: Literal["tract", "block_group", "block"] = "tract"
    n_sim: int = Field(1000, ge=1, description="Monte Carlo simulations")
    seed: int = 2024

    @field_validator("baseline_outcomes_file")
    @classmethod
    def expand_baseline_outcomes_file(cls, value: str) -> str:
        expanded = os.path.expanduser(os.path.expandvars(value)).strip()
        if not expanded or "$" in expanded:
            raise ValueError(f"baseline_outcomes_file must resolve to a path: {value}")
        return os.path.abspath(expanded)
