"""Configuration for PILATES Synergy workflows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from pydantic import BaseModel, Field, model_validator

from pilates.synergy.workarounds import (
    resolve_data_dir,
    resolve_demos_code_dir,
    resolve_demos_python,
)

DEFAULT_CONFIG_DIR = Path(__file__).parent / "config"
DEFAULT_YEAR_CHAIN: Tuple[Tuple[int, int], ...] = ((2010, 2011), (2011, 2012))
DEFAULT_DEMOS_IMAGE = "zaneedell/demos@sha256:83bba794247a37f2f246b219608dc8450373c646d9bd6adfcf9d2f70b91d42b2"


class SynergyConfig(BaseModel):
    """Configuration for running DEMOS + polaris-tenure in PILATES Synergy."""

    workspace_dir: Path = Field(
        default_factory=lambda: Path.cwd() / "synergy_workspace",
        description="Root directory for Synergy workflow execution and intermediate data.",
    )
    data_input_dir: Path = Field(
        default_factory=lambda: resolve_data_dir(require_exists=False),
        description="Path to DEMOS input data (e.g. small_example containing small_example_tables.h5).",
    )
    demos_image: str = Field(
        default_factory=lambda: os.environ.get("DEMOS_IMAGE", DEFAULT_DEMOS_IMAGE),
        description="Immutable Docker image digest (or DEMOS_IMAGE override) used to execute containerized DEMOS steps.",
    )
    demos_code_dir: Path = Field(
        default_factory=lambda: resolve_demos_code_dir(require_exists=False),
        description="Path to DEMOS code repository checkout.",
    )
    demos_python: Path = Field(
        default_factory=lambda: resolve_demos_python(require_exists=False),
        description="Path to Python executable in the DEMOS environment.",
    )
    config_dir: Path = Field(
        default=DEFAULT_CONFIG_DIR,
        description="Directory containing DEMOS configuration TOML files.",
    )

    # Bucket 1: popdelta store
    popdelta_dir: Path | None = Field(
        default=None,
        description="Path to popdelta store directory. Defaults to <workspace_dir>/population.",
    )

    # Bucket 2: durable checkpoints
    checkpoints_dir: Path | None = Field(
        default=None,
        description="Path to durable checkpoints directory. Defaults to <workspace_dir>/checkpoints.",
    )

    # Bucket 3: human-browsable outputs
    outputs_dir: Path | None = Field(
        default=None,
        description="Path to outputs directory. Defaults to <workspace_dir>/outputs.",
    )
    summaries_dir: Path | None = Field(
        default=None,
        description="Path to analysis summaries directory. Defaults to <outputs_dir>/summaries.",
    )
    projections_dir: Path | None = Field(
        default=None,
        description="Path to projection SQL snapshots directory. Defaults to <outputs_dir>/projections.",
    )
    registry_dir: Path | None = Field(
        default=None,
        description="Path to local DirectoryRegistryClient directory. Defaults to <workspace_dir>/registry.",
    )

    # Bucket 4: strictly disposable Consist cache & container scratch
    consist_dir: Path | None = Field(
        default=None,
        description="Path to disposable Consist cache directory. Defaults to <workspace_dir>/.consist.",
    )
    staged_dir: Path | None = Field(
        default=None,
        description="Path to disposable staged Parquet inputs directory. Defaults to <consist_dir>/staged.",
    )
    runs_dir: Path | None = Field(
        default=None,
        description="Path to Consist run logs directory. Defaults to <consist_dir>/runs.",
    )
    db_path: Path | None = Field(
        default=None,
        description="Path to Consist DuckDB provenance database. Defaults to <consist_dir>/provenance.duckdb.",
    )

    # Experiment & explicit coupling controls
    enable_tenure: bool = Field(
        default=True,
        description="Whether to run polaris-tenure augmentation steps.",
    )
    polaris_demand_omit_facets: Tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional Core facets omitted when projecting to POLARIS Demand "
            "(cleanly supports optional 'vehicles'; 'household_dwelling' and "
            "'person_employment' also carry required Demand attributes, so use "
            "enable_tenure=False to isolate tenure-only departure)."
        ),
    )
    emit_polaris_demand: bool = Field(
        default=True,
        description="Whether to project the final population realization into Demand.sqlite.",
    )
    publish_local_registry: bool = Field(
        default=True,
        description="Whether to publish the static manifest, receipts, and alias into registry_dir.",
    )

    random_seed: int = Field(
        default=100,
        description="Random seed for repeatable stochastic runs.",
    )
    year_chain: Tuple[Tuple[int, int], ...] = Field(
        default=DEFAULT_YEAR_CHAIN,
        description="Ordered sequence of (base_year, forecast_year) simulation intervals.",
    )

    model_config = {
        "arbitrary_types_allowed": True,
    }

    @model_validator(mode="after")
    def _populate_derived_paths(self) -> SynergyConfig:
        ws = self.workspace_dir
        if self.popdelta_dir is None:
            self.popdelta_dir = ws / "population"
        if self.checkpoints_dir is None:
            self.checkpoints_dir = ws / "checkpoints"
        if self.outputs_dir is None:
            self.outputs_dir = ws / "outputs"
        if self.summaries_dir is None:
            self.summaries_dir = self.outputs_dir / "summaries"
        if self.projections_dir is None:
            self.projections_dir = self.outputs_dir / "projections"
        if self.registry_dir is None:
            self.registry_dir = ws / "registry"
        if self.consist_dir is None:
            self.consist_dir = ws / ".consist"
        if self.staged_dir is None:
            self.staged_dir = self.consist_dir / "staged"
        if self.runs_dir is None:
            self.runs_dir = self.consist_dir / "runs"
        if self.db_path is None:
            self.db_path = self.consist_dir / "provenance.duckdb"
        return self
