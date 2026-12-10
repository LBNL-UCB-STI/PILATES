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
        default_factory=lambda: os.environ.get(
            "DEMOS_IMAGE", "zaneedell/demos:parquet-io"
        ),
        description="Docker image used to execute containerized DEMOS steps.",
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
    popdelta_dir: Path | None = Field(
        default=None,
        description="Path to popdelta ledger directory. Defaults to <workspace_dir>/popdelta_store.",
    )
    staged_dir: Path | None = Field(
        default=None,
        description="Path to staged Parquet inputs directory. Defaults to <workspace_dir>/data/staged.",
    )
    output_dir: Path | None = Field(
        default=None,
        description="Path to step outputs directory. Defaults to <workspace_dir>/data/output.",
    )
    runs_dir: Path | None = Field(
        default=None,
        description="Path to Consist run logs directory. Defaults to <workspace_dir>/runs.",
    )
    db_path: Path | None = Field(
        default=None,
        description="Path to Consist DuckDB provenance database. Defaults to <workspace_dir>/provenance.duckdb.",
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
            self.popdelta_dir = ws / "popdelta_store"
        if self.staged_dir is None:
            self.staged_dir = ws / "data" / "staged"
        if self.output_dir is None:
            self.output_dir = ws / "data" / "output"
        if self.runs_dir is None:
            self.runs_dir = ws / "runs"
        if self.db_path is None:
            self.db_path = ws / "provenance.duckdb"
        return self
