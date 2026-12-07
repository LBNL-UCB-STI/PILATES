# PILATES Synergy: DEMOS + POLARIS Demographic Synthesis Demo

This subpackage provides an isolated workflow orchestrating multi-model population synthesis with **DEMOS**, **polaris-tenure**, **popdelta** (versioned Parquet population ledger), and **Consist** (provenance, caching, and execution tracking).

It realizes Subtask 1.2 (*"PILATES Workflow Orchestration using Synergy Schema and Consist"*) of the FY27 Synergy project without entangling with classic PILATES (`BEAM`, `ActivitySim`, `IMPACTS`).

---

## Architecture Overview

```text
       [DEMOS small_example base tables (.h5)]
                         │
                         ▼
             [popdelta: 1_initial_commit]
                         │
                         ▼
        [polaris-tenure 2010 (init)] ───► popdelta: tenure_2010
                         │
                         ▼
    [DEMOS simulate 2011 (Parquet I/O)] ─► popdelta: year_2011
                         │
                         ▼
       [polaris-tenure 2011 (update)] ──► popdelta: tenure_2011
                         │
                         ▼
    [DEMOS simulate 2012 (Parquet I/O)] ─► popdelta: year_2012
                         │
                         ▼
       [polaris-tenure 2012 (update)] ──► popdelta: tenure_2012
```

- **Isolated Subpackage**: `pilates.synergy` does not import from `pilates.beam.*`, `pilates.activitysim.*`, `pilates.impacts.*`, or `pilates.workflows.orchestrator`. This architectural boundary is enforced by CI in `tests/test_architecture_guardrails.py`.
- **Versioned Parquet Ledger (`popdelta`)**: Base tables and subsequent annual simulation steps are committed as full-table or column-only deltas in a unified popdelta store.
- **Reproducibility & Caching (`Consist`)**: Every step is tracked in Consist (`sc.run` / `sc.exec`). Exact-match inputs yield immediate cache hits.

---

## Local Setup Instructions

### 1. Prerequisites

You will need:
- A working **PILATES** environment with Python 3.11 or 3.12 and `consist >= 0.5.2`.
- A dedicated **DEMOS** Python environment (`demos-env`).
- Clones of the required sibling repositories.

### 2. Sibling Repositories

Clone the sibling repositories into the same parent directory where PILATES resides (e.g. `~/git`):

```bash
cd ~/git

# 1. DEMOS with native Parquet I/O support
git clone git@github.com:NatLabRockies/DEMOS.git -b feat/parquet-io

# 2. popdelta with state-tree replay (zneedell fork of jamiecook/popdelta)
git clone git@github.com:zneedell/popdelta.git -b state-tree-play-commits

# 3. polaris-tenure (POLARIS residential and employment duration models)
git clone git@github.com:jamiecook/polaris-tenure.git

# 4. (Optional) synergy-schema — if not installed, PILATES Synergy uses a built-in fallback projection
# git clone git@github.com:LBNL-UCB-STI/synergy-schema.git
```

### 3. Install Synergy Dependencies into PILATES

> [!IMPORTANT]
> `popdelta`, 'synergy-schema', and `polaris-tenure` are unreleased packages and are **not published on PyPI**. Running `pip install popdelta` will fail with `No matching distribution found`. You must clone the sibling repositories and install them in editable mode.
> (`synergy-schema` is optional; if not installed, `pilates.synergy` automatically uses a built-in pandas fallback projection.)
>
> Furthermore, `polaris-tenure` declares `popdelta @ git+https://github.com/jamiecook/popdelta.git` in its `pyproject.toml`, which causes a direct-URL conflict in standard `pip` if installed simultaneously with `-e ../popdelta`. Installing `polaris-tenure` with `--no-deps` resolves this cleanly since all its other dependencies (`numpy`, `pandas`, `pandera`, `matplotlib`) are already satisfied.

From your PILATES root directory and with your PILATES environment active:

```bash
# Step 1: Install schema validation and compatible PyArrow
pip install pandera "pyarrow>=25.0.1,<26.0.0"

# Step 2: Install popdelta in editable mode
pip install -e ../popdelta

# Step 3: Install polaris-tenure with --no-deps to prevent popdelta git URL conflict
pip install --no-deps -e ../polaris-tenure

# Verify installation
python -c "import popdelta, polaris_tenure; print('All Synergy packages installed successfully!')"
```

Alternatively, you can install via `requirements-synergy.txt` followed by the `--no-deps` polaris-tenure install:

```bash
pip install -r requirements-synergy.txt
pip install --no-deps -e ../polaris-tenure
```

### 4. Create the DEMOS Execution Environment (`demos-env`)

DEMOS requires Python 3.10 with PyTables, PyArrow, SciPy, Pandas, and TOML support. Create a dedicated conda environment:

```bash
conda create -n demos-env python=3.10 pyarrow pytables pandas scipy tomli pyyaml -y
```

PILATES Synergy automatically checks for `demos-env` in:
- `~/miniforge3/envs/demos-env/bin/python`
- `~/miniconda3/envs/demos-env/bin/python`
- `~/opt/anaconda3/envs/demos-env/bin/python`

If your `demos-env` is installed at a custom location, export `DEMOS_PYTHON`:
```bash
export DEMOS_PYTHON=/path/to/custom/demos-env/bin/python
```

### 5. DEMOS Data Location

The standard DEMOS `small_example` dataset (~46 MB) is bundled directly in the `NatLabRockies/DEMOS` repository at:
```text
DEMOS/data/small_example/
├── small_example_tables.h5           # Base synthetic population tables (~46 MB)
├── relmap_06197001.csv               # Relational adjustment mapping
├── calibrated_models_coefficients/   # Model coefficients
└── observed_calibration_values/      # County-level calibration data
```

PILATES Synergy automatically discovers this directory if `DEMOS` is cloned at `~/git/DEMOS` or `~/git/demos`.

If you have downloaded or cloned DEMOS elsewhere, set `DEMOS_DATA_DIR`:
```bash
export DEMOS_DATA_DIR=/path/to/DEMOS/data/small_example
```

You can also specify the DEMOS code location if not in `~/git/DEMOS/demos`:
```bash
export DEMOS_CODE_DIR=/path/to/DEMOS/demos
```

---

## Running the Demo

Run the multi-year demo pipeline from your active PILATES environment:

```bash
python -m pilates.synergy.workflow
```

Or specify a custom workspace directory:

```bash
python -m pilates.synergy.workflow --workspace /path/to/my_workspace
```

### Programmatic Usage

You can also run the workflow from Python:

```python
from pathlib import Path
from pilates.synergy import SynergyConfig, run_synergy_workflow

config = SynergyConfig(
    workspace_dir=Path("./my_workspace"),
    data_input_dir=Path("~/git/DEMOS/data/small_example").expanduser(),
    random_seed=100,
)

run_synergy_workflow(config)
```

### Cold vs. Warm Runs

- **Cold Run**: The initial execution performs genesis, runs `polaris-tenure` 2010, DEMOS 2011, `polaris-tenure` 2011, DEMOS 2012, and `polaris-tenure` 2012. Total runtime is ~30–60 seconds.
- **Warm Run**: Running the workflow a second time without modifying inputs or code hits the Consist cache for all steps in **<0.1 seconds**.

---

## Post-Run Verification Suite

After running the workflow, execute the 7-section verification suite:

```bash
python -m pilates.synergy.verify
```

Or for a custom workspace:

```bash
python -m pilates.synergy.verify --workspace /path/to/my_workspace
```

### Verification Sections

1. **3-Way Round Trip**: Validates that raw Parquet files, `popdelta.play_commits()` checkouts, and on-disk `manifest.json` `ctd1` table digests match exactly for all five simulation stages (`tenure_2010`, `year_2011`, `tenure_2011`, `year_2012`, `tenure_2012`).
2. **Historical Time Travel**: Reconstructs the non-HEAD state `year_2011` directly from deltas and verifies that it differs from HEAD (`tenure_2012`) while matching historical digests.
3. **Storage Efficiency**: Reports on-disk sizes for raw Parquet step outputs versus the compressed `popdelta` ledger.
4. **Columnar Projection Latency**: Measures the speedup of loading a subset of columns versus full table checkout.
5. **DuckDB SQL & LinkML Translation**: Runs direct analytical SQL queries over Parquet tables in DuckDB and benchmarks `synergy-schema` projection latency.
6. **Population Handoff Contract**: Displays the verified `ctd1` digests and producing Consist run IDs for each step.
7. **Consist Ledger Spine Integrity**: Verifies that every staged input directory matches the popdelta ledger state it was checked out from, and validates the complete provenance graph.

---

## Divergence Protection

PILATES Synergy includes automated divergence protection via `verify_manifest_digests()`.

If simulation outputs change when re-running into an existing output directory without specifying a fresh output directory (or clearing previous run outputs), the pipeline raises:
```text
ValueError: Ledger divergence detected for '<step_name>'!
  persons: stored ctd1:sha256:... != current ctd1:sha256:...
Simulation output changed without a fresh output directory or new delta name.
```
This protects your experiments from silently overwriting or misattributing historical provenance.
