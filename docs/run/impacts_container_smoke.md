# IMPACTS container smoke test

On AMD64, run from the PILATES repository root with Docker running and the
PILATES Python environment active.

```sh
python -m scripts.run_impacts_container_smoke --image ghcr.io/lbnl-ucb-sti/impacts:v0.2.5
```

The test uses the bundled fixture in `tests/fixtures/impacts_smoke/` and runs
the containers with networking disabled.
Its bridge settings select `basemap: none`, while retaining map plots, road overlays, and scale bars.
Each run prints its output path and keeps the workspace and `run.log` in a new
folder under `test-output/impacts-replay/`, including after a test failure.

- Presim reads the sampled raw EMFAC export and generates inventories, rates,
  and the passenger and freight fleets. The test checks that the generated
  assignments reference generated BEAM vehicle types with valid rate files.
- For the archived BEAM replay, the test stages the new rates at the paths
  referenced by the recorded vehicle types and checks that they cover every
  vehicle type and emissions process used by the archived skims.
- Postsim reads the archived skims and the new presim inventories. The test
  checks the run, scenario, source paths, road and vehicle IDs, and county
  emissions keys. It independently computes InMAP primary PM2.5 and NO2 from
  the sample coefficients, checks how exposure combines InMAP and AERMOD
  concentrations, and reconciles the per-person assignments and cell counts.
- Both smoke fixtures include a synthetic UrbanSim HDF5 separately from the
  BEAM population. Each includes one extra resident with no BEAM plan. The
  exposure check requires that resident in the output and verifies the source
  HDF5 and assignment counts. The replay also checks that IMPACTS rejects
  exposure settings missing the HDF5 while BEAM inputs are mounted.

Pass `--replay-without-fleet` to exercise the archived BEAM outputs and
new EMFAC rates without regenerating the fleet.
The replay uses archived BEAM outputs. A live handoff check uses skims from a
BEAM run launched with the generated fleet. Optional baseline delta plots
require a second scenario.

## Optional live test in San Francisco

With Docker running and the PILATES Python environment active, run:

```sh
python -m scripts.run_impacts_live_smoke --impacts-image ghcr.io/lbnl-ucb-sti/impacts:v0.2.5
```

On Apple Silicon, use an ARM64 IMPACTS build with raw HDF5 support. The
published AMD64 v0.2.5 image stalled during DuckDB import under Docker Desktop
emulation.

The command runs IMPACTS presim, one BEAM iteration, and IMPACTS postsim using
the bundled San Francisco County fixture at `tests/fixtures/impacts_live_sf/`.
It uses `ghcr.io/lbnl-ucb-sti/beam:1.1.2` from the BREATHE scenario settings
and runs BEAM with a 3 GB Java heap. Each run prints its output path and keeps the
workspace and `run.log` in a new folder under `test-output/impacts-live-sf/`,
including after a test failure. Once the images are available, the containers
run with networking disabled. The command fails if Docker is unavailable.
The bridge and derived settings for each year are saved together under the
IMPACTS output directory at `settings/<run-name>_y<year>/`.

Before BEAM starts, the test checks that presim's manifests describe the
expected run and year, that all source vehicle and tour IDs are preserved, and
that each assigned vehicle type has a readable rate file. It compares the
generated fleet and rates with BEAM's launch files and compares postsim's
inputs byte for byte with the live BEAM network and skims. It then requires
known vehicle types and matching county emissions keys, reconciles annualized
pollutant mass across county, InMAP, and AERMOD allocations, and verifies
concentrations and population exposure.

The smoke test verifies that postsim reads the exact PBF selected by BEAM and
records its Consist artifact ID. PILATES requires the matching artifact. In
the live smoke test, the PBF is available at
`/app/workspace/beam/output/<region>/year-<year>-iteration-<iteration>/.pilates-consist-outputs/beam_run/beam_r5_osm_file_<year>_<iteration>.osm.pbf`.

PILATES mounts the selected BEAM network, emissions skims, and available events
read-only under `/app/impacts_beam_output`. IMPACTS sees the same BEAM output
layout and reads the original Consist artifacts. For the UrbanSim HDF5 and OSM
PBF, PILATES passes the existing `/app/workspace` paths for files in the current
workspace and uses read-only mounts under `/app/impacts_postsim_inputs` for files
elsewhere. The live test checks the original files used by these mounts.

To also check the delta comparison and automatic archive publication, pass
`--delta-baseline` with the `exposure/beam_concentration_distribution.parquet`
from an earlier live test. The test halves a copy of that file, checks that each
delta equals current minus baseline, and compares the published archive with
the run.

To also run SPHERE in either test, pass
`--sphere-image ghcr.io/lbnl-ucb-sti/sphere:v0.1.0`. The test uses made-up health rates
and block IDs, checks every health outcome and pollutant against a hand calculation,
and checks that the rates file was not copied into the run. The replay also gets
made-up ages, so it covers the children's outcomes. The live test has only adults.

R5 builds from one street network file. PILATES selects the first PBF by
filename in the configured R5 directory and logs any VEX files it excludes
from the launch copy. PILATES allows a VEX-only directory for BEAM-only runs
and rejects it before IMPACTS presim.

## BREATHE deployment

Enabling IMPACTS in `run.models` runs both EMFAC activities and fleet
generation in presim. PILATES binds the generated passenger and freight fleet
to BEAM through Consist. With the pinned IMPACTS v0.2.5 image, presim writes
`activities_manifest.yaml` and `fleet_manifest.yaml`. PILATES gives postsim
the fleet manifest path in `impacts.presim_fleet_manifest` alongside the final
BEAM network, OSM PBF, and Parquet emissions skims.
BREATHE specifies its source ATLAS vehicles file through
`impacts.overrides.fleet.atlas.vehicles_file` and uses the supplied 2018 EMFAC
archive. In the SF Bay production data, `impacts/emissions/` holds the raw EMFAC
archive, fleet assignment rules, and vehicle-category catalog.
`impacts/dispersion/` holds the InMAP grid, NOₓ-to-NO₂ matrix, and AERMOD patterns.
The scenario resolves these paths under `/app/beam_data/sfbay`. Deploy the updated
production data together with the scenario settings. IMPACTS v0.2.5 omits the
explicit vehicle-category path when writing derived settings, so the production
data provides a relative link at `vehicle-tech/emissions/emissions_vehicle_categories.csv`.
Keep that link until the deployed IMPACTS image preserves the configured path.
The optional `impacts/baseline/beam_concentration_distribution.parquet` is a
saved IMPACTS result for delta comparisons.

### Select a delta baseline

Set `impacts.delta_baseline.source_uri` in the comparison scenario to any of
the following:

- A completed PILATES archive folder, such as
  `/clusterfs/beem-core-data-nfs/pilates-outputs/<baseline-run>`. PILATES mounts
  its `impacts/` tree. For an archive with multiple recovered postsim trees,
  set the source to the intended tree or its specific postsim output folder.
- An IMPACTS output folder, mounted as supplied.
- A local concentration Parquet path or `file://` URL.
- An HTTP(S) URL that serves the concentration Parquet.

PILATES records the source as a Consist input and mounts it read-only for
IMPACTS postsim. Local files and folders are mounted in place. HTTP(S) sources
are downloaded once into the run's IMPACTS inputs. Set
`impacts.delta_baseline.sha256` to pin the exact Parquet bytes. For a folder
source, IMPACTS resolves and verifies the Parquet inside the container.

Folder sources require an IMPACTS image that accepts
`impacts.analysis.delta_baseline_output_folder` and, when a checksum is set,
`impacts.analysis.delta_baseline_sha256`. Explicit files and URLs use the
existing `impacts.analysis.delta_baseline_concentration_distribution_file`.
The comparison run writes `postprocess/delta_concentrations/concentration_delta.parquet`
inside its IMPACTS postsim output folder.

#### IMPACTS handoff for the presim layout

Write the processed EMFAC inventory and rate store under
`<impacts.local_output_folder>/presim/<year>/emissions/`. Keep the generated
fleet assignments and vehicle types in the sibling `fleet/` directory.

```text
impacts/output/presim/<year>/
├── emissions/
│   ├── inventory/
│   └── rates/
└── fleet/
```

Record those paths in the activities and fleet manifests so PILATES can
bind the exact files for BEAM and postsim. Keep the raw EMFAC extracts in
the shared input cache.

#### IMPACTS handoff for the reference scenario

Use **reference scenario** for the selected comparison source and compute
**current scenario − reference scenario**. IMPACTS should save the exact
reference Parquet bytes under
`<impacts.local_input_folder>/reference/beam_concentration_distribution.parquet` for every delta
run and read that saved file for the calculation.

- For a direct file path, copy the Parquet from the read-only mount.
- For a mounted IMPACTS output directory, resolve the single
  `exposure/beam_concentration_distribution.parquet` for the referenced run
  and copy it. Report missing or ambiguous results before calculating deltas.
- For a direct HTTP(S) Parquet URL, download the file. For an HTTP(S) output
  directory, resolve the reference through a published IMPACTS manifest with a
  portable path to the Parquet.

Verify the supplied SHA-256 when configured and record the resolved source
and saved file's SHA-256 in the postprocess manifest. Keep the existing
explicit-file setting compatible during the transition. Once the IMPACTS
image supports this handoff, PILATES can pass HTTP(S) sources through to
IMPACTS. Jobs running offline can use a mounted file or folder.

### Shared reference inputs

#### Current Census configuration

The BREATHE 2018 Census bundle is distributed at
`sfbay/impacts/census/breathe-sfbay-2018-v2.tar.gz` in the BEAM data tree. The
existing read-only BEAM input mount makes it available at
`/app/beam_data/sfbay/impacts/census/breathe-sfbay-2018-v2.tar.gz`. Select it
with `impacts.overrides.exposure.census_bundle` set to
`impacts/census/breathe-sfbay-2018-v2.tar.gz`.

IMPACTS validates and extracts the bundle into the writable shared cache
mounted at `/app/impacts_cache`. The bundle supplies the 2018 ACS tables,
California's 2010 P42 archive, and January 2018 California LUCA block counts
for offline runs. Subsequent runs can reuse the extracted bundle. The
UrbanSim HDF5 and the ISRM Zarr use their existing inputs and mounts.

#### BEAM data contract for the next IMPACTS image

PILATES stages the selected BEAM region tree and mounts its parent read-only
at `/app/beam_data` for both IMPACTS stages. The bridge sets
`beam.local_input_folder` to `/app/beam_data`. IMPACTS appends `run.region`
when resolving region-relative paths.

IMPACTS owns the default region-relative paths under `impacts/emissions/`,
`impacts/dispersion/`, and `impacts/census/`, as well as the `vehicle-tech/`
template directory. Use exact default paths for the standard layout and honor
explicit paths for custom data. For SF Bay 2018, use the Census default
`impacts/census/breathe-sfbay-2018-v2.tar.gz`. Both v1 and v2 have the same
region and year in their manifests. Validate the selected archive's manifest
and checksums. When an optional Census bundle is unavailable, log that ACS
weighting and group quarters allocation are skipped. A missing explicit override
or a failed bundle validation is an error.

PILATES continues to pass the selected BEAM outputs, OSM PBF, and raw UrbanSim
HDF5 from Consist. ISRM and the writable shared cache retain their own
configured locations. Record the resolved shared inputs in the IMPACTS manifests
and write cache data and scratch outside the read-only data mount.

PILATES archives the presim activities, generated fleet, and postsim results,
including the emissions, concentration, and exposure tables. IMPACTS postsim runs
independently of general postprocessing. Configure `IMPACTS_INMAP_DATA_DIR` on the
machine that runs the container.

Consist can reuse BEAM results when its inputs match, including the generated
fleet files. Fresh IMPACTS steps still run because some sources
can be downloaded at runtime.

The launcher sets `LD_LIBRARY_PATH=/opt/conda/lib` inside the v0.2.0 image so
postsim can load the C++ runtime bundled with its SQLite dependencies.
It also gives DuckDB writable temporary mounts beside the two fleet assignment
files. The assignment files themselves stay read only.
