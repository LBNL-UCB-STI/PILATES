---
title: Configuration Reference
summary: Field reference for PILATES YAML configuration sections, base inheritance, and model settings.
---

# Configuration Reference

PILATES loads scenario configuration through `pilates.config.models.PilatesConfig`. The loader resolves `base:` inheritance, expands environment variables on path fields, validates types with Pydantic, and verifies that each model enabled in `run.models` has a corresponding configuration section.

## Top-Level Structure

A scenario YAML file supports these top-level keys:

- `base` (or `extends`): Optional path to a parent YAML scenario file.
- `run`: Scenario identity, simulation horizon, frequencies, storage paths, restart policy, and Consist provenance controls.
- `write_skims_to_omx`: Optional boolean (default `false`) enabling OMX skim export alongside Zarr skims.
- `shared`: Regional geography, skims parameters, and shared DuckDB database settings.
- `infrastructure`: Container manager (`docker` or `singularity`) and per-model image mappings.
- `urbansim`, `atlas`, `activitysim`, `beam`, `postprocessing`: Model-specific sections required when the corresponding stage is enabled in `run.models`.
- `workflow`: Optional workflow contract validation flags (`contract_validation: true`).

## Scenario Inheritance (`base:`)

Child scenario files inherit from a parent YAML file via `base:` (resolved relative to the child YAML directory or repository root):

```yaml
base: settings-sfbay-consist-usim-hpc-2019.yaml

run:
  scenario: sfbay-2019-canary
  output_run_name: sfbay-2019-canary
```

`resolve_config_dict` applies three merge rules:

- Nested dictionaries merge key by key so child files specify only overridden fields.
- Lists, scalars, and `null` values in the child file replace the parent value.
- Circular `base:` references raise a `ValueError` during load.

Validate and print the merged configuration from the command line:

```bash
python -m pilates.config.models path/to/scenario.yaml --validate
```

## `run` Section

### Scenario Horizon and Model Selection

| Field | Type / Default | Purpose |
| --- | --- | --- |
| `region` | `str` (required) | Regional identifier (`sfbay`, `seattle`, `austin`, `breathe`). |
| `scenario` | `str` (required) | Scenario label recorded in run metadata and output naming. |
| `start_year`, `end_year` | `int` (required) | Simulation start and end years (`end_year >= start_year`). |
| `land_use_freq` | `int` (`1`) | Year step interval between land-use stages. |
| `travel_model_freq` | `int` (`1`) | Year step interval between travel stages. |
| `vehicle_ownership_freq` | `int \| null` | Year step interval for ATLAS vehicle ownership (`null` defaults to `travel_model_freq`). |
| `supply_demand_iters` | `int` (`1`) | Number of ActivitySim/BEAM feedback iterations per travel year (`0` skips the loop). |
| `max_year_intervals` | `int \| null` (`null`) | Optional cap on the number of outer year intervals executed in a single run. |
| `use_stubs` | `bool` (`false`) | Replaces container execution with stubbed steps for testing. |
| `models` | `RunModelsConfig` | Selects active model backends: `land_use` (`urbansim`), `vehicle_ownership` (`atlas`), `activity_demand` (`activitysim`), and `travel` (`beam` or `polaris`). |

### Storage Paths and Restart Policy

| Field | Type / Default | Purpose |
| --- | --- | --- |
| `output_directory` | `str` (`output/runs`) | Parent directory for durable archive run directories. Supports environment variable expansion. |
| `output_run_name` | `str \| null` (`null`) | Custom prefix included in the generated `pilates-run--<region>--<name>--<timestamp>` directory. |
| `local_workspace_root` | `str \| null` (`null`) | Parent directory for the mutable run workspace. When `null`, the workspace lives inside the archive run directory. Supports environment variable expansion. |
| `recovery_archive_roots` | `list[str]` (`[]`) | Cold storage destinations (such as project NFS) for post-run promotion via `promote_run_archive`. |
| `publish_archive_to` | `str \| null` (`null`) | Absolute filesystem root for automatic archive promotion after a successful run. Supports environment variable expansion. |
| `enable_archive_copy` | `bool` (`false`) | Copies logged step outputs from the mutable workspace into `<archive_run_dir>/consist-recovery/<scope>` via Consist's native `RunCompletionArchivePolicy` when `local_workspace_root` differs from `output_directory`. |
| `restart_strict` | `bool` (`false`) | Fails fast on restart if required restart artifacts remain missing after startup hydration/preflight checks. |

### Consist Provenance and Caching Controls

| Field | Type / Default | Purpose |
| --- | --- | --- |
| `consist_db_local_run` | `bool` (`true`) | Stores the active DuckDB provenance database inside the run directory (`.consist/<consist_db_filename>`) instead of writing to `shared.database.path`. |
| `consist_db_filename` | `str` (`provenance.duckdb`) | Basename for the run-local DuckDB file (must not contain path separators). |
| `consist_db_snapshot_enabled` | `bool` (`true`) | Snapshots the active provenance DB to `.consist/snapshots/` during execution and shutdown. |
| `consist_db_snapshot_interval_seconds` | `int` (`600`) | Minimum elapsed seconds between periodic DB snapshots (`0` snapshots at every check). |
| `consist_db_snapshot_on_outer_iteration` | `bool` (`true`) | Writes a DB snapshot at the end of each supply-demand outer iteration boundary. |
| `consist_db_snapshot_keep_last` | `int` (`3`) | Number of timestamped snapshots retained under `.consist/snapshots/history/`. |
| `consist_db_restore_on_start` | `bool` (`true`) | Restores the run-local DB from the latest archived snapshot when restarting an existing run. |
| `consist_db_restore_strict` | `bool` (`false`) | Raises an error if DB snapshot restore fails during restart startup. |
| `consist_db_seed_from_shared_on_start` | `bool` (`false`) | Seeds a new run-local DB from `shared.database.path` at startup so historical runs are available for cache hits and `prior_run` admission checks. |
| `consist_db_seed_strict` | `bool` (`false`) | Raises an error if seeding from `shared.database.path` fails. |
| `consist_code_identity` | `str \| null` (`callable_module`) | Consist code-versioning mode (`repo_git`, `callable_module`, or `callable_source`; `null` falls back to `repo_git`). |
| `consist_hashing_strategy` | `str` (`fast`) | Artifact digest strategy (`fast` metadata-aware hashing or `full` byte hashing). |

## `shared` Section

- `geography`: Regional `FIPS` map, `local_crs` projection string, primary `zones` definition (`zone_type`, `source_file`, `canonical_id_col`), and optional `alternative_zones` map.
- `skims`: Skim filenames (`fname`, `origin_fname`), `hwy_paths`, `transit_paths`, and time `periods`.
- `database`: Shared provenance catalog configuration (`enabled: bool`, `type: str`, `path: str`, `snapshot_path: str | null`). The loader expands environment variables in `database.path`.

## `infrastructure` Section

- `container_manager`: Container runtime (`docker` or `singularity`).
- `docker_images`: Map of model names (`urbansim`, `atlas`, `activitysim`, `beam`, `polaris`) to Docker image tags.
- `singularity_images`: Map of model names to Singularity/Apptainer `.sif` paths or URIs.
- `docker_config`: Controls `stdout` (`false`) and `pull_latest` (`false`).

## Model Sections (`models`)

- `urbansim`: Land-use container settings, data directories (`local_data_input_folder`, `local_mutable_data_folder`, `local_output_folder`), `form_to_btype`, and optional `admission.initial_datastore` validation policy.
- `atlas`: Vehicle-ownership container settings (`host_input_folder`, `host_mutable_input_folder`, `host_output_folder`, `beamac`, `num_processes`, `sample_size`). Setting `beamac > 0` requires `run.region: sfbay` and `shared.geography.zones.zone_type: taz`.
- `activitysim`: Demand model folders (`local_input_folder`, `local_configs_folder`, `local_mutable_data_folder`, `local_mutable_configs_folder`, `local_output_folder`), `household_sample_size`, `chunk_size`, `num_processes`, `replan_hh_samp_size`, `canonical_zones_source`, and optional `admission.initial_skims` validation policy.
- `beam`: Travel simulation configuration (`local_input_folder`, `local_mutable_data_folder`, `local_output_folder`, `memory`, `warmstart_linkstats`, `able_to_replan`, `max_iters`), optional `admission.linkstats` policy, and `artifact_formats` for derived BEAM outputs (defaults: `activitysim_skims: zarr`, `exchange: parquet`, `events: parquet`, `linkstats: parquet`). When UrbanSim or ATLAS requires OMX skims, PILATES derives an OMX skim file alongside the Zarr skims store.
- `impacts`: IMPACTS workspace input/output folders, pipeline stage flags, optional `local_inmap_data_folder`, and optional `shared_input_cache_folder`. Set `IMPACTS_INMAP_DATA_DIR` to the host directory containing the ISRM dataset; PILATES mounts it read-only at `/app/inmap`, so `dispersions.inmap.isrm_zarr` should use its container path (for example, `/app/inmap/isrm_v1.2.1.zarr`). The shared ISRM and extracted EMFAC input cache defaults to `<run.output_directory>/.pilates-cache/impacts`, outside timestamped run workspaces, and can be overridden to point at another durable shared filesystem. Keep both directories on storage visible to each job that should use them.
- `sphere`: Health impacts, run after IMPACTS postsim when both `run.models.impacts` and `run.models.sphere` are set (`sfbay` only, IMPACTS exposure required). With IMPACTS disabled, SPHERE is skipped with a warning. `baseline_outcomes_file` is the host path of the health rates CSV. It includes restricted data, so PILATES mounts it read-only and never copies it into the run. Optional: `analysis_geo` (`tract`, `block_group`, `block`), `n_sim`, `seed`, `local_output_folder`. When `impacts.delta_baseline` is a Parquet file or URL, SPHERE also reports the change from that run. Results go to `sphere/output/<year>/<output_run_name>/`. Each simulated person counts as one, so totals are not weighted to Census counts.
- `postprocessing`: Output and validation configuration (`output_folder`, `mep_output_folder`, `scenario_definitions`, `validation_metrics`).

## Related Pages

- Read [Configuration Basics](../start-here/configuration_basics.md) for the high-level layout and workspace split.
- Check [CLI](cli.md) for command-line flags and config validation commands.
- See [Scenario Lifecycle](scenario_lifecycle.md) for startup, coupler seeding, and restart mechanics.
