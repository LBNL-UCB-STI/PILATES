"""Run the PILATES IMPACTS smoke test using the bundled BEAM fixture."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from filecmp import cmp
import logging
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
import zarr

from pilates.config import ImpactsConfig, InfrastructureConfig
from pilates.config.sphere import SphereConfig
from pilates.generic.runner import GenericRunner
from pilates.impacts import ImpactsPostsimRunner, ImpactsPresimRunner
from pilates.impacts.settings_bridge import (
    BEAM_DATA_CONTAINER_DIR,
    WORKSPACE_CONTAINER_DIR,
)
from pilates.sphere import SphereRunner
from pilates.workspace import Workspace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "tests/fixtures/impacts_smoke"
SPHERE_TRACT = "06001400100"
# Outcome, rate source, geography, made-up rate, adults (or children), and SPHERE's
# relative risk with its increment in ug/m3 for each pollutant.
_ALL_CAUSE = {"PM25": (1.03, 5), "NO2": (1.04, 10), "BC": (1.02, 1)}
_HEART = {"PM25": (1.07, 5), "NO2": (1.05, 10), "BC": (1.05, 1)}
_LUNG = {"PM25": (1.06, 5), "NO2": (1.04, 10), "BC": (1.02, 1)}
_CHILD_ASTHMA = {"NO2": (1.12, 10), "BC": (1.25, 1)}
_CHILD_ONSET = {"PM25": (1.33, 5), "NO2": (1.05, 10), "BC": (1.11, 1)}
_CHILD_INFECTION = {"NO2": (1.09, 10), "BC": (1.30, 1)}
# fmt: off
SPHERE_OUTCOMES = {
    "run_01": ("All-cause mortality", "USALEEP", "tract", 0.01, True, _ALL_CAUSE),
    "run_02": ("All-cause mortality", "IHME", "county", 0.02, True, _ALL_CAUSE),
    "run_11s2": ("Current asthma prevalence (children)", "CHIS", "county", 0.03, False, _CHILD_ASTHMA),
    "run_14s": ("Ischemic heart disease mortality", "CDC Wonder", "county", 0.04, True, _HEART),
    "run_18": ("Lung cancer mortality", "IHME", "county", 0.05, True, _LUNG),
    "run_22": ("Acute lower respiratory infection (children)", "HCAi", "county", 0.06, False, _CHILD_INFECTION),
    "run_24": ("Asthma incidence (children)", "IHMEGBD", "state", 0.07, False, _CHILD_ONSET),
    "run_25": ("Asthma incidence (adults)", "IHMEGBD", "state", 0.08, True, {"NO2": (1.10, 10)}),
}
# fmt: on


@contextmanager
def smoke_run_directory(suite: str):
    parent = PROJECT_ROOT / "test-output" / suite
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-")
    directory = Path(tempfile.mkdtemp(prefix=stamp, dir=parent))
    scratch = directory / "tmp"
    scratch.mkdir()
    handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    logger = logging.getLogger()
    logger.addHandler(handler)
    print(f"Test outputs: {directory}", flush=True)
    temp_env = dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(scratch))
    try:
        with patch.dict(os.environ, temp_env):
            with patch.object(tempfile, "tempdir", str(scratch)):
                yield directory
    except Exception:
        logger.exception("Smoke test failed")
        raise
    else:
        with (directory / "run.log").open("a", encoding="utf-8") as log:
            log.write("Smoke test passed.\n")
    finally:
        logger.removeHandler(handler)
        handler.close()


def run_logged_container(command: list[str], directory: Path) -> None:
    with (directory / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if status := process.wait():
                raise subprocess.CalledProcessError(status, command)


def check_generated_fleet(workspace) -> None:
    fleet_output = Path(workspace.get_impacts_input_dir()) / "emfac"
    for model, assignment_name in (("atlas", "vehicles"), ("frism", "carriers")):
        (type_file,) = fleet_output.glob(f"vehicleTypes--{model}--*--EM.csv")
        (assignment_file,) = fleet_output.glob(f"{assignment_name}--*--EM.parquet")
        check_generated_fleet_files(model, type_file, assignment_file)


def check_generated_fleet_files(
    model: str, type_file: Path, assignment_file: Path
) -> pd.DataFrame:
    types = pd.read_csv(type_file)
    assignments = pd.read_parquet(assignment_file)
    type_ids = types["vehicleTypeId"]
    assignment_types = assignments["vehicleTypeId"]
    if (
        type_ids.isna().any()
        or type_ids.duplicated().any()
        or assignments.empty
        or assignment_types.isna().any()
        or not set(assignment_types) <= set(type_ids)
    ):
        raise RuntimeError(
            f"Presim {model} vehicle assignments do not match the generated BEAM vehicle types."
        )
    used = types.loc[type_ids.isin(assignment_types)]
    for rate in (
        used[["emfacId", "emissionsRatesFile"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        if not isinstance(rate.emissionsRatesFile, str) or not rate.emissionsRatesFile:
            raise RuntimeError(f"Presim {model} has no rate file for {rate.emfacId}.")
        reference = Path(rate.emissionsRatesFile)
        if reference.is_absolute() or reference.stem != rate.emfacId:
            raise RuntimeError(
                f"Presim {model} has an invalid rate reference for {rate.emfacId}."
            )
        rate_path = type_file.parent / reference
        try:
            rates = pq.ParquetFile(rate_path).read()
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Presim {model} could not read rate file {rate_path}: {exc}"
            ) from exc
        if rates.num_rows == 0:
            raise RuntimeError(
                f"Presim generated empty {model} rates for {rate.emfacId}."
            )
    return assignments


def stage_presim_rates(workspace, presim) -> None:
    activity = yaml.safe_load(
        (presim.output_dir / "activities/activities_manifest.yaml").read_text()
    )
    rates = Path(workspace.full_path) / Path(
        activity["outputs"]["emissions_store_root"]
    ).relative_to(WORKSPACE_CONTAINER_DIR)
    beam_region = (
        Path(workspace.get_beam_mutable_data_dir()) / workspace.settings.run.region
    )
    vehicle_dir = beam_region / "vehicle-tech"
    shutil.copytree(rates, vehicle_dir / "emissions/activities/2018-Baseline/rates")

    skims = pd.read_parquet(
        Path(workspace.get_beam_output_dir()) / "ITERS/it.0/0.skimsEmissions.parquet",
        columns=["vehicleTypeId", "process"],
    )
    types = pd.concat(
        [pd.read_csv(path) for path in vehicle_dir.glob("vehicleTypes--*--EM.csv")],
        ignore_index=True,
    ).set_index("vehicleTypeId", verify_integrity=True)
    for vehicle_type, observed in skims.groupby("vehicleTypeId"):
        vehicle = types.loc[vehicle_type]
        reference = Path(vehicle["emissionsRatesFile"])
        if (
            reference.is_absolute()
            or ".." in reference.parts
            or reference.stem != vehicle["emfacId"]
        ):
            raise RuntimeError(
                f"Invalid BEAM emissions rate reference for {vehicle_type}."
            )
        target = vehicle_dir / reference
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                rates / "dataset" / reference.parent.name / reference.name, target
            )
        table = pd.read_parquet(target)
        county_rates = table.loc[table.county.str.casefold() == "alameda"]
        missing = set(observed.process) - set(county_rates.process)
        if missing:
            raise RuntimeError(
                f"Presim rates for {vehicle_type} lack observed BEAM processes: {sorted(missing)}."
            )
        if not {"speedMph_timeMin", "roadCategory", "nox_gram", "pm25_gram"} <= set(
            table.columns
        ):
            raise RuntimeError(
                f"Presim rates for {vehicle_type} lack BEAM rate columns."
            )


def check_downstream_outputs(workspace, presim, postsim, expected_h5: Path) -> None:
    def read_yaml(path):
        return yaml.safe_load(path.read_text())

    def workspace_path(path):
        return Path(workspace.full_path) / Path(path).relative_to(
            WORKSPACE_CONTAINER_DIR
        )

    before = read_yaml(presim.settings_path)
    after = read_yaml(postsim.settings_path)
    if (
        before["run"] != after["run"]
        or before["impacts"]["scenario"] != after["impacts"]["scenario"]
    ):
        raise RuntimeError("Presim and postsim describe different runs or scenarios.")
    activity = read_yaml(presim.output_dir / "activities/activities_manifest.yaml")
    if activity["calendar_year"] != after["run"]["start_year"]:
        raise RuntimeError("Presim activity year does not match postsim.")

    manifest = read_yaml(postsim.pipeline_manifest)
    inputs = read_yaml(workspace_path(manifest["preprocess_manifest_path"]))["inputs"]
    if (
        workspace_path(manifest["outputs"]["beam_concentration_distribution"])
        != postsim.exposure_table
    ):
        raise RuntimeError("PILATES and IMPACTS disagree on the exposure output path.")
    region = after["run"]["region"]
    expected_rates = (
        Path(BEAM_DATA_CONTAINER_DIR)
        / region
        / "vehicle-tech/emissions/activities/2018-Baseline/rates"
    )
    if Path(inputs["rates_folder"]["source_path"]) != expected_rates:
        raise RuntimeError("Postsim did not resolve the rate store staged from presim.")
    beam_output = Path(workspace.get_beam_output_dir())
    skims_file = beam_output / "ITERS/it.0/0.skimsEmissions.parquet"
    network_file = beam_output / "network.csv.gz"
    for key, expected in (
        ("network", network_file),
        ("emissions_skims_input", skims_file),
    ):
        if workspace_path(inputs[key]["source_path"]) != expected:
            raise RuntimeError(f"Postsim selected the wrong BEAM artifact for {key}.")
    skims = pd.read_parquet(skims_file, columns=["vehicleTypeId", "linkId", "process"])
    if not set(skims.linkId) <= set(
        pd.read_csv(network_file, usecols=["linkId"]).linkId
    ):
        raise RuntimeError(
            "The archived skims reference links absent from the BEAM network."
        )

    beam_data = Path(workspace.get_beam_mutable_data_dir())
    beam_region = beam_data / region
    known_vehicle_types = set()
    comparison = pd.read_parquet(
        postsim.output_dir / "postprocess/fleet/step1_fleet_comparison.parquet"
    )
    for group, assignment_name in (("passenger", "vehicles"), ("freight", "carriers")):
        inventory_path = activity["outputs"][
            f"final_activity_by_emfacid_output_{group}"
        ]
        if inputs[f"{group}_inventory_emfacid_file"]["source_path"] != inventory_path:
            raise RuntimeError(
                f"Postsim used a different {group} inventory than presim published."
            )
        type_path = Path(inputs[f"{group}_vehicle_types_input"]["source_path"])
        types = pd.read_csv(beam_data / type_path.relative_to(BEAM_DATA_CONTAINER_DIR))
        assignments = pd.read_parquet(
            next(beam_region.rglob(f"{assignment_name}--sample--EM.parquet")),
            columns=["vehicleTypeId"],
        )
        if types.vehicleTypeId.duplicated().any() or not set(
            assignments.vehicleTypeId
        ) <= set(types.vehicleTypeId):
            raise RuntimeError(
                f"Invalid archived BEAM vehicle types or assignments for {group}."
            )
        known_vehicle_types.update(types.vehicleTypeId)
        compared = comparison.loc[comparison.assignment_group.eq(group)]
        inventory = pd.read_parquet(workspace_path(inventory_path))
        check_inventory_totals(inventory, compared, group)
    if skims.empty or not set(skims.vehicleTypeId) <= known_vehicle_types:
        raise RuntimeError("The archived skims reference unknown BEAM vehicle types.")

    def read_output(key, **kwargs):
        return pd.read_parquet(workspace_path(manifest["outputs"][key]), **kwargs)

    key_columns = ["linkId", "vehicleTypeId", "process"]
    allocated = read_output("beam_emissions_by_county_process", columns=key_columns)
    if set(allocated.itertuples(index=False, name=None)) != set(
        skims[key_columns].itertuples(index=False, name=None)
    ):
        raise RuntimeError(
            "Postsim county emissions do not cover the archived BEAM skim keys."
        )
    check_dispersion_outputs(
        read_output,
        beam_region,
        FIXTURE / "inmap/isrm_sample.zarr",
        manifest["population_inputs"],
        resolve_source_path=workspace_path,
        fixture_h5=expected_h5,
    )


def check_inventory_totals(inventory, compared, group: str) -> None:
    expected_totals = (
        inventory.groupby(["county", "emfacId"])[
            ["total_vmt_vehicle_miles_per_year", "population_vehicles"]
        ]
        .max()
        .groupby("emfacId")
        .sum()
    )
    actual_totals = compared.set_index("emfacId", verify_integrity=True)[
        ["emfac_vmt", "emfac_population"]
    ]
    ids = actual_totals.index.union(expected_totals.index)
    np.testing.assert_allclose(
        actual_totals.reindex(ids, fill_value=0).to_numpy(dtype=float),
        expected_totals.reindex(ids, fill_value=0).to_numpy(dtype=float),
        err_msg=f"{group} fleet comparison does not reproduce the presim inventory totals",
    )
    if not (compared["beam_vmt"].sum() > 0 and compared["emfac_vmt"].sum() > 0):
        raise RuntimeError(f"The {group} comparison needs BEAM and EMFAC VMT.")


def check_dispersion_outputs(
    read_output,
    beam_input: Path,
    inmap_store: Path,
    population_inputs: dict,
    *,
    resolve_source_path,
    fixture_h5: Path,
) -> None:
    inmap = read_output("beam_inmap_concentrations").set_index(
        "inmap_cell_id", verify_integrity=True
    )
    aermod = read_output("beam_aermod_concentrations").set_index(
        "aermod_cell_id", verify_integrity=True
    )
    exposure = read_output("beam_concentration_distribution").set_index(
        "aermod_cell_id", verify_integrity=True
    )
    for label, table in (("InMAP", inmap), ("AERMOD", aermod), ("exposure", exposure)):
        values = table[["TotalPM25", "PrimaryPM25", "BC", "NO2"]].to_numpy()
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not (values > 0).any(axis=0).all()
        ):
            raise RuntimeError(
                f"{label} needs finite nonnegative concentrations and a positive result for each pollutant."
            )

    # Independently project the emitted PM2.5 through the fixture's real source-receptor coefficients.
    sr = zarr.open_group(inmap_store, mode="r")
    emitted = read_output("beam_emissions_for_inmap")
    masses = emitted.groupby("inmap_cell_id")[
        "tons_per_year_PM25_inmap_allocated"
    ].sum()
    if set(inmap.index) != set(masses.index):
        raise RuntimeError(
            "InMAP must return a receptor result for each cell with emissions."
        )
    coefficients = sr["PrimaryPM25"].oindex[
        0, masses.index.to_numpy(), inmap.index.to_numpy()
    ]
    short_tons_per_year_to_micrograms_per_second = 907_184.74 * 1e6 / (365 * 24 * 3600)
    np.testing.assert_allclose(
        inmap.PrimaryPM25,
        masses.to_numpy() @ coefficients * short_tons_per_year_to_micrograms_per_second,
        rtol=1e-6,
    )
    nox = emitted.groupby("inmap_cell_id")["tons_per_year_NOx_inmap_allocated"].sum()
    with np.load(
        beam_input / "vehicle-tech/dispersions/nox_to_no2_sample.npz"
    ) as transfer:
        expected_no2 = np.bincount(
            transfer["receptor_ids"],
            weights=transfer["values"]
            * nox.reindex(transfer["source_ids"], fill_value=0).to_numpy(),
            minlength=int(transfer["receptor_dim"]),
        )
    np.testing.assert_allclose(inmap.NO2, expected_no2[inmap.index], rtol=1e-6)
    if set(aermod.index) != set(exposure.index):
        raise RuntimeError("The exposure grid and AERMOD grid have different cell IDs.")
    grid = pd.read_parquet(
        beam_input / "vehicle-tech/dispersions/inmap_cells.parquet", columns=["isrm"]
    )
    if not exposure.inmap_cell_id.isin(grid["isrm"]).all():
        raise RuntimeError("Exposure references an unknown InMAP cell.")
    # Exposure uses zero for InMAP contributions outside its emitted-cell receptor set.
    expected_inmap = inmap.reindex(exposure.inmap_cell_id, fill_value=0)
    expected_aermod = aermod.loc[exposure.index]
    np.testing.assert_allclose(
        exposure.SecondaryPM25, expected_inmap.TotalPM25 - expected_inmap.PrimaryPM25
    )
    np.testing.assert_allclose(
        exposure.TotalPM25, exposure.PrimaryPM25 + exposure.SecondaryPM25
    )
    for column, mask_column in (
        ("PrimaryPM25", "has_aermod_primarypm25"),
        ("BC", "has_aermod_bc"),
        ("NO2", "has_aermod_no2"),
    ):
        mask = expected_aermod[mask_column].to_numpy()
        if not mask.any():
            raise RuntimeError(f"Expected AERMOD coverage for {column}.")
        np.testing.assert_allclose(
            exposure[column],
            np.where(mask, expected_aermod[column], expected_inmap[column]),
        )
    people = read_output("beam_population_distribution")
    counts = read_output("beam_population_counts").set_index(
        "aermod_cell_id", verify_integrity=True
    )
    source_h5 = population_inputs["h5"]
    source_h5_path = resolve_source_path(source_h5["source_path"])
    population_year = int(population_inputs["year"])
    if population_year != 2018 or not cmp(source_h5_path, fixture_h5, shallow=False):
        raise RuntimeError("IMPACTS did not receive the unchanged 2018 UrbanSim HDF5.")
    with pd.HDFStore(source_h5_path, mode="r") as store:
        expected_people = store[f"/{population_year}/persons"].reset_index()
    if population_inputs["assignment"] != {
        "residents_supplied": len(expected_people),
        "residents_assigned_to_cell": len(people),
        "residents_missing_home_coordinates": 0,
        "residents_outside_grid": 0,
    }:
        raise RuntimeError(
            "IMPACTS exposure manifest counts do not match the forecast and assignments."
        )
    if sorted(people.person_id) != sorted(expected_people.person_id) or set(
        counts.index
    ) != set(exposure.index):
        raise RuntimeError(
            "Exposure counts do not match IMPACTS' resident assignment from the HDF5."
        )
    travel_people = pd.read_parquet(
        beam_input / "urbansim/atlas-2019/persons.parquet", columns=["person_id"]
    )
    extra = people.loc[~people.person_id.isin(travel_people.person_id)]
    household_members = people.loc[people.household_id.isin(extra.household_id)]
    if len(extra) != 1 or household_members.aermod_cell_id.nunique() != 1:
        raise RuntimeError(
            "Expected the resident absent from BEAM to be counted in their household's cell."
        )
    np.testing.assert_array_equal(
        counts.person_count,
        people.groupby("aermod_cell_id").size().reindex(counts.index, fill_value=0),
    )


def prepare_sphere_inputs(population_h5: Path, rates: Path, tract: str) -> None:
    """Give the fixture people what SPHERE needs, and write made-up health rates."""
    for name in ("households", "blocks"):
        # The fixtures number their blocks from 1. SPHERE needs census block IDs.
        table = pd.read_hdf(population_h5, f"/2018/{name}")
        table["block_id"] = f"{tract}1" + table["block_id"].astype(str).str.zfill(3)
        table.to_hdf(population_h5, key=f"/2018/{name}")
    people = pd.read_hdf(population_h5, "/2018/persons")
    if "age" not in people:
        # Made-up ages from 5 to 94, so some people are too young for mortality.
        people["age"] = 5 + np.arange(len(people)) * 5 % 90
        people["sex"] = 1 + np.arange(len(people)) % 2
        people.to_hdf(population_h5, key="/2018/persons")
    write_made_up_rates(rates, tract)


def write_made_up_rates(path: Path, tract: str) -> None:
    """One made-up rate per SPHERE outcome, the same at every age."""
    ages = ["<1 year", "< 1", "12 to 23 months", "1 to 4", "2 to 4", "0 to 17"]
    ages += [f"{age} to {age + 4}" for age in range(5, 95, 5)]
    ages += [f"{age} to {age + 9}" for age in range(5, 85, 10)]
    ages += ["85 plus", "85 to 99", "95 plus"]
    geoids = {"tract": tract, "county": tract[:5], "state": tract[:2]}
    pd.concat(
        pd.DataFrame(
            {
                "geoid": geoids[level],
                "geolevl": level,
                "age_grp": ages,
                "sex_grp": "Both",
                "race_grp": "Total",
                "otcm_nm": outcome,
                "year": 2019,
                "source": source,
                "mx": rate,
                "mx_lower": rate * 0.8,
                "mx_upper": rate * 1.2,
                "q_flag": 0,
            }
        )
        for outcome, source, level, rate, _, _ in SPHERE_OUTCOMES.values()
    ).to_csv(path, index=False)


def check_sphere_outputs(
    workspace: Path, output: Path, exposure: Path, *, has_reference: bool
) -> None:
    people = pd.read_parquet(exposure / "beam_population_distribution.parquet")
    manifest = yaml.safe_load((output / "sphere_manifest.yaml").read_text())
    if manifest["population"]["people_used"] != len(people):
        raise RuntimeError("SPHERE did not use every IMPACTS resident.")
    concentrations = (
        pd.read_parquet(exposure / "beam_concentration_distribution.parquet")
        .set_index("aermod_cell_id")
        .rename(columns={"TotalPM25": "PM25"})
    )
    expected = {}
    for run_id, (_, _, _, rate, adults, risks) in SPHERE_OUTCOMES.items():
        cells = people.loc[people.age.ge(18) == adults, "aermod_cell_id"]
        for pollutant, (risk, increment) in risks.items():
            if len(cells):
                x = concentrations.loc[cells, pollutant]
                cases = rate * (1 - risk ** (-x / increment))
                expected[run_id, pollutant] = cases.sum()
    totals = pd.read_csv(output / "totals_all.csv").set_index(["run_id", "pollutant"])
    cases = totals.loc[
        totals.comparison.eq("counterfactual_vs_current"), "y_central_pt"
    ]
    if sorted(cases.index) != sorted(expected):
        raise RuntimeError(f"SPHERE results cover {sorted(cases.index)}.")
    np.testing.assert_allclose(
        cases.loc[list(expected)],
        list(expected.values()),
        rtol=1e-6,
        err_msg="SPHERE cases differ from the hand calculation.",
    )
    change = totals.loc[totals.comparison.eq("reference_vs_current"), "y_central_pt"]
    if len(change) != (len(expected) if has_reference else 0):
        raise RuntimeError("SPHERE must compare with the IMPACTS delta baseline.")
    if has_reference and not change.loc[("run_02", "PM25")] > 0:
        raise RuntimeError("Deaths must rise against the halved baseline.")
    if list(workspace.rglob("sphere-rates.csv")):
        raise RuntimeError("The restricted health rates were copied into the run.")
    print(
        f"Verified {len(expected)} SPHERE results for {len(people)} residents "
        f"({people.age.lt(18).sum()} children)."
    )


def require_docker() -> str:
    docker = shutil.which("docker")
    if docker is None:
        raise RuntimeError("Docker CLI is required.")
    try:
        subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("The Docker daemon is unreachable.") from exc
    return docker


def run_smoke(
    root: Path, *, image: str, fleet: bool = True, sphere_image: str | None = None
) -> None:
    docker = require_docker()

    def run_docker(*, image, volumes, command, working_dir, environment=None, **_):
        # shortcut: launches Docker directly, use a Consist run to test tracking.
        args = [
            docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--workdir",
            working_dir,
            "--env",
            "MPLCONFIGDIR=/tmp/matplotlib",
            # shortcut: v0.2.0 loads an older system libstdc++, remove after the image fixes its library path.
            "--env",
            "LD_LIBRARY_PATH=/opt/conda/lib",
        ]
        for host, target, mode in GenericRunner._extract_mounts(volumes):
            readonly = ",readonly" if mode == "ro" else ""
            args += ["--mount", f"type=bind,src={host},dst={target}{readonly}"]
        for key, value in (environment or {}).items():
            args += ["--env", f"{key}={value}"]
        container_command = GenericRunner._build_full_command(command)
        if container_command[0] == "postsim":
            # shortcut: v0.2.0 puts DuckDB scratch beside the input, remove when it uses writable scratch.
            for directory in duckdb_dirs:
                target = directory.relative_to(beam_data).as_posix()
                args += ["--tmpfs", f"{BEAM_DATA_CONTAINER_DIR}/{target}:mode=1777"]
            container_config = Path(container_command[-1])
            derived = Path(workspace.full_path) / container_config.relative_to(
                WORKSPACE_CONTAINER_DIR
            )
            settings_without_manifest = yaml.safe_load(
                derived.read_text(encoding="utf-8")
            )
            del settings_without_manifest["impacts"]["exposure"]["population_h5"]
            missing = derived.with_name("settings_postsim_missing_population_h5.yaml")
            missing.write_text(
                yaml.safe_dump(settings_without_manifest), encoding="utf-8"
            )
            rejected = subprocess.run(
                [
                    *args,
                    "--env",
                    f"IMPACTS_POSTSIM_OUTPUT_DIR={WORKSPACE_CONTAINER_DIR}/impacts/output/missing-exposure-test",
                    image,
                    "postsim",
                    "--config",
                    str(container_config.with_name(missing.name)),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            with (root / "run.log").open("a", encoding="utf-8") as log:
                log.write("Expected-failure check with the exposure HDF5 omitted.\n")
                log.write(rejected.stdout)
            if (
                rejected.returncode == 0
                or "Postsim exposure requires impacts.exposure.population_h5"
                not in rejected.stdout
            ):
                raise RuntimeError(
                    "IMPACTS did not reject a missing exposure HDF5 with BEAM inputs mounted."
                )
        try:
            run_logged_container([*args, image, *container_command], root)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Docker failed while running {container_command[0]} "
                f"(exit {exc.returncode})."
            ) from exc
        return True

    settings = SimpleNamespace(
        infrastructure=InfrastructureConfig(
            docker_images={"impacts": image, "sphere": sphere_image or ""}
        ),
        run=SimpleNamespace(
            region="sfbay",
            scenario="smoke",
            start_year=2018,
            output_run_name="smoke",
            output_directory=str(root),
            models=SimpleNamespace(
                land_use=None,
                travel=None,
                activity_demand=None,
                vehicle_ownership=None,
                impacts="impacts",
                sphere="sphere" if sphere_image else None,
            ),
        ),
        shared=SimpleNamespace(
            geography=SimpleNamespace(
                FIPS={"state": "06", "counties": ["001"]},
                local_crs="EPSG:26910",
            ),
        ),
        beam=SimpleNamespace(
            local_mutable_data_folder="beam/input",
            local_output_folder="beam/output",
            router_directory="vehicle-tech",
        ),
        impacts=ImpactsConfig(
            local_input_folder="impacts/input",
            local_output_folder="impacts/output",
            local_inmap_data_folder=str(FIXTURE / "inmap"),
            overrides={
                "pipeline": {"presim": {"fleet": fleet}},
                "analysis": {
                    "targets": None,
                    "inventory_targets": None,
                    "basemap": "none",
                },
                "dispersions": {
                    "inmap": {
                        "isrm_zarr": "/app/inmap/isrm_sample.zarr",
                        "isrm_nox_to_no2_ratios_file": "vehicle-tech/dispersions/nox_to_no2_sample.npz",
                        "grid_path": "vehicle-tech/dispersions/inmap_cells.parquet",
                        "grid_id": "isrm",
                        "grid_epsg": 26910,
                    },
                    "aermod": {
                        "asrv_patterns_file": "vehicle-tech/dispersions/aermod_patterns.parquet",
                        "asrv_patterns_epsg": 26910,
                    },
                },
                "activities": {
                    "region_label": "SF",
                    "emissions_raw_archive": "vehicle-tech/emissions_raw.tar.zst",
                },
            },
        ),
        sphere=SphereConfig(baseline_outcomes_file=str(root / "sphere-rates.csv"))
        if sphere_image
        else None,
    )
    workspace = Workspace(settings, str(root), "run")
    beam_data = Path(workspace.get_beam_mutable_data_dir())
    beam_region = beam_data / settings.run.region
    shutil.copytree(FIXTURE / "beam/input", beam_region)
    shutil.copytree(FIXTURE / "beam/output", workspace.get_beam_output_dir())
    population_h5 = (
        Path(workspace.full_path) / "impacts/beam-output/2018/population/urbansim.h5"
    )
    population_h5.parent.mkdir(parents=True, exist_ok=True)
    expected_h5 = FIXTURE / "population/model_data_2018.h5"
    shutil.copy2(expected_h5, population_h5)
    if sphere_image:
        rates = Path(settings.sphere.baseline_outcomes_file)
        prepare_sphere_inputs(population_h5, rates, SPHERE_TRACT)
        expected_h5 = root / "expected-population.h5"
        shutil.copy2(population_h5, expected_h5)
    duckdb_dirs = [
        assignment.parent / "duckdb"
        for assignment in beam_region.rglob("*--sample--EM.parquet")
    ]
    for directory in duckdb_dirs:
        directory.mkdir()
    output = Path(workspace.get_impacts_output_dir())
    shutil.copytree(
        FIXTURE / "county",
        output / "impacts-postsim--sfbay--smoke_y2018/preprocess",
    )
    state = SimpleNamespace(
        full_settings=settings, set_sub_stage_progress=lambda _: None
    )
    with patch.object(GenericRunner, "run_container", staticmethod(run_docker)):
        presim = ImpactsPresimRunner("impacts", state).run(None, workspace)
        if fleet:
            check_generated_fleet(workspace)
        stage_presim_rates(workspace, presim)
        postsim = ImpactsPostsimRunner(
            "impacts", state, population_h5=population_h5
        ).run(None, workspace)

    activity_manifest = presim.output_dir / "activities/activities_manifest.yaml"
    fleet_comparison = (
        postsim.output_dir / "postprocess/fleet/step1_fleet_comparison.parquet"
    )
    for path in (
        activity_manifest,
        postsim.pipeline_manifest,
        postsim.postprocess_manifest,
        fleet_comparison,
    ):
        if not path.is_file():
            raise RuntimeError(f"Missing expected Docker output: {path.name}")
    if yaml.safe_load(activity_manifest.read_text())["calendar_year"] != 2018:
        raise RuntimeError("Expected 2018 in the presim activities manifest.")
    nox = "tons_per_year_NOx_county_allocated"
    county = "county_COUNTYFP"
    emissions = pq.read_table(
        postsim.output_dir / "emissions/beam_emissions_by_county_process.parquet",
        columns=[county, nox],
    )
    if set(emissions[county].to_pylist()) != {"001"}:
        raise RuntimeError("Expected emissions rows for Alameda County only.")
    if not sum(emissions[nox].to_pylist()) > 0:
        raise RuntimeError("Expected positive NOx emissions.")
    check_downstream_outputs(workspace, presim, postsim, expected_h5)
    if sphere_image:
        exposure = postsim.output_dir / "exposure"
        with patch.object(GenericRunner, "run_container", staticmethod(run_docker)):
            sphere = SphereRunner("sphere_run", state).run(
                {
                    "concentrations": exposure
                    / "beam_concentration_distribution.parquet",
                    "population": exposure / "beam_population_distribution.parquet",
                    "urbansim_h5": population_h5,
                    "baseline_outcomes": rates,
                    "reference_concentrations": None,
                },
                workspace,
            )
        check_sphere_outputs(
            Path(workspace.full_path), sphere.output_dir, exposure, has_reference=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        required=True,
        help="IMPACTS Docker image that reads the raw UrbanSim HDF5 for exposure.",
    )
    parser.add_argument(
        "--replay-without-fleet",
        action="store_true",
        help="Check fresh EMFAC rates and the archived BEAM replay without regenerating the fleet.",
    )
    parser.add_argument(
        "--sphere-image", help="Also run SPHERE from this image, with made-up rates."
    )
    args = parser.parse_args()
    try:
        with smoke_run_directory("impacts-replay") as directory:
            run_smoke(
                directory,
                fleet=not args.replay_without_fleet,
                image=args.image,
                sphere_image=args.sphere_image,
            )
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"IMPACTS Docker smoke test failed: {exc}") from exc
    if args.replay_without_fleet:
        print("IMPACTS Docker replay passed (fleet generation excluded)")
    else:
        print("IMPACTS Docker fleet and replay checks passed")


if __name__ == "__main__":
    main()
