from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from pilates.activitysim import preprocessor as asim_preprocessor
from pilates.activitysim.config_roots import (
    derive_activitysim_replan_seed,
    sync_activitysim_replan_settings,
)
from pilates.activitysim.outputs import ActivitySimRunOutputs
from pilates.activitysim.postprocessor import (
    ActivitysimPostprocessor,
    restore_atlas_household_cars,
)
from pilates.activitysim.runner import ActivitysimRunner
from pilates.beam.beam_input_staging import merge_replanned_asim_files
from pilates.config import load_config
from pilates.workflows.artifact_keys import (
    ASIM_LAND_USE_IN,
    ASIM_MAPPED_BLOCKS,
    ASIM_MAPPED_JOBS,
    ASIM_OMX_SKIMS,
)
from pilates.workflows.dry_run import plan_pilates
from pilates.workflows.scope import StepScope
from pilates.workflows.sim_state import AsimZoneState, SimState
from pilates.workflows.steps import asim_align_zones, asim_stage_pop

REPO_ROOT = Path(__file__).resolve().parents[1]
SFBAY_CFG = (
    REPO_ROOT
    / "scenarios"
    / "sfbay"
    / "settings-sfbay-consist-usim-atlas-2050-fc07.yaml"
)


def test_dead_skim_and_http_scraper_symbols_removed() -> None:
    for dead_name in (
        "create_skims_from_beam",
        "_auto_skims",
        "_transit_skims",
        "_ridehail_skims",
        "_distance_skims",
        "impute_distances",
        "plot_skims",
        "skim_validations",
        "_get_full_time_enrollment",
        "_get_part_time_enrollment",
        "_get_school_enrollment",
        "_get_college_enrollment",
    ):
        assert not hasattr(asim_preprocessor, dead_name)


def test_enrollment_tables_fails_fast_offline_and_writes_only_to_workspace(
    tmp_path: Path,
) -> None:
    missing_region = f"__missing_region_{tmp_path.name}__"
    settings = SimpleNamespace(
        run=SimpleNamespace(region=missing_region),
        shared=SimpleNamespace(
            geography=SimpleNamespace(
                local_crs="EPSG:3857",
                zones=SimpleNamespace(zone_type="taz"),
            )
        ),
    )
    zones = gpd.GeoDataFrame(
        {"TAZ": ["1"]},
        geometry=[box(0, 0, 10, 10)],
        crs="EPSG:4326",
    ).set_index("TAZ")

    with pytest.raises(FileNotFoundError, match="educationdata.urban.org"):
        asim_preprocessor.enrollment_tables(
            settings,  # type: ignore[arg-type]
            zones,
            enrollment_type="schools",
        )

    # Now stage an unmapped schools.csv in a temporary region dir and verify
    # enrollment_tables writes the zone-mapped CSV only into workspace.
    region_dir = REPO_ROOT / "pilates" / "utils" / "data" / missing_region
    region_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_schools = pd.DataFrame({"x": [-122.3], "y": [47.6], "enrollment": [100]})
        raw_schools.to_csv(region_dir / "schools.csv", index=False)

        mapped_zones = gpd.GeoDataFrame(
            {"TAZ": ["101"]},
            geometry=[box(-123.0, 47.0, -122.0, 48.0)],
            crs="EPSG:4326",
        ).set_index("TAZ")

        ws_data_dir = tmp_path / "asim_data"
        workspace = SimpleNamespace(get_asim_mutable_data_dir=lambda: str(ws_data_dir))
        df = asim_preprocessor.enrollment_tables(
            settings,  # type: ignore[arg-type]
            mapped_zones,
            enrollment_type="schools",
            workspace=workspace,  # type: ignore[arg-type]
        )
        assert (df["TAZ"] == "101").all()
        assert (ws_data_dir / "taz_schools.csv").is_file()
        assert not (region_dir / "taz_schools.csv").exists()
    finally:
        for child in region_dir.glob("*"):
            child.unlink()
        region_dir.rmdir()


def test_asim_align_zones_and_stage_pop_split_flags_and_cadence(tmp_path: Path) -> None:
    from pilates.workflows.steps import STEP_DEFINITIONS

    assert asim_align_zones.archive_outputs is True
    assert asim_stage_pop.archive_outputs is True

    settings = load_config(SFBAY_CFG)
    settings.run.models.land_use = None
    settings.run.models.vehicle_ownership = None
    settings.run.models.activity_demand = "activitysim"
    settings.run.models.travel = None
    settings.land_use_enabled = False
    settings.vehicle_ownership_model_enabled = False
    settings.activity_demand_enabled = True
    settings.traffic_assignment_enabled = False
    settings.run.supply_demand_iters = 2
    settings.run.output_directory = str(tmp_path / "out")

    plan = plan_pilates(settings, include_postprocessing=False)
    step_names = [step.step_name for step in plan.steps]
    assert all(STEP_DEFINITIONS[name].archive_outputs for name in step_names)
    assert all(defn.archive_outputs for defn in STEP_DEFINITIONS.values())
    assert step_names == [
        "asim_align_zones",
        "asim_stage_pop",
        "activitysim_run",
        "activitysim_postprocess",
        "asim_stage_pop",
        "activitysim_run",
        "activitysim_postprocess",
    ]
    assert any(
        edge.source_step.startswith("asim_align_zones_")
        and edge.target_step.startswith("asim_stage_pop_")
        and edge.artifact_key == ASIM_MAPPED_BLOCKS
        for edge in plan.edges
    )

    sim_state = SimState(
        asim_zone=AsimZoneState(
            land_use_csv=tmp_path / "land_use.csv",
            mapped_jobs=tmp_path / "mapped_jobs.parquet",
            mapped_blocks=tmp_path / "mapped_blocks.parquet",
            skims_omx_in=tmp_path / "skims.omx",
        )
    )
    role_map = sim_state.to_role_map()
    assert role_map[ASIM_LAND_USE_IN] == tmp_path / "land_use.csv"
    assert role_map[ASIM_MAPPED_JOBS] == tmp_path / "mapped_jobs.parquet"
    assert role_map[ASIM_MAPPED_BLOCKS] == tmp_path / "mapped_blocks.parquet"
    assert role_map[ASIM_OMX_SKIMS] == tmp_path / "skims.omx"


def test_replan_hh_samp_size_and_seed_variation(tmp_path: Path) -> None:
    settings = SimpleNamespace(
        activitysim=SimpleNamespace(
            command_template="run_activitysim.py -s {0} -p {1} -c {2}",
            household_sample_size=0,
            replan_hh_samp_size=250,
            num_processes=4,
            chunk_size=0,
        )
    )
    assert (
        ActivitysimRunner.get_base_asim_cmd(settings, iteration=0)  # type: ignore[arg-type]
        == "run_activitysim.py -s 0 -p 4 -c 0"
    )
    assert (
        ActivitysimRunner.get_base_asim_cmd(settings, iteration=1)  # type: ignore[arg-type]
        == "run_activitysim.py -s 250 -p 4 -c 0"
    )

    seed_y1_i1 = derive_activitysim_replan_seed(base_seed=42, year=2020, iteration=1)
    seed_y1_i2 = derive_activitysim_replan_seed(base_seed=42, year=2020, iteration=2)
    seed_y2_i1 = derive_activitysim_replan_seed(base_seed=42, year=2021, iteration=1)
    assert len({seed_y1_i1, seed_y1_i2, seed_y2_i1}) == 3

    configs_dir = tmp_path / "configs_extended"
    configs_dir.mkdir(parents=True)
    settings_yaml = configs_dir / "settings.yaml"
    settings_yaml.write_text(
        yaml.safe_dump({"households_sample_size": 0, "rng_base_seed": 0}),
        encoding="utf-8",
    )
    updated = sync_activitysim_replan_settings(
        tmp_path,
        main_configs_dir="configs_extended",
        households_sample_size=250,
        rng_base_seed=seed_y1_i1,
    )
    assert updated == [settings_yaml]
    loaded = yaml.safe_load(settings_yaml.read_text(encoding="utf-8"))
    assert loaded["households_sample_size"] == 250
    assert loaded["rng_base_seed"] == seed_y1_i1


def test_subsample_restore_cars_and_postprocess_merge_and_beam_staging(
    tmp_path: Path,
) -> None:
    # 1. restore_atlas_household_cars allows subsample when allow_subsample=True
    hh_in = tmp_path / "households_in.csv"
    pd.DataFrame({"household_id": [1, 2, 3], "cars": [1, 2, 0]}).to_csv(
        hh_in, index=False
    )
    hh_out = tmp_path / "final_households.parquet"
    pd.DataFrame({"household_id": [2], "cars": [99]}).set_index(
        "household_id"
    ).to_parquet(hh_out)

    with pytest.raises(ValueError, match="exact household-id coverage"):
        restore_atlas_household_cars(
            households_output_path=hh_out,
            households_input_path=hh_in,
            allow_subsample=False,
        )

    restore_atlas_household_cars(
        households_output_path=hh_out,
        households_input_path=hh_in,
        allow_subsample=True,
    )
    restored = pd.read_parquet(hh_out)
    assert restored.loc[2, "cars"] == 2

    # 2. ActivitysimPostprocessor merges households/persons/tours/trips onto prior
    # full-population tables while leaving beam_plans_asim_out subsampled.
    prior_dir = tmp_path / "prior"
    prior_dir.mkdir()
    pd.DataFrame({"household_id": [1, 2], "income": [100, 200]}).set_index(
        "household_id"
    ).to_parquet(prior_dir / "households.parquet")
    pd.DataFrame(
        {"person_id": [10, 20], "household_id": [1, 2], "age": [30, 40]}
    ).set_index("person_id").to_parquet(prior_dir / "persons.parquet")
    pd.DataFrame(
        {"tour_id": [100, 200], "household_id": [1, 2], "purpose": ["work", "shop"]}
    ).set_index("tour_id").to_parquet(prior_dir / "tours.parquet")
    pd.DataFrame(
        {
            "trip_id": [1000, 2000],
            "household_id": [1, 2],
            "mode": ["DRIVEALONE", "WALK"],
        }
    ).set_index("trip_id").to_parquet(prior_dir / "trips.parquet")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame({"household_id": [2], "income": [250]}).set_index(
        "household_id"
    ).to_parquet(raw_dir / "final_households.parquet")
    pd.DataFrame({"person_id": [20], "household_id": [2], "age": [41]}).set_index(
        "person_id"
    ).to_parquet(raw_dir / "final_persons.parquet")
    pd.DataFrame(
        {"tour_id": [201], "household_id": [2], "purpose": ["escort"]}
    ).set_index("tour_id").to_parquet(raw_dir / "final_tours.parquet")
    pd.DataFrame({"trip_id": [2001], "household_id": [2], "mode": ["BIKE"]}).set_index(
        "trip_id"
    ).to_parquet(raw_dir / "final_trips.parquet")
    pd.DataFrame(
        {"person_id": [20], "planindex": [0], "activity": ["home"]}
    ).to_parquet(raw_dir / "final_plans.parquet", index=False)

    asim_out_dir = tmp_path / "asim_out"
    asim_data_dir = tmp_path / "asim_data"
    asim_out_dir.mkdir()
    asim_data_dir.mkdir()
    (asim_data_dir / "households.csv").write_text("household_id\n1\n2\n")
    (asim_data_dir / "persons.csv").write_text("person_id\n10\n20\n")
    (asim_data_dir / "land_use.csv").write_text("TAZ\n1\n")

    settings = SimpleNamespace(
        run=SimpleNamespace(
            models=SimpleNamespace(land_use=None, vehicle_ownership=None)
        ),
        land_use_enabled=False,
        vehicle_ownership_model_enabled=False,
        activitysim=SimpleNamespace(
            replan_hh_samp_size=1,
            output_tables={
                "tables": ["households", "persons", "tours", "trips", "plans"]
            },
        ),
    )
    scope = StepScope(
        start_year=2020,
        year=2020,
        forecast_year=2020,
        iteration=1,
        full_settings=settings,
    )
    workspace = SimpleNamespace(
        get_asim_output_dir=lambda: str(asim_out_dir),
        get_asim_mutable_data_dir=lambda: str(asim_data_dir),
    )
    raw_outputs = ActivitySimRunOutputs(
        output_dir=raw_dir,
        raw_outputs={
            "households_asim_out": raw_dir / "final_households.parquet",
            "persons_asim_out": raw_dir / "final_persons.parquet",
            "tours_asim_out": raw_dir / "final_tours.parquet",
            "trips_asim_out": raw_dir / "final_trips.parquet",
            "beam_plans_asim_out": raw_dir / "final_plans.parquet",
        },
    )
    post_out = ActivitysimPostprocessor("activitysim", scope).postprocess(
        raw_outputs,
        workspace,  # type: ignore[arg-type]
        prior_demand_outputs={
            "households_asim_out": str(prior_dir / "households.parquet"),
            "persons_asim_out": str(prior_dir / "persons.parquet"),
            "tours_asim_out": str(prior_dir / "tours.parquet"),
            "trips_asim_out": str(prior_dir / "trips.parquet"),
        },
    )

    merged_hh = pd.read_parquet(post_out.processed_outputs["households_asim_out"])
    assert sorted(merged_hh.index.tolist()) == [1, 2]
    assert merged_hh.loc[1, "income"] == 100
    assert merged_hh.loc[2, "income"] == 250

    merged_tours = pd.read_parquet(post_out.processed_outputs["tours_asim_out"])
    assert sorted(merged_tours.index.tolist()) == [100, 201]

    subsampled_plans = pd.read_parquet(
        post_out.processed_outputs["beam_plans_asim_out"]
    )
    assert subsampled_plans["person_id"].tolist() == [20]

    # 3. Verify merge_replanned_asim_files handles full-pop persons + subsampled plans
    beam_dir = tmp_path / "beam_exchange"
    beam_dir.mkdir()
    pd.DataFrame({"household_id": [1, 2], "income": [100, 200]}).set_index(
        "household_id"
    ).to_parquet(beam_dir / "households.parquet")
    pd.DataFrame(
        {"person_id": [10, 20], "household_id": [1, 2], "age": [30, 40]}
    ).set_index("person_id").to_parquet(beam_dir / "persons.parquet")
    pd.DataFrame(
        {
            "person_id": [10, 20],
            "planindex": [0, 0],
            "planselected": [True, True],
            "planscore": [1.0, 1.0],
        }
    ).to_parquet(beam_dir / "plans.parquet", index=False)

    beam_settings = SimpleNamespace(
        activitysim=SimpleNamespace(replan_hh_samp_size=1),
        beam=SimpleNamespace(
            max_plans_memory=2,
            new_plan_selection_policy="force_new",
            new_plan_adoption_rate=1.0,
        ),
    )
    records = merge_replanned_asim_files(
        asim_file_paths={
            "households": (
                str(post_out.processed_outputs["households_asim_out"]),
                None,
            ),
            "persons": (str(post_out.processed_outputs["persons_asim_out"]), None),
            "beam_plans": (
                str(post_out.processed_outputs["beam_plans_asim_out"]),
                None,
            ),
        },
        file_format="parquet",
        workspace=workspace,
        resolve_beam_exchange_scenario_folder_fn=lambda _ws: str(beam_dir),
        format_specific_output_records_fn=lambda *_args, **_kwargs: [],
        settings=beam_settings,
        state=SimpleNamespace(current_year=2020, current_inner_iter=1),
    )
    assert records == []
    final_plans = pd.read_parquet(beam_dir / "plans.parquet")
    # Person 10 was NOT replanned, so should still have only 1 plan
    assert len(final_plans.loc[final_plans["person_id"] == 10]) == 1
    # Person 20 WAS replanned, so should have 2 plans (historical + new)
    assert len(final_plans.loc[final_plans["person_id"] == 20]) == 2
