from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pilates.config import UrbanSimConfig, UrbanSimVacancyPolicyConfig
from pilates.workflows.consist_metadata import build_urbansim_identity_config


def _minimal_urbansim_config_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "local_data_input_folder": "pilates/urbansim/data/",
        "local_mutable_data_folder": "urbansim/data/",
        "client_base_folder": "/base/demos_urbansim",
        "client_data_folder": "/base/demos_urbansim/data/",
        "input_file_template": "custom_mpo_{region_id}_model_data.h5",
        "input_file_template_year": "custom_mpo_{region_id}_model_data_{start_year}.h5",
        "output_file_template": "model_data_{year}.h5",
        "command_template": "-r {0} -i {1} -y {2} -f {3} -t {4}",
        "region_mappings": {"region_to_region_id": {"sfbay": "06197001"}},
    }
    base.update(overrides)
    return base


def test_vacancy_policy_defaults_precompensate_container_multiplier() -> None:
    policy = UrbanSimVacancyPolicyConfig()

    assert policy.enabled is True
    assert policy.target_vacancy_rate == pytest.approx(0.07)
    assert policy.container_vacancy_multiplier == pytest.approx(1.15)
    assert policy.effective_input_vacancy_rate == pytest.approx(0.07 / 1.15)
    assert (
        policy.effective_input_vacancy_rate * policy.container_vacancy_multiplier
        == pytest.approx(0.07)
    )
    assert policy.max_tolerated_vacancy_rate is None
    assert policy.drop_unplaced_units is True
    assert policy.preserve_year_built_through is None
    assert policy.random_seed == 42


def test_vacancy_policy_rejects_deadband_below_effective_input_rate() -> None:
    with pytest.raises(ValueError, match="max_tolerated_vacancy_rate"):
        UrbanSimVacancyPolicyConfig(
            target_vacancy_rate=0.07,
            container_vacancy_multiplier=1.15,
            max_tolerated_vacancy_rate=0.05,
        )


def test_urbansim_config_attaches_default_vacancy_policy_and_allows_overrides() -> None:
    default_cfg = UrbanSimConfig.model_validate(_minimal_urbansim_config_dict())
    assert default_cfg.vacancy_policy == UrbanSimVacancyPolicyConfig()

    custom_cfg = UrbanSimConfig.model_validate(
        _minimal_urbansim_config_dict(
            vacancy_policy={
                "target_vacancy_rate": 0.06,
                "container_vacancy_multiplier": 1.0,
                "drop_unplaced_units": False,
            }
        )
    )
    assert custom_cfg.vacancy_policy.target_vacancy_rate == pytest.approx(0.06)
    assert custom_cfg.vacancy_policy.effective_input_vacancy_rate == pytest.approx(0.06)
    assert custom_cfg.vacancy_policy.drop_unplaced_units is False


def test_build_urbansim_identity_config_tracks_vacancy_policy_and_handles_mocks() -> (
    None
):
    cfg_a = UrbanSimConfig.model_validate(_minimal_urbansim_config_dict())
    cfg_b = UrbanSimConfig.model_validate(
        _minimal_urbansim_config_dict(vacancy_policy={"target_vacancy_rate": 0.05})
    )

    ident_a = build_urbansim_identity_config(SimpleNamespace(urbansim=cfg_a))  # type: ignore[arg-type]
    ident_b = build_urbansim_identity_config(SimpleNamespace(urbansim=cfg_b))  # type: ignore[arg-type]

    assert ident_a["vacancy_policy"] == cfg_a.vacancy_policy.model_dump()
    assert ident_a["vacancy_policy"] != ident_b["vacancy_policy"]

    mock_usim = MagicMock()
    mock_usim.command_template = "run"
    mock_usim.input_file_template = "in_{region_id}.h5"
    mock_usim.input_file_template_year = "in_{year}.h5"
    mock_usim.output_file_template = "out_{year}.h5"
    mock_usim.region_id = "06197001"
    mock_usim.admission = None
    mock_ident = build_urbansim_identity_config(SimpleNamespace(urbansim=mock_usim))  # type: ignore[arg-type]
    json.dumps(mock_ident)
    assert mock_ident["vacancy_policy"] == UrbanSimVacancyPolicyConfig().model_dump()


def test_clamp_preserves_block_occupancy_floor_and_base_stock() -> None:
    import pandas as pd

    from pilates.urbansim.vacancy import clamp_residential_units_table

    # Block A: overcrowded (10 households, 8 base units -> all 8 must survive!)
    # Block B: exact fit (20 households, 20 base units -> all 20 must survive!)
    # Block C: 30 households, 32 base units (2015) + 200 synthetic units (100 in 2029, 100 in 2041)
    # Block D: empty block (0 households), 5 base units (2010) + 100 synthetic units (2041)
    # Plus 50 unplaced units (block_id == "-1")
    hh_blocks = (
        ["060010001001001"] * 10 + ["060010001001002"] * 20 + ["060850002001001"] * 30
    )
    households_df = pd.DataFrame(
        {"block_id": hh_blocks},
        index=pd.Index(range(1, len(hh_blocks) + 1), name="household_id"),
    )

    unit_rows: list[dict[str, object]] = []
    for _ in range(8):
        unit_rows.append(
            {
                "block_id": "060010001001001",
                "lcm_county_id": "06001",
                "year_built": 2010,
            }
        )
    for _ in range(20):
        unit_rows.append(
            {
                "block_id": "060010001001002",
                "lcm_county_id": "06001",
                "year_built": 2012,
            }
        )
    for _ in range(32):
        unit_rows.append(
            {
                "block_id": "060850002001001",
                "lcm_county_id": "06085",
                "year_built": 2015,
            }
        )
    for _ in range(100):
        unit_rows.append(
            {
                "block_id": "060850002001001",
                "lcm_county_id": "06085",
                "year_built": 2029,
            }
        )
    for _ in range(100):
        unit_rows.append(
            {
                "block_id": "060850002001001",
                "lcm_county_id": "06085",
                "year_built": 2041,
            }
        )
    for _ in range(5):
        unit_rows.append(
            {
                "block_id": "060850002001002",
                "lcm_county_id": "06085",
                "year_built": 2010,
            }
        )
    for _ in range(100):
        unit_rows.append(
            {
                "block_id": "060850002001002",
                "lcm_county_id": "06085",
                "year_built": 2041,
            }
        )
    for _ in range(50):
        unit_rows.append({"block_id": "-1", "lcm_county_id": "-1", "year_built": 2041})

    units_df = pd.DataFrame(
        unit_rows,
        index=pd.Index(range(1000, 1000 + len(unit_rows)), name="unit_id"),
    )

    policy = UrbanSimVacancyPolicyConfig(
        target_vacancy_rate=0.10,
        container_vacancy_multiplier=1.0,
    )
    cleaned, report = clamp_residential_units_table(
        units_df,
        households_df,
        policy=policy,
        preserve_year_cutoff=2017,
        context_year=2041,
    )

    assert report.modified is True
    assert report.dropped_unplaced == 50
    assert (cleaned["block_id"] == "-1").sum() == 0

    # Target units for 60 households at 10% vacancy = round(60 / 0.9) = 67 units
    assert len(cleaned) == 67

    # Block occupancy floor: min(U_b, H_b) preserved on every populated block
    counts_by_block = cleaned["block_id"].value_counts()
    assert counts_by_block["060010001001001"] == 8
    assert counts_by_block["060010001001002"] == 20
    assert counts_by_block["060850002001001"] >= 30

    # All 65 base-year units (8 + 20 + 32 + 5 <= 67!) are 100% preserved!
    assert (cleaned["year_built"] <= 2017).sum() == 65
    assert report.dropped_base_vacant == 0
    # 2 surviving synthetic units split proportionally across Block C (200 surplus -> 1 kept,
    # strictly from older 2029 vintage rather than 2041) and Block D (100 surplus -> 1 kept).
    surviving_synthetic = cleaned[cleaned["year_built"] > 2017]
    assert len(surviving_synthetic) == 2
    block_c_synth = surviving_synthetic[
        surviving_synthetic["block_id"] == "060850002001001"
    ]
    assert len(block_c_synth) == 1
    assert int(block_c_synth["year_built"].iloc[0]) == 2029


def test_clamp_distributes_excess_proportionally_across_blocks_and_is_deterministic() -> (
    None
):
    import pandas as pd

    from pilates.urbansim.vacancy import clamp_residential_units_table

    # Two counties/blocks with identical household & synthetic excess counts:
    # Alameda block (06001...) and Santa Clara block (06085...), each with 100 HH and 500 units.
    hh_df = pd.DataFrame(
        {
            "block_id": ["060010001001000"] * 100 + ["060850001001000"] * 100,
        }
    )
    units_df = pd.DataFrame(
        {
            "block_id": ["060010001001000"] * 500 + ["060850001001000"] * 500,
            "lcm_county_id": ["06001"] * 500 + ["06085"] * 500,
            "year_built": ([2010] * 100 + [2035] * 400) * 2,
        },
        index=pd.Index(range(1000), name="unit_id"),
    )
    policy = (
        UrbanSimVacancyPolicyConfig()
    )  # 0.07 / 1.15 ≈ 6.087% -> round(200 / (1 - 0.06087)) = 213 units

    cleaned_1, report_1 = clamp_residential_units_table(
        units_df, hh_df, policy=policy, preserve_year_cutoff=2017, context_year=2035
    )
    cleaned_2, _ = clamp_residential_units_table(
        units_df, hh_df, policy=policy, preserve_year_cutoff=2017, context_year=2035
    )

    # Exact determinism
    assert cleaned_1.index.tolist() == cleaned_2.index.tolist()
    assert report_1.final_vacancy * 1.15 == pytest.approx(0.07, abs=0.005)

    # Proportional across the two counties (213 split into 106 and 107, NOT 0 and 213!)
    county_counts = cleaned_1["lcm_county_id"].value_counts()
    assert abs(int(county_counts["06001"]) - int(county_counts["06085"])) <= 1


def test_clamp_drops_unplaced_units_even_below_vacancy_cap_when_enabled() -> None:
    import pandas as pd

    from pilates.urbansim.vacancy import clamp_residential_units_table

    hh_df = pd.DataFrame({"block_id": ["060010001001000"] * 96})
    units_df = pd.DataFrame(
        {
            "block_id": ["060010001001000"] * 98 + ["-1", "060010001001000"],
            "lcm_county_id": ["06001"] * 98 + ["06001", "-1"],
            "year_built": [2015] * 98 + [2023, 2023],
        }
    )
    # Raw vacancy is 4% (below ~6.09% cap), but 2 rows are unplaced (-1 block or -1 county)
    cleaned_drop, report_drop = clamp_residential_units_table(
        units_df,
        hh_df,
        policy=UrbanSimVacancyPolicyConfig(drop_unplaced_units=True),
        preserve_year_cutoff=2017,
    )
    assert report_drop.modified is True
    assert report_drop.dropped_unplaced == 2
    assert len(cleaned_drop) == 98

    cleaned_keep, report_keep = clamp_residential_units_table(
        units_df,
        hh_df,
        policy=UrbanSimVacancyPolicyConfig(drop_unplaced_units=False),
        preserve_year_cutoff=2017,
    )
    assert report_keep.modified is False
    assert len(cleaned_keep) == 100


def test_sanitize_urbansim_datastore_file_compacts_h5_and_ignores_byte_stubs(
    tmp_path,
) -> None:
    from pathlib import Path
    import pandas as pd

    from pilates.urbansim.vacancy import (
        sanitize_urbansim_datastore_file,
        summarize_urbansim_housing_stock,
    )

    stub_path = Path(tmp_path) / "stub.h5"
    stub_path.write_bytes(b"bound datastore")
    settings = SimpleNamespace(
        run=SimpleNamespace(start_year=2017),
        urbansim=SimpleNamespace(vacancy_policy=UrbanSimVacancyPolicyConfig()),
    )
    assert sanitize_urbansim_datastore_file(stub_path, settings=settings) is None
    assert summarize_urbansim_housing_stock(stub_path) is None
    assert stub_path.read_bytes() == b"bound datastore"

    h5_path = Path(tmp_path) / "bloated.h5"
    hh_df = pd.DataFrame({"block_id": ["060010001001000"] * 500})
    bloated_units = pd.DataFrame(
        {
            "block_id": ["060010001001000"] * 500 + ["-1"] * 250_000,
            "lcm_county_id": ["06001"] * 500 + ["-1"] * 250_000,
            "year_built": [2015] * 500 + [2041] * 250_000,
            "ACS_18_rent": [2500.0] * 250_500,
        },
        index=pd.Index(range(250_500), name="unit_id"),
    )
    static_jobs = pd.DataFrame(
        {"block_id": ["060010001001000"] * 10, "sector_id": ["1"] * 10}
    )
    with pd.HDFStore(str(h5_path), mode="w") as store:
        store["households"] = hh_df
        store["residential_units"] = bloated_units
        store["jobs"] = static_jobs

    bloated_size = h5_path.stat().st_size
    report = sanitize_urbansim_datastore_file(
        h5_path, settings=settings, context_year=2041
    )
    assert report is not None and report.modified is True
    compacted_size = h5_path.stat().st_size
    assert compacted_size < bloated_size * 0.5

    with pd.HDFStore(str(h5_path), mode="r") as store:
        assert len(store["jobs"]) == 10
        assert len(store["residential_units"]) == 500

    # Second call is an idempotent no-op that does not rewrite the file
    mtime_ns = h5_path.stat().st_mtime_ns
    second_report = sanitize_urbansim_datastore_file(
        h5_path, settings=settings, context_year=2041
    )
    assert second_report is not None and second_report.modified is False
    assert h5_path.stat().st_mtime_ns == mtime_ns


def test_clamp_falls_back_to_tier_b_base_stock_and_aligns_14_digit_geoids() -> None:
    import pandas as pd

    from pilates.urbansim.vacancy import clamp_residential_units_table

    # Households have 14-digit numeric strings missing leading '0' ("60010001001000"),
    # while units have 15-char strings ("060010001001000") and ONLY base-year stock (2010).
    hh_df = pd.DataFrame({"block_id": ["60010001001000"] * 50})
    units_df = pd.DataFrame(
        {
            "block_id": ["060010001001000"] * 60 + ["060010001001009"] * 140,
            "lcm_county_id": ["06001"] * 200,
            "year_built": [2010] * 200,
        }
    )
    policy = UrbanSimVacancyPolicyConfig(
        target_vacancy_rate=0.10, container_vacancy_multiplier=1.0
    )
    cleaned, report = clamp_residential_units_table(
        units_df, hh_df, policy=policy, preserve_year_cutoff=2017, context_year=2023
    )

    # round(50 / 0.9) = 56 total units, all dropped from Tier B while keeping >= 50 on block 1!
    assert len(cleaned) == 56
    assert report.dropped_synthetic_vacant == 0
    assert report.dropped_base_vacant == 144
    assert (cleaned["block_id"] == "060010001001000").sum() >= 50


def test_create_next_iter_usim_data_clamps_units_and_reads_external_output_store(
    tmp_path,
) -> None:
    from pathlib import Path
    import pandas as pd

    from pilates.urbansim.postprocessor import create_next_iter_usim_data

    mutable_dir = Path(tmp_path) / "mutable"
    mutable_dir.mkdir()
    external_dir = Path(tmp_path) / "external_run_output"
    external_dir.mkdir()

    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay", start_year=2017),
        urbansim=SimpleNamespace(
            region_id="06197001",
            region_mappings={},
            input_file_template="custom_mpo_{region_id}_model_data.h5",
            output_file_template="model_data_{year}.h5",
            vacancy_policy=UrbanSimVacancyPolicyConfig(
                target_vacancy_rate=0.07,
                container_vacancy_multiplier=1.15,
            ),
        ),
    )

    # Base input store in mutable_dir has static 'blocks' table
    base_input_path = mutable_dir / "custom_mpo_06197001_model_data.h5"
    with pd.HDFStore(str(base_input_path), mode="w") as store:
        store["households"] = pd.DataFrame({"block_id": ["060010001001000"] * 100})
        store["residential_units"] = pd.DataFrame(
            {"block_id": ["060010001001000"] * 105, "year_built": [2015] * 105}
        )
        store["blocks"] = pd.DataFrame({"block_id": ["060010001001000"]})

    # External output store (NOT inside mutable_dir!) has bloated /2023/residential_units
    external_output_path = external_dir / "model_data_2023.h5"
    with pd.HDFStore(str(external_output_path), mode="w") as store:
        store["2023/households"] = pd.DataFrame({"block_id": ["060010001001000"] * 100})
        store["2023/residential_units"] = pd.DataFrame(
            {
                "block_id": ["060010001001000"] * 105
                + ["060010001001000"] * 400
                + ["-1"] * 50,
                "lcm_county_id": ["06001"] * 505 + ["-1"] * 50,
                "year_built": [2015] * 105 + [2023] * 450,
            }
        )

    result = create_next_iter_usim_data(
        settings,
        2023,
        str(mutable_dir),
        output_store_path=str(external_output_path),
    )
    merged_path = result["usim_input_merged_2023"]
    with pd.HDFStore(str(merged_path), mode="r") as store:
        merged_units = store["residential_units"]
        assert "blocks" in [k.lstrip("/") for k in store.keys()]

    # 100 households at 0.07 / 1.15 ≈ 6.087% -> round(100 / 0.93913) = 106 units!
    assert len(merged_units) == 106
    assert (merged_units["block_id"] == "-1").sum() == 0

    # Missing input_store_path raises FileNotFoundError instead of returning None
    merged_path.unlink()
    with pytest.raises(FileNotFoundError, match="Input store path"):
        create_next_iter_usim_data(
            settings,
            2029,
            str(mutable_dir),
            output_store_path=str(external_output_path),
        )


def test_activitysim_create_usim_input_data_clamps_population_source_units(
    tmp_path,
) -> None:
    from pathlib import Path
    import pandas as pd

    from pilates.activitysim.postprocessor import create_usim_input_data

    mutable_dir = Path(tmp_path) / "usim_mutable"
    mutable_dir.mkdir()

    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay", start_year=2017),
        urbansim=SimpleNamespace(
            region_id="06197001",
            region_mappings={"region_to_region_id": {"sfbay": "06197001"}},
            input_file_template="custom_mpo_{region_id}_model_data.h5",
            output_file_template="model_data_{year}.h5",
            vacancy_policy=UrbanSimVacancyPolicyConfig(
                target_vacancy_rate=0.07,
                container_vacancy_multiplier=1.15,
            ),
        ),
    )
    state = SimpleNamespace(forecast_year=2023)

    current_input = mutable_dir / "custom_mpo_06197001_model_data.h5"
    with pd.HDFStore(str(current_input), mode="w") as store:
        store["households"] = pd.DataFrame({"block_id": ["060010001001000"] * 100})
        store["residential_units"] = pd.DataFrame(
            {"block_id": ["060010001001000"] * 106, "year_built": [2015] * 106}
        )
        store["blocks"] = pd.DataFrame({"block_id": ["060010001001000"]})

    # population_source still carries raw un-clamped /2023/residential_units (600 units!)
    pop_source = mutable_dir / "model_data_2023_population_source.h5"
    with pd.HDFStore(str(pop_source), mode="w") as store:
        store["2023/households"] = pd.DataFrame({"block_id": ["060010001001000"] * 100})
        store["2023/residential_units"] = pd.DataFrame(
            {
                "block_id": ["060010001001000"] * 500 + ["-1"] * 100,
                "lcm_county_id": ["06001"] * 500 + ["-1"] * 100,
                "year_built": [2015] * 105 + [2023] * 495,
            }
        )

    asim_hh = pd.DataFrame({"block_id": ["060010001001000"] * 100})
    asim_persons = pd.DataFrame({"household_id": list(range(100))})

    out_path, key = create_usim_input_data(
        settings=settings,
        state=state,
        asim_output_dict={"households": asim_hh, "persons": asim_persons},
        tables_updated_by_asim=["households", "persons"],
        asim_source_paths=[],
        current_input_store_path=str(current_input),
        population_source_store_path=str(pop_source),
    )

    assert key == "usim_datastore_h5"
    with pd.HDFStore(out_path, mode="r") as store:
        units_after = store["residential_units"]
    assert len(units_after) == 106
    assert (units_after["block_id"] == "-1").sum() == 0


def test_stage_urbansim_workspace_clamps_h5_and_skips_redundant_base_omx_copy(
    tmp_path,
    monkeypatch,
) -> None:
    from pathlib import Path
    import shutil
    import pandas as pd

    from pilates.urbansim.preprocessor import stage_urbansim_run_workspace

    source_dir = Path(tmp_path) / "usim-source"
    source_dir.mkdir()
    for fname in (
        "hsize_ct_06197001.csv",
        "income_rates_06197001.csv",
        "relmap_06197001.csv",
        "schools_2010.csv",
        "blocks_school_districts_2010.csv",
    ):
        (source_dir / fname).write_text("col\n1\n", encoding="utf-8")

    beam_skims = Path(tmp_path) / "beam-source" / "sfbay" / "skims.omx"
    beam_skims.parent.mkdir(parents=True)
    beam_skims.write_text("static-base-skims", encoding="utf-8")

    final_skims = Path(tmp_path) / "beam-out" / "final_skims.omx"
    final_skims.parent.mkdir(parents=True)
    final_skims.write_text("updated-beam-skims", encoding="utf-8")

    zones = Path(tmp_path) / "geo" / "zones.geojson"
    zones.parent.mkdir()
    zones.write_text("{}", encoding="utf-8")

    bound_h5 = Path(tmp_path) / "bound" / "bloated.h5"
    bound_h5.parent.mkdir()
    with pd.HDFStore(str(bound_h5), mode="w") as store:
        store["households"] = pd.DataFrame({"block_id": ["060010001001000"] * 100})
        store["residential_units"] = pd.DataFrame(
            {
                "block_id": ["060010001001000"] * 400 + ["-1"] * 50,
                "year_built": [2015] * 105 + [2041] * 345,
            }
        )

    # Notice region_mappings is empty: exercises urbansim.region_id fallback!
    settings = SimpleNamespace(
        run=SimpleNamespace(
            region="sfbay",
            start_year=2017,
            models=SimpleNamespace(travel="beam"),
        ),
        beam=SimpleNamespace(local_input_folder=str(Path(tmp_path) / "beam-source")),
        shared=SimpleNamespace(
            skims=SimpleNamespace(fname="skims.omx"),
            geography=SimpleNamespace(
                zones=SimpleNamespace(
                    zone_type="taz",
                    source_file=str(zones),
                    canonical_id_col="zone_id",
                    activitysim_index_col="TAZ",
                    source_crs="EPSG:4326",
                ),
                alternative_zones=None,
            ),
        ),
        activitysim=None,
        urbansim=SimpleNamespace(
            region_id="06197001",
            region_mappings={},
            local_data_input_folder=str(source_dir),
            input_file_template="custom_mpo_{region_id}_model_data.h5",
            vacancy_policy=UrbanSimVacancyPolicyConfig(),
        ),
    )

    mutable_dir = Path(tmp_path) / "run" / "urbansim" / "data"
    workspace = SimpleNamespace(
        full_path=str(Path(tmp_path) / "run"),
        get_usim_mutable_data_dir=lambda: str(mutable_dir),
        get_beam_mutable_data_dir=lambda: str(Path(tmp_path) / "run" / "beam"),
    )
    state = SimpleNamespace(current_year=2023, start_year=2017, iteration=0)
    monkeypatch.setattr(
        "pilates.utils.zone_utils.get_block_to_zone_mapping",
        lambda *_a, **_k: {"060010001001000": "1"},
    )

    copied_sources: list[Path] = []
    real_copy2 = shutil.copy2

    def _spy_copy2(src, dst, *args, **kwargs):
        copied_sources.append(Path(src))
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", _spy_copy2)

    stage_urbansim_run_workspace(
        settings=settings,
        state=state,
        workspace=workspace,
        usim_datastore_h5=bound_h5,
        final_skims_omx=final_skims,
    )

    # Base skims was NOT redundantly copied when final_skims_omx was provided!
    assert beam_skims not in copied_sources
    assert final_skims in copied_sources
    assert (mutable_dir / "skims_mpo_06197001.omx").read_text(
        encoding="utf-8"
    ) == "updated-beam-skims"

    staged_h5 = mutable_dir / "custom_mpo_06197001_model_data.h5"
    with pd.HDFStore(str(staged_h5), mode="r") as store:
        assert len(store["residential_units"]) == 106


def test_create_next_iter_usim_data_preserves_input_on_failed_merge_and_retries_cleanly(
    tmp_path,
) -> None:
    from pathlib import Path
    import pandas as pd

    from pilates.urbansim.postprocessor import create_next_iter_usim_data

    mutable_dir = Path(tmp_path) / "mutable"
    mutable_dir.mkdir()

    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay", start_year=2017),
        urbansim=SimpleNamespace(
            region_id="06197001",
            region_mappings={},
            input_file_template="custom_mpo_{region_id}_model_data.h5",
            output_file_template="model_data_{year}.h5",
            vacancy_policy=UrbanSimVacancyPolicyConfig(),
        ),
    )

    base_input_path = mutable_dir / "custom_mpo_06197001_model_data.h5"
    with pd.HDFStore(str(base_input_path), mode="w") as store:
        store["households"] = pd.DataFrame({"block_id": ["060010001001000"] * 10})
        store["residential_units"] = pd.DataFrame(
            {"block_id": ["060010001001000"] * 10, "year_built": [2015] * 10}
        )
        store["blocks"] = pd.DataFrame({"block_id": ["060010001001000"]})

    # First attempt fails because output_store_path is missing/corrupt
    corrupt_output = Path(tmp_path) / "corrupt_output.h5"
    corrupt_output.write_bytes(b"not a valid hdf5 file")
    with pytest.raises(Exception):
        create_next_iter_usim_data(
            settings,
            2023,
            str(mutable_dir),
            output_store_path=str(corrupt_output),
        )

    # Original input_store_path must still exist intact (NOT replaced by empty file!)
    assert base_input_path.is_file()
    with pd.HDFStore(str(base_input_path), mode="r") as store:
        assert "blocks" in [k.lstrip("/") for k in store.keys()]

    # Subsequent retry with valid output succeeds and preserves static 'blocks'
    valid_output = Path(tmp_path) / "model_data_2023.h5"
    with pd.HDFStore(str(valid_output), mode="w") as store:
        store["2023/households"] = pd.DataFrame({"block_id": ["060010001001000"] * 10})
        store["2023/residential_units"] = pd.DataFrame(
            {"block_id": ["060010001001000"] * 50, "year_built": [2023] * 50}
        )

    res = create_next_iter_usim_data(
        settings,
        2023,
        str(mutable_dir),
        output_store_path=str(valid_output),
    )
    with pd.HDFStore(str(res["usim_input_merged_2023"]), mode="r") as store:
        assert "blocks" in [k.lstrip("/") for k in store.keys()]
        assert len(store["residential_units"]) == 11


def test_sanitize_urbansim_datastore_file_handles_year_scoped_and_dual_key_stores(
    tmp_path,
) -> None:
    from pathlib import Path
    import pandas as pd

    from pilates.urbansim.vacancy import sanitize_urbansim_datastore_file

    settings = SimpleNamespace(
        run=SimpleNamespace(start_year=2018),
        urbansim=SimpleNamespace(vacancy_policy=UrbanSimVacancyPolicyConfig()),
    )

    # Case 1: Year-scoped initial datastore (/2018/households, /2018/residential_units, no root)
    year_h5 = Path(tmp_path) / "custom_mpo_53199100_model_data_2018.h5"
    with pd.HDFStore(str(year_h5), mode="w") as store:
        store["2018/households"] = pd.DataFrame({"block_id": ["530330001001000"] * 100})
        store["2018/residential_units"] = pd.DataFrame(
            {
                "block_id": ["530330001001000"] * 300 + ["-1"] * 20,
                "year_built": [2015] * 105 + [2020] * 215,
            }
        )
        store["2018/blocks"] = pd.DataFrame({"block_id": ["530330001001000"]})

    report = sanitize_urbansim_datastore_file(
        year_h5, settings=settings, context_year=2018
    )
    assert report is not None and report.modified is True
    with pd.HDFStore(str(year_h5), mode="r") as store:
        assert len(store["/2018/residential_units"]) == 106
        assert "/2018/blocks" in store.keys()

    # Case 2: Dual-keyed store (both root /residential_units and /2018/residential_units)
    dual_h5 = Path(tmp_path) / "dual.h5"
    bloated_df = pd.DataFrame(
        {
            "block_id": ["530330001001000"] * 300,
            "year_built": [2015] * 105 + [2020] * 195,
        }
    )
    with pd.HDFStore(str(dual_h5), mode="w") as store:
        store["households"] = pd.DataFrame({"block_id": ["530330001001000"] * 100})
        store["residential_units"] = bloated_df
        store["2018/households"] = pd.DataFrame({"block_id": ["530330001001000"] * 100})
        store["2018/residential_units"] = bloated_df

    dual_report = sanitize_urbansim_datastore_file(
        dual_h5, settings=settings, context_year=2018
    )
    assert dual_report is not None and dual_report.modified is True
    with pd.HDFStore(str(dual_h5), mode="r") as store:
        assert len(store["/residential_units"]) == 106
        assert len(store["/2018/residential_units"]) == 106


def test_clamp_normalizes_float_block_ids_and_zfill_negative_sentinels() -> None:
    import pandas as pd

    from pilates.urbansim.vacancy import clamp_residential_units_table

    # 50 households on 15-char string block_id, while units have float64 60010001001000.0
    # plus ActivitySim .zfill(15) / .zfill(5) negative sentinels ("-00000000000001", "-0001").
    hh_df = pd.DataFrame({"block_id": ["060010001001000"] * 50})
    units_df = pd.DataFrame(
        {
            "block_id": [60010001001000.0] * 50
            + [60010001001099.0] * 500
            + ["-00000000000001"] * 10
            + ["060010001001099"] * 5,
            "lcm_county_id": ["06001"] * 550 + ["06001"] * 10 + ["-0001"] * 5,
            "year_built": [2015] * 50 + [2035] * 515,
        }
    )
    cleaned, report = clamp_residential_units_table(
        units_df,
        hh_df,
        policy=UrbanSimVacancyPolicyConfig(),
        preserve_year_cutoff=2017,
        context_year=2035,
    )
    assert report.dropped_unplaced == 15
    # All 50 occupied float-GEOID units on 060010001001000 MUST survive!
    surviving_on_occupied = cleaned[cleaned["block_id"] == 60010001001000.0]
    assert len(surviving_on_occupied) == 50


def test_consist_metadata_tracks_preserve_cutoff_and_activitysim_postprocess_policy(
    tmp_path,
) -> None:
    from pathlib import Path
    from consist.core.step_context import StepContext

    from pilates.config import ActivitySimConfig
    from pilates.workflows.consist_metadata import consist_step_meta

    (Path(tmp_path) / "activitysim" / "configs").mkdir(parents=True)
    asim_cfg = ActivitySimConfig(
        local_input_folder="in",
        local_mutable_data_folder="mut",
        local_output_folder="out",
        local_configs_folder="cfg",
        local_mutable_configs_folder="activitysim/configs",
        validation_folder="val",
        output_tables={"prefix": "final_", "tables": ["households"]},
        command_template="--run",
        final_plans_folder="plans",
    )
    usim_a = UrbanSimConfig.model_validate(
        _minimal_urbansim_config_dict(vacancy_policy={"target_vacancy_rate": 0.07})
    )
    usim_b = UrbanSimConfig.model_validate(
        _minimal_urbansim_config_dict(vacancy_policy={"target_vacancy_rate": 0.05})
    )

    ident_2017 = build_urbansim_identity_config(
        SimpleNamespace(run=SimpleNamespace(start_year=2017), urbansim=usim_a)  # type: ignore[arg-type]
    )
    ident_2020 = build_urbansim_identity_config(
        SimpleNamespace(run=SimpleNamespace(start_year=2020), urbansim=usim_a)  # type: ignore[arg-type]
    )
    assert ident_2017["vacancy_preserve_year_cutoff"] == 2017
    assert ident_2020["vacancy_preserve_year_cutoff"] == 2020

    meta = consist_step_meta("activitysim_postprocess")
    config_fn = meta["config"]

    settings_a = SimpleNamespace(
        run=SimpleNamespace(
            start_year=2017,
            models=SimpleNamespace(land_use="urbansim", vehicle_ownership=None),
        ),
        activitysim=asim_cfg,
        urbansim=usim_a,
    )
    settings_b = SimpleNamespace(
        run=SimpleNamespace(
            start_year=2017,
            models=SimpleNamespace(land_use="urbansim", vehicle_ownership=None),
        ),
        activitysim=asim_cfg,
        urbansim=usim_b,
    )
    ctx_a = StepContext(
        func_name="activitysim_postprocess",
        runtime_kwargs={"settings": settings_a, "workspace": str(tmp_path)},
    )
    ctx_b = StepContext(
        func_name="activitysim_postprocess",
        runtime_kwargs={"settings": settings_b, "workspace": str(tmp_path)},
    )
    assert (
        config_fn(ctx_a)["urbansim_vacancy_policy"]
        != config_fn(ctx_b)["urbansim_vacancy_policy"]
    )


def test_vacancy_policy_rejects_excessive_effective_input_rate_and_initial_source_uses_region_id(
    tmp_path,
) -> None:
    from pathlib import Path

    from pilates.urbansim.preprocessor import (
        resolve_urbansim_initial_datastore_source_path,
    )

    # target=0.2, multiplier=0.2 -> effective_input_vacancy_rate = 1.0 >= 0.95 -> rejected!
    with pytest.raises(ValueError, match="effective_input_vacancy_rate"):
        UrbanSimVacancyPolicyConfig(
            target_vacancy_rate=0.2,
            container_vacancy_multiplier=0.2,
        )

    # resolve_urbansim_initial_datastore_source_path works with urbansim.region_id alone
    data_dir = Path(tmp_path) / "usim_data"
    data_dir.mkdir()
    year_h5 = data_dir / "custom_mpo_06197001_model_data_2017.h5"
    year_h5.write_bytes(b"h5")

    settings = SimpleNamespace(
        run=SimpleNamespace(region="sfbay", start_year=2017),
        urbansim=SimpleNamespace(
            region_id="06197001",
            region_mappings={},
            local_data_input_folder=str(data_dir),
            input_file_template="custom_mpo_{region_id}_model_data.h5",
            input_file_template_year="custom_mpo_{region_id}_model_data_{start_year}.h5",
            admission=None,
        ),
    )
    assert resolve_urbansim_initial_datastore_source_path(settings) == year_h5
