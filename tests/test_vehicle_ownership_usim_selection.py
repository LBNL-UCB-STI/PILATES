from types import SimpleNamespace

import consist
import pytest
import pandas as pd

from pilates.atlas.postprocessor import resolve_atlas_usim_datastore_path
from pilates.workflows.orchestrator import (
    _validate_population_h5_for_activitysim_year,
)


def _settings(output_template: str = "model_data_{year}.h5") -> SimpleNamespace:
    return SimpleNamespace(
        urbansim=SimpleNamespace(output_file_template=output_template),
    )


def test_validate_population_h5_for_activitysim_year_rejects_root_only_forecast_h5(
    tmp_path,
):
    h5_path = tmp_path / "model_data_2021.h5"
    with pd.HDFStore(h5_path, mode="w") as store:
        for table_name in ("households", "persons", "jobs", "blocks"):
            store.put(f"/{table_name}", pd.DataFrame({"value": [1]}))

    with pytest.raises(KeyError, match="require_exact_year=True"):
        _validate_population_h5_for_activitysim_year(
            path=h5_path,
            year=2021,
            context="test",
        )


def test_validate_population_h5_for_activitysim_year_accepts_year_scoped_tables(
    tmp_path,
):
    h5_path = tmp_path / "model_data_2021.h5"
    with pd.HDFStore(h5_path, mode="w") as store:
        for table_name in ("households", "persons", "jobs", "blocks"):
            store.put(f"/2021/{table_name}", pd.DataFrame({"value": [1]}))

    _validate_population_h5_for_activitysim_year(
        path=h5_path,
        year=2021,
        context="test",
    )


def test_resolve_atlas_usim_datastore_path_accepts_artifact_like_explicit_value(
    tmp_path,
):
    usim_dir = tmp_path / "workspace" / "urbansim" / "data"
    usim_dir.mkdir(parents=True)
    explicit = usim_dir / "artifact_current.h5"
    explicit.write_text("", encoding="utf-8")

    workspace = SimpleNamespace(
        full_path=str(tmp_path / "workspace"),
        get_usim_mutable_data_dir=lambda: str(usim_dir),
    )
    state = SimpleNamespace(
        atlas_usim_datastore_h5=consist.Artifact(
            key="usim_datastore_h5",
            uri="workspace://urbansim/data/artifact_current.h5",
            driver="h5",
        ),
        forecast_year=2029,
        is_start_year=lambda: False,
    )

    resolved = resolve_atlas_usim_datastore_path(
        settings=_settings(output_template="model_data_{year}.h5"),
        state=state,
        workspace=workspace,
    )

    assert resolved == explicit


def test_select_atlas_datastore_prefers_multiyr_forecast_output_for_subyear(tmp_path):
    from types import SimpleNamespace

    from pilates.workflows.scope import StepScope
    from pilates.workflows.sim_state import LandUseState, SimState
    from pilates.workflows.steps.atlas import _resolve_atlas_datastore_target

    settings = SimpleNamespace(
        run=SimpleNamespace(
            start_year=2017,
            end_year=2023,
            models=SimpleNamespace(land_use="urbansim", vehicle_ownership="atlas"),
        ),
        urbansim=SimpleNamespace(
            input_file_template="input_data_for_{year}_outputs.h5",
            output_file_template="model_data_{year}.h5",
        ),
    )
    scope = StepScope(
        start_year=2017,
        year=2019,
        forecast_year=2019,
        main_forecast_year=2023,
    )
    workspace = SimpleNamespace(get_usim_mutable_data_dir=lambda: str(tmp_path))

    input_for_2023 = consist.Artifact(
        key="usim_datastore_h5",
        uri="workspace://urbansim/data/input_data_for_2023_outputs.h5",
        driver="h5",
    )
    model_2023 = consist.Artifact(
        key="usim_forecast_output",
        uri="workspace://urbansim/data/model_data_2023.h5",
        driver="h5",
    )
    pop_2017 = consist.Artifact(
        key="usim_population_source_h5",
        uri="workspace://urbansim/data/model_data_2017_population_source.h5",
        driver="h5",
    )
    sim_state = SimState(
        land_use=LandUseState(
            current_h5=input_for_2023,
            merged_h5=input_for_2023,
            forecast_output=model_2023,
            population_source=pop_2017,
        )
    )

    use_base, _dest, selected = _resolve_atlas_datastore_target(
        settings=settings,
        state=scope,
        workspace=workspace,
        sim_state=sim_state,
        for_postprocess=False,
    )

    assert use_base is False
    assert selected is model_2023
