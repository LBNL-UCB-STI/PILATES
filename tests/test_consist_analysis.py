from __future__ import annotations

from types import SimpleNamespace
import uuid

import consist

from pilates.utils.consist_analysis import (
    _prepare_linkstats_pca_artifact_index,
    _resolve_link_filter_reference_artifact_ids,
    assign_effective_beam_sub_iteration,
    build_archive_mounts,
    build_linkstats_hourly_pca_matrix,
    find_linkstats_artifacts,
    get_duckdb_health,
    parse_linkstats_facets_from_key,
    print_duckdb_health,
    summarize_linkstats_artifacts,
    summarize_linkstats_deltas,
    summarize_linkstats_traveltime_deltas,
    summarize_linkstats_traveltime_deltas_hourly_weighted,
)


def test_build_archive_mounts_sets_workspace_to_archive_dir(tmp_path):
    archive_run_dir = tmp_path / "archive-run"
    project_root = tmp_path / "project"
    output_root = tmp_path / "output"
    archive_run_dir.mkdir()
    project_root.mkdir()
    output_root.mkdir()

    mounts = build_archive_mounts(
        archive_run_dir=archive_run_dir,
        project_root=project_root,
        output_root=output_root,
    )

    assert mounts["workspace"] == str(archive_run_dir.resolve())
    assert mounts["beam_input"] == str((archive_run_dir / "beam" / "input").resolve())
    assert mounts["inputs"] == str(project_root.resolve())
    assert mounts["scratch"] == str(output_root.resolve())


def test_get_duckdb_health_reports_missing_file(tmp_path):
    missing = tmp_path / "missing.duckdb"
    info = get_duckdb_health(db_path=missing, probe_open=False)
    assert info["db_path"] == str(missing.resolve())
    assert info["db_exists"] is False
    assert info["wal_exists"] is False
    assert info["duckdb_open_seconds"] is None
    assert info["duckdb_open_error"] is None


def test_print_duckdb_health_without_open_probe(tmp_path, capsys):
    db_file = tmp_path / "test.duckdb"
    db_file.write_bytes(b"")
    info = print_duckdb_health(db_path=db_file, probe_open=False)
    output = capsys.readouterr().out
    assert "DuckDB health:" in output
    assert "DB exists: True" in output
    assert info["db_exists"] is True
    assert info["duckdb_open_seconds"] is None


def test_assign_effective_beam_sub_iteration_promotes_null_to_max_plus_one():
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 1,
                "beam_sub_iteration": 0,
            },
            {
                "run_id": "r1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 1,
                "beam_sub_iteration": 1,
            },
            {
                "run_id": "r1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 1,
                "beam_sub_iteration": None,
            },
            {
                "run_id": "r1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 2,
                "beam_sub_iteration": None,
            },
        ]
    )

    normalized = assign_effective_beam_sub_iteration(frame)
    ps1 = normalized[normalized["phys_sim_iteration"] == 1]
    assert sorted(
        ps1["beam_sub_iteration_effective"].dropna().astype(int).tolist()
    ) == [0, 1, 2]
    assert sorted(ps1["beam_sub_iteration_ordinal"].dropna().astype(int).tolist()) == [
        1,
        2,
        3,
    ]

    ps2 = normalized[normalized["phys_sim_iteration"] == 2]
    assert ps2["beam_sub_iteration_effective"].isna().all()


def test_prepare_linkstats_pca_artifact_index_orders_rows():
    import pandas as pd

    summary_df = pd.DataFrame(
        [
            {
                "artifact_id": "a3",
                "year": 2018,
                "iteration": 1,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 2,
                "key": "k3",
            },
            {
                "artifact_id": "a1",
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 1,
                "key": "k1",
            },
            {
                "artifact_id": "a2",
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 1,
                "phys_sim_iteration": 1,
                "key": "k2",
            },
        ]
    )

    index_df = _prepare_linkstats_pca_artifact_index(summary_df)
    assert index_df["artifact_id"].tolist() == ["a1", "a2", "a3"]
    assert index_df["observation_index"].tolist() == [0, 1, 2]


def test_resolve_link_filter_reference_artifact_ids():
    import pandas as pd

    artifact_index_df = pd.DataFrame({"artifact_id": ["a1", "a2", "a3"]})

    assert _resolve_link_filter_reference_artifact_ids(
        artifact_index_df,
        strategy="first",
    ) == ["a1"]
    assert _resolve_link_filter_reference_artifact_ids(
        artifact_index_df,
        strategy="last",
    ) == ["a3"]
    assert _resolve_link_filter_reference_artifact_ids(
        artifact_index_df,
        strategy="all",
    ) == ["a1", "a2", "a3"]


def test_build_linkstats_hourly_pca_matrix_validates_coverage():
    import pandas as pd
    import pytest

    summary_df = pd.DataFrame([{"artifact_id": "a1", "view_name": "v1"}])
    with pytest.raises(ValueError, match="volume_coverage"):
        _ = build_linkstats_hourly_pca_matrix(
            summary_df,
            tracker=object(),
            volume_coverage=1.5,
        )


def test_parse_linkstats_facets_parses_phys_sim_and_sub_iteration():
    parsed = parse_linkstats_facets_from_key(
        "linkstats_unmodified_parquet__y2018__i0__phys_sim_iter9__beam_sub_iter1"
    )
    assert parsed == {
        "artifact_family": "linkstats_unmodified_phys_sim_iter_parquet",
        "year": 2018,
        "iteration": 0,
        "phys_sim_iteration": 9,
        "beam_sub_iteration": 1,
    }


def test_parse_linkstats_facets_parses_linkstats_parquet_iteration_key():
    parsed = parse_linkstats_facets_from_key("linkstats_parquet_2018_0_sub1")
    assert parsed == {
        "artifact_family": "linkstats_parquet",
        "year": 2018,
        "iteration": 0,
        "beam_sub_iteration": 1,
    }


def test_find_linkstats_artifacts_falls_back_to_key_prefix(monkeypatch):
    artifact = consist.Artifact(
        id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        key="linkstats_unmodified_parquet__y2018__i0__phys_sim_iter1",
        uri="workspace://beam/beam_output/example.parquet",
        driver="parquet",
        run_id="run-1",
    )

    class _FakeTracker:
        def find_artifacts_by_params(self, **kwargs):
            assert kwargs.get("params")
            return []

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._find_artifacts_by_key_prefix",
        lambda *args, **kwargs: [artifact],
    )

    frame = find_linkstats_artifacts(
        _FakeTracker(),
        year=2018,
        iteration=0,
        artifact_family="linkstats_unmodified_phys_sim_iter_parquet",
    )
    assert len(frame) == 1
    assert frame.iloc[0]["key"] == artifact.key
    assert int(frame.iloc[0]["phys_sim_iteration"]) == 1
    assert frame.iloc[0]["facet_source"] == "key_parse"
    assert "parent_run_id" in frame.columns
    assert "header_run_id" in frame.columns


def test_find_linkstats_artifacts_prefers_artifact_kv_facets(tmp_path):
    artifact_id = "00000000-0000-0000-0000-000000000001"
    artifact = consist.Artifact(
        id=uuid.UUID(artifact_id),
        key="not_parseable_key_name",
        uri="workspace://beam/beam_output/example.parquet",
        driver="parquet",
        run_id="run-1",
    )

    class _FakeTracker:
        def __init__(self, rows):
            self._rows = rows

        def query_rows(self, query):
            return self._rows

        def find_artifacts_by_params(self, **kwargs):
            assert kwargs.get("params")
            return [artifact]

    rows = [
        (
            artifact_id,
            "artifact_family",
            "str",
            "linkstats_unmodified_phys_sim_iter_parquet",
            None,
            None,
            None,
        ),
        (artifact_id, "year", "int", None, 2018, None, None),
        (artifact_id, "iteration", "int", None, 0, None, None),
        (artifact_id, "phys_sim_iteration", "int", None, 3, None, None),
    ]
    tracker = _FakeTracker(rows)
    frame = find_linkstats_artifacts(
        tracker,
        year=2018,
        iteration=0,
        artifact_family="linkstats_unmodified_phys_sim_iter_parquet",
    )

    assert len(frame) == 1
    assert frame.iloc[0]["key"] == artifact.key
    assert int(frame.iloc[0]["phys_sim_iteration"]) == 3
    assert frame.iloc[0]["facet_source"] == "artifact_kv"
    assert "parent_run_id" in frame.columns
    assert "header_run_id" in frame.columns


def test_find_linkstats_artifacts_batches_kv_queries_for_multiple_artifacts():
    artifact_1_id = "00000000-0000-0000-0000-000000000001"
    artifact_2_id = "00000000-0000-0000-0000-000000000002"

    class _FakeTracker:
        def __init__(self, rows):
            self._rows = rows
            self.call_counter = {"count": 0}
            self.db = SimpleNamespace(call_counter=self.call_counter)
            self._artifacts = [
                consist.Artifact(
                    id=uuid.UUID(artifact_1_id),
                    key=f"not_parseable_key_{artifact_1_id}",
                    uri=f"workspace://beam/beam_output/{artifact_1_id}.parquet",
                    driver="parquet",
                    run_id="run-1",
                ),
                consist.Artifact(
                    id=uuid.UUID(artifact_2_id),
                    key=f"not_parseable_key_{artifact_2_id}",
                    uri=f"workspace://beam/beam_output/{artifact_2_id}.parquet",
                    driver="parquet",
                    run_id="run-1",
                ),
            ]

        def query_rows(self, query):
            self.call_counter["count"] += 1
            return self._rows

        def find_artifacts_by_params(self, **kwargs):
            assert kwargs.get("params")
            return self._artifacts

    rows = [
        (
            artifact_1_id,
            "artifact_family",
            "str",
            "linkstats_unmodified_phys_sim_iter_parquet",
            None,
            None,
            None,
        ),
        (artifact_1_id, "year", "int", None, 2018, None, None),
        (artifact_1_id, "iteration", "int", None, 0, None, None),
        (artifact_1_id, "phys_sim_iteration", "int", None, 1, None, None),
        (
            artifact_2_id,
            "artifact_family",
            "str",
            "linkstats_unmodified_phys_sim_iter_parquet",
            None,
            None,
            None,
        ),
        (artifact_2_id, "year", "int", None, 2018, None, None),
        (artifact_2_id, "iteration", "int", None, 0, None, None),
        (artifact_2_id, "phys_sim_iteration", "int", None, 2, None, None),
    ]
    tracker = _FakeTracker(rows)

    frame = find_linkstats_artifacts(
        tracker,
        year=2018,
        iteration=0,
        artifact_family="linkstats_unmodified_phys_sim_iter_parquet",
    )

    assert len(frame) == 2
    assert tracker.db.call_counter["count"] >= 1
    assert sorted(frame["phys_sim_iteration"].astype(int).tolist()) == [1, 2]


def test_summarize_linkstats_artifacts_uses_grouped_view_helpers(monkeypatch):
    class _FakeTracker:
        pass

    tracker = _FakeTracker()
    calls = []

    def _fake_create_grouped_view(*, tracker, artifacts_df, **kwargs):
        calls.append(("create_grouped", len(artifacts_df)))
        return "v_linkstats_grouped_test"

    def _fake_summarize_grouped(*, tracker, view_name, **kwargs):
        calls.append(
            ("summarize_grouped", view_name, kwargs.get("traveltime_weighting"))
        )
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "artifact_id": "a1",
                    "row_count": 10,
                    "distinct_links": 5,
                    "volume_sum": 100.0,
                    "vmt_miles": 6.2,
                    "traveltime_mean": 8.0,
                    "traveltime_p95": 12.0,
                }
            ]
        )

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._create_linkstats_grouped_view",
        _fake_create_grouped_view,
    )
    monkeypatch.setattr(
        "pilates.utils.consist_analysis._summarize_linkstats_grouped_view",
        _fake_summarize_grouped,
    )

    import pandas as pd

    artifacts_df = pd.DataFrame(
        [
            {
                "artifact_id": "a1",
                "key": "linkstats_unmodified_parquet__y2018__i0__phys_sim_iter1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 1,
                "beam_sub_iteration": None,
            }
        ]
    )

    summary_df = summarize_linkstats_artifacts(artifacts_df, tracker=tracker)
    assert len(summary_df) == 1
    assert summary_df.iloc[0]["view_name"] == "v_linkstats_grouped_test"
    assert summary_df.iloc[0]["row_count"] == 10
    assert calls[0][0] == "create_grouped"
    assert calls[1] == ("summarize_grouped", "v_linkstats_grouped_test", "unweighted")


def test_summarize_linkstats_artifacts_passes_volume_weighted_option(monkeypatch):
    class _FakeTracker:
        pass

    tracker = _FakeTracker()
    calls = []

    def _fake_create_grouped_view(*, tracker, artifacts_df, **kwargs):
        return "v_linkstats_grouped_test"

    def _fake_summarize_grouped(*, tracker, view_name, **kwargs):
        calls.append(kwargs.get("traveltime_weighting"))
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "artifact_id": "a1",
                    "row_count": 1,
                    "distinct_links": 1,
                    "volume_sum": 1.0,
                    "vmt_miles": 0.1,
                    "traveltime_mean": 1.0,
                    "traveltime_p95": 1.0,
                }
            ]
        )

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._create_linkstats_grouped_view",
        _fake_create_grouped_view,
    )
    monkeypatch.setattr(
        "pilates.utils.consist_analysis._summarize_linkstats_grouped_view",
        _fake_summarize_grouped,
    )

    import pandas as pd

    artifacts_df = pd.DataFrame(
        [
            {
                "artifact_id": "a1",
                "key": "k1",
                "year": 2018,
                "iteration": 0,
                "phys_sim_iteration": 1,
            }
        ]
    )
    _ = summarize_linkstats_artifacts(
        artifacts_df,
        tracker=tracker,
        traveltime_weighting="volume_weighted",
    )
    assert calls == ["volume_weighted"]


def test_summarize_linkstats_traveltime_deltas_uses_metric_delta_helper(monkeypatch):
    calls = []

    def _fake_delta(*, tracker, view_name, summary_df, metric_column):
        calls.append((view_name, len(summary_df), metric_column))
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "year": 2018,
                    "iteration": 0,
                    "beam_sub_iteration": 0,
                    "phys_sim_iteration_prev": 1,
                    "phys_sim_iteration_curr": 2,
                    "artifact_id_prev": "a1",
                    "artifact_id_curr": "a2",
                    "key_prev": "k1",
                    "key_curr": "k2",
                    "group_count": 2,
                    "traveltime_delta_mean": 0.5,
                    "traveltime_delta_abs_mean": 0.5,
                }
            ]
        )

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._summarize_linkstats_metric_deltas_from_summary",
        _fake_delta,
    )

    import pandas as pd

    summary_df = pd.DataFrame(
        [
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 1,
                "artifact_id": "a1",
                "key": "k1",
                "view_name": "v1",
            },
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 2,
                "artifact_id": "a2",
                "key": "k2",
                "view_name": "v1",
            },
        ]
    )

    delta_df = summarize_linkstats_traveltime_deltas(summary_df, tracker=object())
    assert len(delta_df) == 1
    assert delta_df.iloc[0]["key_prev"] == "k1"
    assert delta_df.iloc[0]["key_curr"] == "k2"
    assert delta_df.iloc[0]["traveltime_delta_mean"] == 0.5
    assert calls == [("v1", 2, "traveltime")]


def test_summarize_linkstats_deltas_merges_metric_queries(monkeypatch):
    import pandas as pd

    travel_df = pd.DataFrame(
        [
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration_prev": 1,
                "phys_sim_iteration_curr": 2,
                "artifact_id_prev": "a1",
                "artifact_id_curr": "a2",
                "key_prev": "k1",
                "key_curr": "k2",
                "group_count": 2,
                "traveltime_delta_mean": 0.5,
                "traveltime_delta_abs_mean": 0.5,
                "view_prev": "v1",
                "view_curr": "v1",
            }
        ]
    )
    volume_df = pd.DataFrame(
        [
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration_prev": 1,
                "phys_sim_iteration_curr": 2,
                "artifact_id_prev": "a1",
                "artifact_id_curr": "a2",
                "key_prev": "k1",
                "key_curr": "k2",
                "group_count": 2,
                "volume_delta_mean": 1.5,
                "volume_delta_abs_mean": 1.5,
                "view_prev": "v1",
                "view_curr": "v1",
            }
        ]
    )

    monkeypatch.setattr(
        "pilates.utils.consist_analysis.summarize_linkstats_traveltime_deltas",
        lambda *args, **kwargs: travel_df,
    )
    monkeypatch.setattr(
        "pilates.utils.consist_analysis.summarize_linkstats_volume_deltas",
        lambda *args, **kwargs: volume_df,
    )

    merged = summarize_linkstats_deltas(pd.DataFrame([{"x": 1}]), tracker=object())
    assert len(merged) == 1
    assert merged.iloc[0]["traveltime_delta_mean"] == 0.5
    assert merged.iloc[0]["volume_delta_mean"] == 1.5


def test_summarize_linkstats_traveltime_deltas_hourly_weighted_uses_helper(monkeypatch):
    calls = []

    def _fake_hourly(*, tracker, view_name, summary_df, exclude_zero_volume):
        calls.append((view_name, len(summary_df), exclude_zero_volume))
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "year": 2018,
                    "iteration": 0,
                    "beam_sub_iteration": 0,
                    "phys_sim_iteration_prev": 1,
                    "phys_sim_iteration_curr": 2,
                    "artifact_id_prev": "a1",
                    "artifact_id_curr": "a2",
                    "key_prev": "k1",
                    "key_curr": "k2",
                    "hour_count": 24,
                    "prev_volume_total": 100.0,
                    "curr_volume_total": 120.0,
                    "traveltime_delta_mean": 0.2,
                    "traveltime_delta_abs_mean": 0.3,
                }
            ]
        )

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._summarize_linkstats_traveltime_deltas_hourly_weighted_from_summary",
        _fake_hourly,
    )

    import pandas as pd

    summary_df = pd.DataFrame(
        [
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 1,
                "artifact_id": "a1",
                "key": "k1",
                "view_name": "v1",
            },
            {
                "year": 2018,
                "iteration": 0,
                "beam_sub_iteration": 0,
                "phys_sim_iteration": 2,
                "artifact_id": "a2",
                "key": "k2",
                "view_name": "v1",
            },
        ]
    )

    delta_df = summarize_linkstats_traveltime_deltas_hourly_weighted(
        summary_df, tracker=object()
    )
    assert len(delta_df) == 1
    assert delta_df.iloc[0]["hour_count"] == 24
    assert delta_df.iloc[0]["traveltime_delta_mean"] == 0.2
    assert calls == [("v1", 2, True)]


def test_find_linkstats_artifacts_filters_by_parent_id_and_canonical_fallback(
    monkeypatch,
):
    art_target = consist.Artifact(
        id=uuid.UUID("00000000-0000-0000-0000-000000000011"),
        key="linkstats",
        uri="workspace://beam/beam_output/sfbay/year-2017-iteration-2/linkstats.parquet",
        driver="parquet",
        run_id="run-target",
    )
    art_other = consist.Artifact(
        id=uuid.UUID("00000000-0000-0000-0000-000000000012"),
        key="linkstats",
        uri="workspace://beam/beam_output/sfbay/year-2017-iteration-0/linkstats.parquet",
        driver="parquet",
        run_id="run-other",
    )

    class _FakeTracker:
        def query_rows(self, query):
            sql = (
                query.sql if isinstance(query, consist.ParameterizedSQL) else str(query)
            )
            if 'FROM "run"' in sql:
                return [
                    ("run-target", "scenario-target", 2017, 2),
                    ("run-other", "scenario-other", 2017, 0),
                ]
            return []

    monkeypatch.setattr(
        "pilates.utils.consist_analysis._find_artifacts_by_key_prefix",
        lambda *args, **kwargs: [art_target, art_other],
    )

    frame = find_linkstats_artifacts(
        _FakeTracker(),
        year=2017,
        parent_id="scenario-target",
        artifact_family=None,
    )
    assert len(frame) == 1
    assert frame.iloc[0]["run_id"] == "run-target"
    assert frame.iloc[0]["parent_run_id"] == "scenario-target"
    assert int(frame.iloc[0]["year"]) == 2017
    assert int(frame.iloc[0]["iteration"]) == 2
