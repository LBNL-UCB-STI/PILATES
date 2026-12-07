from hashlib import sha256
from io import BytesIO
from pathlib import Path

from consist import BindingResult, Tracker, define_step
import pytest
import requests

from pilates.config.impacts import ImpactsDeltaBaselineConfig
from pilates.impacts.delta_baseline import resolve_delta_baseline
from pilates.workflows.steps.shared import _native_execution_options


@pytest.mark.parametrize("kind", ["root", "recovered", "direct"])
def test_resolve_previous_impacts_directory_without_opening_results(tmp_path, kind):
    archive = tmp_path / "pilates-run--sfbay--baseline"
    if kind == "root":
        source = archive
        expected = archive / "impacts"
    elif kind == "recovered":
        source = archive
        expected = archive / "consist-recovery/impacts_postsim__2018/impacts"
    else:
        source = expected = tmp_path / "impacts-results"
    expected.mkdir(parents=True)

    inputs = tmp_path / "inputs"
    resolved, meta = resolve_delta_baseline(
        ImpactsDeltaBaselineConfig(source_uri=str(source)), inputs
    )

    assert resolved == expected
    assert meta == {"baseline_source_uri": str(source)}
    assert not inputs.exists()


def test_multiple_recovered_impacts_trees_require_an_explicit_folder(tmp_path):
    archive = tmp_path / "pilates-run--sfbay--baseline"
    for year in (2018, 2019):
        (archive / f"consist-recovery/impacts_postsim__{year}/impacts").mkdir(
            parents=True
        )
    with pytest.raises(ValueError, match="Multiple archived IMPACTS postsim trees"):
        resolve_delta_baseline(
            ImpactsDeltaBaselineConfig(source_uri=str(archive)), tmp_path / "inputs"
        )


def test_consist_passes_baseline_directory_in_place(tmp_path):
    baseline = tmp_path / "previous-impacts"
    baseline.mkdir()
    (baseline / "model-output").write_text("opaque contents")
    current = tmp_path / "current-run"
    current.mkdir()
    tracker = Tracker(run_dir=current, allow_external_paths=True)
    bindings = []

    @define_step(model="baseline_mount", input_binding="paths")
    def consume(impacts_delta_baseline: Path):
        bindings.append(impacts_delta_baseline)

    try:
        with tracker.scenario("current-run", model="baseline_test") as scenario:
            ref = scenario.add_input(
                baseline, key="impacts_delta_baseline", hashing_strategy="full"
            )
            scenario.run(
                fn=consume,
                binding=BindingResult(inputs={"impacts_delta_baseline": ref}),
                execution_options=_native_execution_options(),
            )
    finally:
        tracker.close()
    assert bindings == [baseline]


@pytest.mark.parametrize("kind", ["file", "file-url", "https"])
def test_resolve_baseline_file_and_verify_checksum(tmp_path, kind, monkeypatch):
    payload = b"Model data is opaque to PILATES"
    baseline = tmp_path / "baseline.parquet"
    baseline.write_bytes(payload)
    uri = {
        "file": str(baseline),
        "file-url": baseline.as_uri(),
        "https": "https://data.example.org/baseline.parquet?signature=private-token",
    }[kind]
    if kind == "https":

        def serve(url, *, stream, timeout):
            assert url == uri and stream
            response = requests.Response()
            response.status_code = 200
            response.raw = BytesIO(payload)
            return response

        monkeypatch.setattr(requests, "get", serve)

    digest = sha256(payload).hexdigest()
    inputs = tmp_path / "inputs"
    resolved, meta = resolve_delta_baseline(
        ImpactsDeltaBaselineConfig(source_uri=uri, sha256=digest), inputs
    )

    assert resolved.read_bytes() == payload
    assert meta["baseline_sha256"] == digest
    assert "private-token" not in str(meta)
    if kind == "https":
        assert resolved == inputs / "delta-baseline/baseline.parquet"
    else:
        assert resolved == baseline and not inputs.exists()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_delta_baseline(
            ImpactsDeltaBaselineConfig(source_uri=uri, sha256="0" * 64), inputs
        )
    assert resolved.read_bytes() == payload
