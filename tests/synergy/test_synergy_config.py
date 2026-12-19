from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Sequence
import pytest

from pilates.synergy.config import SynergyConfig
from pilates.synergy.workarounds import (
    REQUIRED_SYNERGY_PACKAGES,
    check_synergy_dependencies,
    delta_name_for,
    demos_code_inputs,
    resolve_data_dir,
    resolve_demos_code_dir,
    resolve_demos_python,
    verify_manifest_digests,
)


class MockStore:
    def __init__(self, names: Sequence[str]) -> None:
        self._names = list(names)

    def delta_names(self) -> list[str]:
        return list(self._names)


def test_resolve_demos_python_override(tmp_path: Path) -> None:
    fake_py = tmp_path / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.touch(mode=0o755)

    resolved = resolve_demos_python(override=fake_py, require_exists=True)
    assert resolved == fake_py.resolve()


def test_resolve_demos_python_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_py = tmp_path / "custom_env" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.touch(mode=0o755)
    monkeypatch.setenv("DEMOS_PYTHON", str(fake_py))

    resolved = resolve_demos_python(require_exists=True)
    assert resolved == fake_py.resolve()


def test_resolve_demos_python_missing(tmp_path: Path) -> None:
    non_existent = tmp_path / "does_not_exist" / "python"
    with pytest.raises(FileNotFoundError, match="DEMOS Python executable not found"):
        resolve_demos_python(override=non_existent, require_exists=True)


def test_resolve_demos_code_dir_override(tmp_path: Path) -> None:
    code_dir = tmp_path / "DEMOS" / "demos"
    code_dir.mkdir(parents=True)
    resolved = resolve_demos_code_dir(override=code_dir, require_exists=True)
    assert resolved == code_dir.resolve()


def test_resolve_demos_code_dir_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code_dir = tmp_path / "custom_demos"
    code_dir.mkdir(parents=True)
    monkeypatch.setenv("DEMOS_CODE_DIR", str(code_dir))
    resolved = resolve_demos_code_dir(require_exists=True)
    assert resolved == code_dir.resolve()


def test_resolve_data_dir_override(tmp_path: Path) -> None:
    data_dir = tmp_path / "small_example"
    data_dir.mkdir(parents=True)
    resolved = resolve_data_dir(override=data_dir, require_exists=True)
    assert resolved == data_dir.resolve()


def test_resolve_data_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "custom_data"
    data_dir.mkdir(parents=True)
    monkeypatch.setenv("DEMOS_DATA_DIR", str(data_dir))
    resolved = resolve_data_dir(require_exists=True)
    assert resolved == data_dir.resolve()


def test_demos_code_inputs(tmp_path: Path) -> None:
    code_dir = tmp_path / "demos"
    code_dir.mkdir()
    py1 = code_dir / "simulate.py"
    py1.touch()
    py2 = code_dir / "models" / "aging.py"
    py2.parent.mkdir()
    py2.touch()
    ignored = code_dir / "__pycache__" / "cached.py"
    ignored.parent.mkdir()
    ignored.touch()

    inputs = demos_code_inputs(code_dir)
    keys = [item[0] for item in inputs]
    assert "code/simulate.py" in keys
    assert "code/models/aging.py" in keys
    assert not any("__pycache__" in k for k in keys)


def test_delta_name_for_matching() -> None:
    store = MockStore(["1_initial_commit", "2_tenure_2010", "3_year_2011"])
    assert delta_name_for(store, "1_initial_commit") == "1_initial_commit"
    assert delta_name_for(store, "initial_commit") == "1_initial_commit"
    assert delta_name_for(store, "tenure_2010") == "2_tenure_2010"
    assert delta_name_for(store, "year_2011") == "3_year_2011"
    assert delta_name_for(store, "non_existent") is None


def test_delta_name_for_ambiguous() -> None:
    store = MockStore(["1_tenure_2010", "2_tenure_2010"])
    with pytest.raises(ValueError, match="Ambiguous delta reference 'tenure_2010'"):
        delta_name_for(store, "tenure_2010")


def test_verify_manifest_digests_success(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "persons_digest": "p_hash_123",
                    "households_digest": "hh_hash_456",
                }
            }
        )
    )
    # Should not raise
    verify_manifest_digests(manifest_path, "p_hash_123", "hh_hash_456", "test_delta")


def test_verify_manifest_digests_divergence(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "persons_digest": "p_hash_123",
                    "households_digest": "hh_hash_456",
                }
            }
        )
    )
    with pytest.raises(ValueError, match="Ledger divergence detected for 'test_delta'"):
        verify_manifest_digests(
            manifest_path, "p_hash_DIFFERENT", "hh_hash_456", "test_delta"
        )


def test_synergy_config_paths(tmp_path: Path) -> None:
    ws = tmp_path / "my_synergy_workspace"
    config = SynergyConfig(workspace_dir=ws)

    assert config.workspace_dir == ws
    assert config.popdelta_dir == ws / "population"
    assert config.checkpoints_dir == ws / "checkpoints"
    assert config.outputs_dir == ws / "outputs"
    assert config.summaries_dir == ws / "outputs" / "summaries"
    assert config.projections_dir == ws / "outputs" / "projections"
    assert config.registry_dir == ws / "registry"
    assert config.consist_dir == ws / ".consist"
    assert config.staged_dir == ws / ".consist" / "staged"
    assert config.runs_dir == ws / ".consist" / "runs"
    assert config.db_path == ws / ".consist" / "provenance.duckdb"
    assert config.enable_tenure is True
    assert config.polaris_demand_omit_facets == ()
    assert config.emit_polaris_demand is True
    assert config.publish_local_registry is True
    assert config.year_chain == ((2010, 2011), (2011, 2012))
    assert "@sha256:" in config.demos_image


def test_check_synergy_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    # In CI without unreleased sibling packages, check_synergy_dependencies raises
    # ImportError with instructions. In an environment with packages installed, it succeeds.
    all_present = all(
        importlib.util.find_spec(pkg) is not None for pkg in REQUIRED_SYNERGY_PACKAGES
    )
    if all_present:
        assert check_synergy_dependencies() is None
    else:
        with pytest.raises(
            ImportError, match="Missing required PILATES Synergy dependencies"
        ):
            check_synergy_dependencies()

    # When a required package is missing (simulated via monkeypatch), it always raises
    real_find_spec = importlib.util.find_spec

    def mock_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "popdelta":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", mock_find_spec)
    with pytest.raises(
        ImportError, match="Missing required PILATES Synergy dependencies: popdelta"
    ):
        check_synergy_dependencies()
