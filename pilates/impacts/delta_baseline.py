"""Resolve the host source to mount for an IMPACTS delta comparison."""

from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests

from pilates.config.impacts import ImpactsDeltaBaselineConfig
from pilates.utils.admission_helpers import resolve_local_source_uri


BASELINE_CONTAINER_DIR = "/app/impacts_baseline"
BASELINE_CONTAINER_FILE = f"{BASELINE_CONTAINER_DIR}/baseline.parquet"


def _archive_impacts_root(archive: Path) -> Path:
    impacts_root = archive / "impacts"
    if impacts_root.is_dir():
        return impacts_root

    # PILATES' archive policy can place the IMPACTS tree inside a step scope.
    recovered = sorted(
        path
        for path in (archive / "consist-recovery").glob("impacts_postsim__*/impacts")
        if path.is_dir()
    )
    if len(recovered) == 1:
        return recovered[0]
    if recovered:
        raise ValueError(
            f"Multiple archived IMPACTS postsim trees in {archive}. "
            "Set impacts.delta_baseline.source_uri to the intended IMPACTS folder."
        )
    raise FileNotFoundError(f"No IMPACTS directory in PILATES run archive: {archive}")


def _download_baseline(
    url: str, origin: str, destination: Path, expected_sha256: str | None
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with requests.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        digest = _baseline_digest(temporary, expected_sha256, origin)
        temporary.replace(destination)
        return digest
    except requests.RequestException:
        raise OSError(
            f"Could not download IMPACTS delta baseline from {origin}"
        ) from None
    finally:
        temporary.unlink(missing_ok=True)


def _baseline_digest(path: Path, expected_sha256: str | None, origin: str) -> str:
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if expected_sha256 and digest != expected_sha256.lower():
        raise ValueError(f"IMPACTS delta baseline SHA-256 mismatch: {origin}")
    return digest


def delta_baseline_container_path(source: Path) -> str:
    return BASELINE_CONTAINER_DIR if source.is_dir() else BASELINE_CONTAINER_FILE


def resolve_delta_baseline(
    config: ImpactsDeltaBaselineConfig, inputs_dir: Path
) -> tuple[Path, dict[str, str]]:
    """Return an opaque file or folder and its source metadata for Consist."""
    url = urlsplit(config.source_uri)
    if url.scheme in ("http", "https"):
        origin = f"{url.scheme}://{url.hostname}{url.path}"
        path = inputs_dir / "delta-baseline" / "baseline.parquet"
        digest = _download_baseline(config.source_uri, origin, path, config.sha256)
        return path, {"baseline_source_uri": origin, "baseline_sha256": digest}

    source = resolve_local_source_uri(config.source_uri)
    if source is None:
        raise ValueError(
            "Delta baseline source must be a filesystem path, file URL, or HTTP(S) URL"
        )
    source = source.resolve()
    meta = {"baseline_source_uri": str(source)}
    if source.is_dir():
        if (source / ".consist").is_dir() or source.name.startswith("pilates-run--"):
            source = _archive_impacts_root(source)
        return source, meta
    if source.is_file():
        meta["baseline_sha256"] = _baseline_digest(source, config.sha256, str(source))
        return source, meta
    raise FileNotFoundError(f"IMPACTS delta baseline source not found: {source}")
