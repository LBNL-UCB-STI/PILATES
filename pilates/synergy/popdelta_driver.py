"""Typed Consist ObjectDriver and PopulationSnapshot staging for popdelta.

Defines the strongly-typed ``PopulationSnapshot``, ``DeltaManifest``, and
``PopDeltaDriver`` classes in PILATES so the Synergy pipeline can pass
commit-pinned snapshots and in-memory ``Population`` objects through Consist
while targeting only the ``PopulationStore`` API from ``popdelta#2``.

When ``PopulationSnapshot`` and ``PopDeltaDriver`` land upstream in ``popdelta``,
those classes can be imported directly from ``popdelta`` and removed from here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

import pyarrow as pa

from consist.object_drivers import (
    ObjectDriver,
    get_object_driver,
    register_object_driver,
)
from consist.types import ArtifactDescriptor

from pilates.synergy.workarounds import delta_name_for

if TYPE_CHECKING:
    from popdelta import Population, PopulationStore
else:
    try:
        from popdelta import Population, PopulationStore
    except ImportError:
        Population = None  # type: ignore[assignment,misc]
        PopulationStore = None  # type: ignore[assignment,misc]


class PopDeltaStoreProtocol(Protocol):
    """Minimal structural interface required from ``popdelta.PopulationStore``."""

    @property
    def path(self) -> Path: ...

    @property
    def deltas_path(self) -> Path: ...

    def delta_names(self) -> Sequence[str]: ...

    def play_commits(
        self,
        upto: str | None = None,
        *,
        columns: dict[str, list[str]] | None = None,
    ) -> Population: ...


class PopDeltaArtifactMeta(TypedDict):
    """Structured ``meta`` payload stored on Consist ``popdelta`` artifacts."""

    delta: str
    parents: list[str]
    metadata: dict[str, object]


@dataclass(frozen=True)
class DeltaManifest:
    """Typed representation of a popdelta delta ``manifest.json``."""

    parents: tuple[str, ...]
    metadata: dict[str, object]

    @classmethod
    def from_store(cls, store: PopDeltaStoreProtocol, delta: str) -> DeltaManifest:
        manifest_file = store.deltas_path / delta / "manifest.json"
        if not manifest_file.is_file():
            return cls(parents=(), metadata={})
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        raw_parents = raw.get("parents", ())
        raw_meta = raw.get("metadata", {})
        return cls(
            parents=tuple(str(p) for p in raw_parents),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )


def resolve_delta_name(store: PopDeltaStoreProtocol, member: str | None) -> str:
    """Resolve a logical or full delta name in ``store`` (defaults to latest)."""
    deltas = list(store.delta_names())
    if not deltas:
        raise ValueError(f"popdelta store at {store.path} has no committed deltas.")
    if member is None:
        return deltas[-1]
    matched = delta_name_for(store, member)
    if matched is None:
        raise ValueError(
            f"Delta {member!r} not found in popdelta store at {store.path}."
        )
    return matched


def digest_delta_chain(store: PopDeltaStoreProtocol, delta: str) -> str:
    """Compute a deterministic SHA-256 chain digest over delta dirs up to ``delta``."""
    deltas = list(store.delta_names())
    if delta not in deltas:
        raise ValueError(f"Delta {delta!r} is not committed in {store.path}.")
    upto_idx = deltas.index(delta)

    hasher = hashlib.sha256()
    for d_name in deltas[: upto_idx + 1]:
        d_dir = store.deltas_path / d_name
        hasher.update(d_name.encode("utf-8"))
        hasher.update(b"\x00")
        if not d_dir.is_dir():
            raise FileNotFoundError(f"Missing delta directory: {d_dir}")
        for file_path in sorted(p for p in d_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(d_dir).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(file_path.read_bytes())
            hasher.update(b"\x00")
    return f"popdelta_chain_v1:sha256:{hasher.hexdigest()}"


@dataclass(frozen=True)
class PopulationSnapshot:
    """Commit-pinned handle to a ``PopulationStore`` delta implementing ``HasConsistArtifact``.

    Mirrors the planned upstream ``popdelta.PopulationSnapshot`` API so it can
    be replaced with a direct import once available in ``popdelta``.
    """

    store: PopDeltaStoreProtocol
    delta: str

    @classmethod
    def from_store(
        cls, store: PopDeltaStoreProtocol, delta_or_logical: str
    ) -> PopulationSnapshot:
        return cls(store=store, delta=resolve_delta_name(store, delta_or_logical))

    @property
    def logical_name(self) -> str:
        return self.delta.split("_", 1)[1] if "_" in self.delta else self.delta

    def read(self, columns: dict[str, list[str]] | None = None) -> Population:
        if columns is None:
            return self.store.play_commits(upto=self.delta)
        return self.store.play_commits(upto=self.delta, columns=columns)

    def digest(self) -> str:
        return digest_delta_chain(self.store, self.delta)

    def manifest(self) -> DeltaManifest:
        return DeltaManifest.from_store(self.store, self.delta)

    def to_consist_artifact(self) -> ArtifactDescriptor:
        manifest = self.manifest()
        meta: PopDeltaArtifactMeta = {
            "delta": self.delta,
            "parents": list(manifest.parents),
            "metadata": dict(manifest.metadata),
        }
        return {
            "path": self.store.path,
            "driver": "popdelta",
            "member": self.logical_name,
            "digest": self.digest(),
            "storage_kind": "store",
            "meta": meta,
        }


class PopDeltaDriver:
    """Consist ``ObjectDriver`` for loading popdelta stores as ``Population`` or ``PopulationSnapshot``."""

    name: str = "popdelta"
    protocol_version: int = 1
    storage_kind: str = "store"
    digest_schemes: tuple[str, ...] = ("popdelta_chain_v1:sha256",)
    supported_types: tuple[type[object], ...] = (
        (Population, PopulationSnapshot)
        if Population is not None
        else (PopulationSnapshot,)
    )

    def load(
        self,
        path: Path | str,
        *,
        member: str | None = None,
        target_type: object = None,
        **kwargs: object,
    ) -> Population | PopulationSnapshot:
        raw_columns = kwargs.pop("columns", None)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unsupported keyword arguments for popdelta driver: {unexpected}"
            )
        columns: dict[str, list[str]] | None = None
        if raw_columns is not None:
            if not isinstance(raw_columns, Mapping):
                raise TypeError(
                    "columns must be a mapping of table name to column list."
                )
            columns = {}
            for table_name, col_names in raw_columns.items():
                if isinstance(col_names, (str, bytes)) or not isinstance(
                    col_names, Sequence
                ):
                    raise TypeError(
                        f"columns[{table_name!r}] must be a sequence of column names."
                    )
                columns[str(table_name)] = [str(c) for c in col_names]
        if PopulationStore is None:
            raise ImportError("popdelta is required to load popdelta store artifacts.")

        store: PopDeltaStoreProtocol = PopulationStore(Path(path))
        delta = resolve_delta_name(store, member)
        snapshot = PopulationSnapshot(store=store, delta=delta)

        if target_type is PopulationSnapshot or target_type in {
            "PopulationSnapshot",
            "pilates.synergy.popdelta_driver.PopulationSnapshot",
        }:
            return snapshot
        if (
            target_type is None
            or target_type is Population
            or target_type in {"Population", "popdelta.Population"}
        ):
            return snapshot.read(columns=columns)
        raise TypeError(f"Unsupported target type for popdelta driver: {target_type!r}")

    def digest(
        self, path: Path | str, *, member: str | None = None, verify: bool = False
    ) -> str:
        del verify
        if PopulationStore is None:
            raise ImportError(
                "popdelta is required to digest popdelta store artifacts."
            )

        store: PopDeltaStoreProtocol = PopulationStore(Path(path))
        delta = resolve_delta_name(store, member)
        return digest_delta_chain(store, delta)


def pop_to_pa_tables(
    pop: Population,
) -> tuple[pa.Table, pa.Table, pa.Table | None]:
    """Convert a popdelta ``Population`` into PyArrow tables for households, persons, vehicles."""
    hh_pa = pa.Table.from_pandas(pop.table("households"), preserve_index=False)
    p_pa = pa.Table.from_pandas(pop.table("persons"), preserve_index=False)
    try:
        veh_df = pop.table("vehicles")
    except KeyError:
        veh_df = None
    veh_pa = (
        pa.Table.from_pandas(veh_df, preserve_index=False)
        if veh_df is not None
        else None
    )
    return hh_pa, p_pa, veh_pa


def register_popdelta_driver() -> ObjectDriver:
    """Ensure the 'popdelta' ``ObjectDriver`` is registered in Consist."""
    existing = get_object_driver("popdelta")
    if existing is not None:
        return existing
    driver = PopDeltaDriver()
    register_object_driver(driver)
    return driver
