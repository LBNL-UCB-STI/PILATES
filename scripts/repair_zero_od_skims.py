#!/usr/bin/env python3
"""Surgically repair zeroed off-diagonal OD skims using a reproducible 3-tier heuristic.

Supports both Zarr (`.zarr`, xarray) and OMX (`.omx`, h5py) skim stores.
Never modifies the input file in place: writes a new store to `--output` (unless
`--dry-run` is passed) and emits an optional JSON audit report via `--report-json`.

Waterfall for off-diagonal cells (`o != d`) where a skim value is zero or non-finite
across auto families (`SOV`/`SOVTOLL`, `HOV2`/`HOV2TOLL`, `HOV3`/`HOV3TOLL`):
  1. `sovtoll`: For free auto matrices (`SOV`, `HOV2`, `HOV3`), copy from the paired
     toll matrix (`SOVTOLL`, `HOV2TOLL`, `HOV3TOLL`) — falling back to `SOVTOLL_*` —
     when positive. For `*_TIME`, optionally apply `--sov-cap-minutes` floor
     (default 120.0) so capped toll-free routes are not imputed faster than the R5 cutoff.
  2. `transpose`: Mirror from reverse OD `(d, o)` in the same time period when valid.
  3. `haversine` (requires `--zones`): Fit circuity factor `c = median(DIST / d_hav)`
     and per-period long-haul speed `v_tp = median(SOV_DIST / (SOV_TIME / 60))` on
     valid pairs with `DIST >= --fit-min-miles`, then fill remaining zeros.

Derived non-motorized times (`WALK_TIME`, `BIKE_TIME`) are imputed from their paired
distance matrix using the store's own observed median `time / dist` ratio.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_TIME_PERIODS = ("EA", "AM", "MD", "PM", "EV")
AUTO_FAMILIES: tuple[tuple[str, str], ...] = (
    ("SOV", "SOVTOLL"),
    ("HOV2", "HOV2TOLL"),
    ("HOV3", "HOV3TOLL"),
)
EARTH_RADIUS_MILES = 3958.7613


@dataclass
class VariableRepairStats:
    variable: str
    time_period: str | None
    offdiag_zero_before: int
    filled_sovtoll: int = 0
    filled_transpose: int = 0
    filled_haversine: int = 0
    filled_ratio: int = 0
    offdiag_zero_after: int = 0
    filled_min: float | None = None
    filled_median: float | None = None
    filled_max: float | None = None


@dataclass
class RepairReport:
    input_path: str
    output_path: str | None
    dry_run: bool
    store_format: str
    n_zones: int
    sov_cap_minutes: float
    fit_min_miles: float
    zones_path: str | None
    circuity_factor: float | None = None
    long_haul_speeds_mph: dict[str, float] = field(default_factory=dict)
    derived_ratios_min_per_mi: dict[str, float] = field(default_factory=dict)
    stats: list[VariableRepairStats] = field(default_factory=list)


def _offdiag_mask(n_zones: int) -> np.ndarray:
    mask = np.ones((n_zones, n_zones), dtype=bool)
    np.fill_diagonal(mask, False)
    return mask


def _missing_mask(arr: np.ndarray, offdiag: np.ndarray) -> np.ndarray:
    return offdiag & (~np.isfinite(arr) | (arr <= 0.0))


def _record_fill_summary(
    stats: VariableRepairStats,
    original: np.ndarray,
    updated: np.ndarray,
    offdiag: np.ndarray,
) -> None:
    changed = (
        offdiag
        & (~np.isfinite(original) | (original <= 0.0))
        & np.isfinite(updated)
        & (updated > 0.0)
    )
    stats.offdiag_zero_after = int(_missing_mask(updated, offdiag).sum())
    if np.any(changed):
        vals = updated[changed]
        stats.filled_min = round(float(np.min(vals)), 4)
        stats.filled_median = round(float(np.median(vals)), 4)
        stats.filled_max = round(float(np.max(vals)), 4)


def _load_centroids_latlon(
    zones_path: Path,
    zone_ids: np.ndarray | None,
    n_zones: int,
    zone_id_col: str | None,
    lon_col: str | None,
    lat_col: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(lat_deg, lon_deg)` arrays aligned to matrix indices `0..n_zones-1`."""
    suffix = zones_path.suffix.lower()
    if suffix in {".csv", ".tsv", ".parquet"}:
        df = (
            pd.read_parquet(zones_path)
            if suffix == ".parquet"
            else pd.read_csv(zones_path, sep="\t" if suffix == ".tsv" else ",")
        )
        id_col = zone_id_col or _pick_col(
            df.columns, ("TAZ", "taz", "taz_id", "ZONE_ID", "zone_id", "id")
        )
        x_col = lon_col or _pick_col(
            df.columns, ("lon", "lng", "longitude", "LON", "X", "x")
        )
        y_col = lat_col or _pick_col(df.columns, ("lat", "latitude", "LAT", "Y", "y"))
        if id_col is None or x_col is None or y_col is None:
            raise ValueError(
                f"Could not infer id/lon/lat columns from {list(df.columns)}; "
                "pass --zone-id-col, --lon-col, and --lat-col explicitly."
            )
        coords = pd.DataFrame(
            {
                "zone_id": df[id_col].astype(np.int64),
                "lon": df[x_col].astype(np.float64),
                "lat": df[y_col].astype(np.float64),
            }
        )
    else:
        import geopandas as gpd

        gdf = gpd.read_file(zones_path)
        id_col = zone_id_col or _pick_col(
            gdf.columns, ("TAZ", "taz", "taz_id", "ZONE_ID", "zone_id", "TAZ1454", "id")
        )
        if id_col is None:
            raise ValueError(
                f"Could not infer zone ID column from {list(gdf.columns)}; pass --zone-id-col explicitly."
            )
        if gdf.crs is not None and str(gdf.crs) != "EPSG:4326":
            gdf_ll = gdf.to_crs("EPSG:4326")
        else:
            gdf_ll = gdf
        centroids = gdf_ll.geometry.centroid
        coords = pd.DataFrame(
            {
                "zone_id": pd.to_numeric(gdf[id_col], errors="raise").astype(np.int64),
                "lon": centroids.x.astype(np.float64),
                "lat": centroids.y.astype(np.float64),
            }
        )

    expected_ids = (
        zone_ids.astype(np.int64)
        if zone_ids is not None
        else np.arange(1, n_zones + 1, dtype=np.int64)
    )
    if coords["zone_id"].duplicated().any():
        coords = coords.groupby("zone_id", as_index=False)[["lon", "lat"]].mean()
    indexed = coords.set_index("zone_id")
    missing = [int(z) for z in expected_ids if z not in indexed.index]
    if missing:
        raise ValueError(
            f"Zones file is missing {len(missing)}/{len(expected_ids)} expected zone IDs "
            f"(sample: {missing[:10]}). Verify --zone-id-col matches 1..{n_zones} TAZ numbering."
        )
    aligned = indexed.loc[expected_ids]
    return aligned["lat"].to_numpy(dtype=np.float64), aligned["lon"].to_numpy(
        dtype=np.float64
    )


def _pick_col(columns: Any, candidates: tuple[str, ...]) -> str | None:
    col_set = set(columns)
    for name in candidates:
        if name in col_set:
            return name
    return None


def _haversine_matrix_miles(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat * 0.5) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon * 0.5) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_MILES * c


def _fit_circuity(
    dist_ref: np.ndarray, hav_miles: np.ndarray, offdiag: np.ndarray, min_miles: float
) -> float:
    valid = (
        offdiag
        & np.isfinite(dist_ref)
        & (dist_ref >= min_miles)
        & np.isfinite(hav_miles)
        & (hav_miles > 1.0)
    )
    if not np.any(valid):
        raise ValueError(
            f"No valid OD pairs with DIST >= {min_miles} miles found to fit circuity factor."
        )
    ratio = dist_ref[valid] / hav_miles[valid]
    return float(np.median(ratio))


def _fit_speed_mph(
    dist_arr: np.ndarray, time_min: np.ndarray, offdiag: np.ndarray, min_miles: float
) -> float:
    valid = (
        offdiag
        & np.isfinite(dist_arr)
        & (dist_arr >= min_miles)
        & np.isfinite(time_min)
        & (time_min > 0.0)
    )
    if not np.any(valid):
        raise ValueError(
            f"No valid OD pairs with DIST >= {min_miles} miles found to fit long-haul speed."
        )
    speed = dist_arr[valid] / (time_min[valid] / 60.0)
    return float(np.median(speed))


def _fit_min_per_mile(
    dist_arr: np.ndarray, time_min: np.ndarray, offdiag: np.ndarray
) -> float | None:
    valid = (
        offdiag
        & np.isfinite(dist_arr)
        & (dist_arr > 0.1)
        & np.isfinite(time_min)
        & (time_min > 0.0)
    )
    if not np.any(valid):
        return None
    return float(np.median(time_min[valid] / dist_arr[valid]))


def _repair_distance_2d(
    name: str,
    arr: np.ndarray,
    *,
    offdiag: np.ndarray,
    sovtoll_dist_ref: np.ndarray | None,
    hav_dist_est: np.ndarray | None,
) -> tuple[np.ndarray, VariableRepairStats]:
    orig = np.array(arr, dtype=np.float64, copy=True)
    out = orig.copy()
    stats = VariableRepairStats(
        variable=name,
        time_period=None,
        offdiag_zero_before=int(_missing_mask(orig, offdiag).sum()),
    )

    if sovtoll_dist_ref is not None:
        m = (
            _missing_mask(out, offdiag)
            & np.isfinite(sovtoll_dist_ref)
            & (sovtoll_dist_ref > 0.0)
        )
        out[m] = sovtoll_dist_ref[m]
        stats.filled_sovtoll = int(m.sum())

    rev = out.T
    m = _missing_mask(out, offdiag) & np.isfinite(rev) & (rev > 0.0)
    out[m] = rev[m]
    stats.filled_transpose = int(m.sum())

    if hav_dist_est is not None:
        m = (
            _missing_mask(out, offdiag)
            & np.isfinite(hav_dist_est)
            & (hav_dist_est > 0.0)
        )
        out[m] = hav_dist_est[m]
        stats.filled_haversine = int(m.sum())

    _record_fill_summary(stats, orig, out, offdiag)
    return out, stats


def _repair_time_2d(
    name: str,
    time_period: str | None,
    arr: np.ndarray,
    *,
    offdiag: np.ndarray,
    sovtoll_time_ref: np.ndarray | None,
    dist_est: np.ndarray | None,
    speed_mph: float | None,
    cap_minutes: float,
) -> tuple[np.ndarray, VariableRepairStats]:
    orig = np.array(arr, dtype=np.float64, copy=True)
    out = orig.copy()
    stats = VariableRepairStats(
        variable=name,
        time_period=time_period,
        offdiag_zero_before=int(_missing_mask(orig, offdiag).sum()),
    )

    if sovtoll_time_ref is not None:
        m = (
            _missing_mask(out, offdiag)
            & np.isfinite(sovtoll_time_ref)
            & (sovtoll_time_ref > 0.0)
        )
        out[m] = (
            np.maximum(sovtoll_time_ref[m], cap_minutes)
            if cap_minutes > 0.0
            else sovtoll_time_ref[m]
        )
        stats.filled_sovtoll = int(m.sum())

    rev = out.T
    m = _missing_mask(out, offdiag) & np.isfinite(rev) & (rev > 0.0)
    out[m] = rev[m]
    stats.filled_transpose = int(m.sum())

    if dist_est is not None and speed_mph is not None and speed_mph > 0.0:
        est = dist_est / speed_mph * 60.0
        if cap_minutes > 0.0:
            est = np.maximum(est, cap_minutes)
        m = _missing_mask(out, offdiag) & np.isfinite(est) & (est > 0.0)
        out[m] = est[m]
        stats.filled_haversine = int(m.sum())

    _record_fill_summary(stats, orig, out, offdiag)
    return out, stats


def _repair_derived_time_2d(
    name: str,
    arr: np.ndarray,
    dist_arr: np.ndarray,
    *,
    offdiag: np.ndarray,
    min_per_mile: float,
) -> tuple[np.ndarray, VariableRepairStats]:
    orig = np.array(arr, dtype=np.float64, copy=True)
    out = orig.copy()
    stats = VariableRepairStats(
        variable=name,
        time_period=None,
        offdiag_zero_before=int(_missing_mask(orig, offdiag).sum()),
    )
    m = _missing_mask(out, offdiag) & np.isfinite(dist_arr) & (dist_arr > 0.0)
    out[m] = dist_arr[m] * min_per_mile
    stats.filled_ratio = int(m.sum())
    _record_fill_summary(stats, orig, out, offdiag)
    return out, stats


def _print_report(report: RepairReport) -> None:
    print(f"Input:  {report.input_path}")
    print(f"Output: {report.output_path or '<dry-run>'}")
    print(
        f"Format: {report.store_format} | Zones: {report.n_zones} | Cap floor: {report.sov_cap_minutes} min"
    )
    if report.circuity_factor is not None:
        print(
            f"Fitted circuity factor (DIST / haversine): {report.circuity_factor:.4f}"
        )
    if report.long_haul_speeds_mph:
        speeds_str = ", ".join(
            f"{k}={v:.2f}" for k, v in report.long_haul_speeds_mph.items()
        )
        print(f"Fitted long-haul speeds (mph): {speeds_str}")
    if report.derived_ratios_min_per_mi:
        ratios_str = ", ".join(
            f"{k}={v:.4f}" for k, v in report.derived_ratios_min_per_mi.items()
        )
        print(f"Fitted derived ratios (min/mi): {ratios_str}")

    print("\nRepair summary (off-diagonal cells only):")
    rows = [
        {
            "var": s.variable,
            "tp": s.time_period or "-",
            "zero_before": s.offdiag_zero_before,
            "sovtoll": s.filled_sovtoll,
            "transpose": s.filled_transpose,
            "haversine": s.filled_haversine,
            "ratio": s.filled_ratio,
            "zero_after": s.offdiag_zero_after,
            "med_fill": s.filled_median,
        }
        for s in report.stats
    ]
    print(
        pd.DataFrame(rows).to_string(index=False)
        if rows
        else "No matching variables found."
    )


def _repair_zarr(args: argparse.Namespace) -> RepairReport:
    import xarray as xr

    in_path: Path = args.input.expanduser().resolve()
    out_path: Path | None = None if args.dry_run else args.output.expanduser().resolve()
    if out_path is not None and out_path == in_path:
        raise ValueError(
            "Refusing to overwrite input store in place; choose a different --output path."
        )

    ds = xr.open_zarr(in_path)
    n_zones = int(ds.sizes["otaz"])
    if int(ds.sizes["dtaz"]) != n_zones:
        raise ValueError(f"Expected square (otaz, dtaz) matrix, got {dict(ds.sizes)}.")
    offdiag = _offdiag_mask(n_zones)
    periods = (
        [str(tp) for tp in ds.coords["time_period"].values]
        if "time_period" in ds.coords
        else []
    )

    report = RepairReport(
        input_path=str(in_path),
        output_path=str(out_path) if out_path else None,
        dry_run=args.dry_run,
        store_format="zarr",
        n_zones=n_zones,
        sov_cap_minutes=args.sov_cap_minutes,
        fit_min_miles=args.fit_min_miles,
        zones_path=str(args.zones.expanduser().resolve()) if args.zones else None,
    )

    hav_dist_est: np.ndarray | None = None
    if args.zones is not None:
        # In ActivitySim Zarr caches, otaz/dtaz coords are often 0..N-1 indices rather than 1..N TAZs.
        raw_ids = np.asarray(ds.coords["otaz"].values) if "otaz" in ds.coords else None
        zone_ids = (
            raw_ids + 1 if raw_ids is not None and int(raw_ids.min()) == 0 else raw_ids
        )
        lat, lon = _load_centroids_latlon(
            args.zones.expanduser().resolve(),
            zone_ids=zone_ids,
            n_zones=n_zones,
            zone_id_col=args.zone_id_col,
            lon_col=args.lon_col,
            lat_col=args.lat_col,
        )
        hav_miles = _haversine_matrix_miles(lat, lon)
        if "DIST" in ds.data_vars:
            dist_ref = np.asarray(ds["DIST"].values, dtype=np.float64)
            circuity = _fit_circuity(dist_ref, hav_miles, offdiag, args.fit_min_miles)
            report.circuity_factor = round(circuity, 6)
            hav_dist_est = hav_miles * circuity
        else:
            hav_dist_est = hav_miles

    # Reference SOVTOLL distance across periods (prefer AM if present, else median of positive entries).
    sovtoll_dist_ref: np.ndarray | None = None
    if "SOVTOLL_DIST" in ds.data_vars and "time_period" in ds["SOVTOLL_DIST"].dims:
        pref_tp = "AM" if "AM" in periods else periods[0]
        sovtoll_dist_ref = np.asarray(
            ds["SOVTOLL_DIST"].sel(time_period=pref_tp).values, dtype=np.float64
        )
        for tp in periods:
            cand = np.asarray(
                ds["SOVTOLL_DIST"].sel(time_period=tp).values, dtype=np.float64
            )
            fill = (
                _missing_mask(sovtoll_dist_ref, offdiag)
                & np.isfinite(cand)
                & (cand > 0.0)
            )
            sovtoll_dist_ref[fill] = cand[fill]

    updates: dict[str, tuple[tuple[str, ...], np.ndarray, np.dtype[Any]]] = {}

    # 1. Repair 2D distance matrices.
    repaired_2d_dist: dict[str, np.ndarray] = {}
    for var in ("DIST", "DISTWALK", "DISTBIKE"):
        if var not in ds.data_vars or "time_period" in ds[var].dims:
            continue
        arr = np.asarray(ds[var].values)
        fixed, st = _repair_distance_2d(
            var,
            arr,
            offdiag=offdiag,
            sovtoll_dist_ref=sovtoll_dist_ref,
            hav_dist_est=hav_dist_est,
        )
        repaired_2d_dist[var] = fixed
        report.stats.append(st)
        updates[var] = (ds[var].dims, fixed.astype(arr.dtype), arr.dtype)

    dist_fallback_ref = repaired_2d_dist.get("DIST", hav_dist_est)

    # 2. Repair 3D auto distance & time matrices per time period across SOV/HOV2/HOV3 families.
    for free_prefix, toll_prefix in AUTO_FAMILIES:
        for var in (f"{free_prefix}_DIST", f"{toll_prefix}_DIST"):
            if var not in ds.data_vars or "time_period" not in ds[var].dims:
                continue
            orig_dtype = ds[var].dtype
            full = np.asarray(ds[var].values, dtype=np.float64).copy()
            is_free = var == f"{free_prefix}_DIST"
            for idx, tp in enumerate(periods):
                st_ref: np.ndarray | None = None
                if is_free:
                    if f"{toll_prefix}_DIST" in ds.data_vars:
                        st_ref = np.asarray(
                            ds[f"{toll_prefix}_DIST"].sel(time_period=tp).values,
                            dtype=np.float64,
                        )
                    elif "SOVTOLL_DIST" in ds.data_vars:
                        st_ref = np.asarray(
                            ds["SOVTOLL_DIST"].sel(time_period=tp).values,
                            dtype=np.float64,
                        )
                fixed, st = _repair_distance_2d(
                    var,
                    full[idx],
                    offdiag=offdiag,
                    sovtoll_dist_ref=st_ref,
                    hav_dist_est=dist_fallback_ref,
                )
                st.time_period = tp
                full[idx] = fixed
                report.stats.append(st)
            updates[var] = (ds[var].dims, full.astype(orig_dtype), orig_dtype)

    sov_speeds_by_tp: dict[str, float] = {}
    for free_prefix, toll_prefix in AUTO_FAMILIES:
        for var, dist_var in (
            (f"{free_prefix}_TIME", f"{free_prefix}_DIST"),
            (f"{toll_prefix}_TIME", f"{toll_prefix}_DIST"),
        ):
            if var not in ds.data_vars or "time_period" not in ds[var].dims:
                continue
            orig_dtype = ds[var].dtype
            full = np.asarray(ds[var].values, dtype=np.float64).copy()
            is_free = var == f"{free_prefix}_TIME"
            for idx, tp in enumerate(periods):
                raw_time = np.asarray(
                    ds[var].sel(time_period=tp).values, dtype=np.float64
                )
                dist_tp = (
                    updates[dist_var][1][idx].astype(np.float64)
                    if dist_var in updates
                    else (
                        np.asarray(
                            ds[dist_var].sel(time_period=tp).values, dtype=np.float64
                        )
                        if dist_var in ds.data_vars
                        else dist_fallback_ref
                    )
                )
                speed_mph: float | None = None
                if dist_tp is not None:
                    try:
                        speed_mph = _fit_speed_mph(
                            dist_tp, raw_time, offdiag, args.fit_min_miles
                        )
                        if var == "SOV_TIME":
                            sov_speeds_by_tp[tp] = speed_mph
                            report.long_haul_speeds_mph[tp] = round(speed_mph, 4)
                    except ValueError:
                        speed_mph = sov_speeds_by_tp.get(tp)
                elif not is_free or var != "SOV_TIME":
                    speed_mph = sov_speeds_by_tp.get(tp)
                st_time_ref: np.ndarray | None = None
                if is_free:
                    if f"{toll_prefix}_TIME" in ds.data_vars:
                        st_time_ref = np.asarray(
                            ds[f"{toll_prefix}_TIME"].sel(time_period=tp).values,
                            dtype=np.float64,
                        )
                    elif "SOVTOLL_TIME" in ds.data_vars:
                        st_time_ref = np.asarray(
                            ds["SOVTOLL_TIME"].sel(time_period=tp).values,
                            dtype=np.float64,
                        )
                fixed, st = _repair_time_2d(
                    var,
                    tp,
                    raw_time,
                    offdiag=offdiag,
                    sovtoll_time_ref=st_time_ref,
                    dist_est=dist_tp,
                    speed_mph=speed_mph,
                    cap_minutes=args.sov_cap_minutes if is_free else 0.0,
                )
                full[idx] = fixed
                report.stats.append(st)
            updates[var] = (ds[var].dims, full.astype(orig_dtype), orig_dtype)

    # 3. Derived non-motorized times from observed median min/mi ratio.
    for time_var, dist_var in (("WALK_TIME", "DISTWALK"), ("BIKE_TIME", "DISTBIKE")):
        if time_var not in ds.data_vars or "time_period" in ds[time_var].dims:
            continue
        dist_arr = repaired_2d_dist.get(dist_var)
        if dist_arr is None:
            continue
        arr = np.asarray(ds[time_var].values)
        ratio = _fit_min_per_mile(dist_arr, np.asarray(arr, dtype=np.float64), offdiag)
        if ratio is None:
            continue
        report.derived_ratios_min_per_mi[time_var] = round(ratio, 6)
        fixed, st = _repair_derived_time_2d(
            time_var, arr, dist_arr, offdiag=offdiag, min_per_mile=ratio
        )
        report.stats.append(st)
        updates[time_var] = (ds[time_var].dims, fixed.astype(arr.dtype), arr.dtype)

    if out_path is not None:
        if out_path.exists():
            raise FileExistsError(f"Output path already exists: {out_path}")
        out_ds = ds.copy()
        for var, (dims, data, _dtype) in updates.items():
            out_ds[var] = (dims, data, ds[var].attrs)
        out_ds.to_zarr(out_path, mode="w")

    return report


def _repair_omx(args: argparse.Namespace) -> RepairReport:
    import h5py

    in_path: Path = args.input.expanduser().resolve()
    out_path: Path | None = None if args.dry_run else args.output.expanduser().resolve()
    if out_path is not None and out_path == in_path:
        raise ValueError(
            "Refusing to overwrite input OMX in place; choose a different --output path."
        )
    if out_path is not None and out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")

    work_path = in_path
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(in_path, out_path)
        work_path = out_path

    mode = "r" if args.dry_run else "r+"
    with h5py.File(work_path, mode=mode) as f:
        data_group = f.get("data") or f.get("DATA")
        if not isinstance(data_group, h5py.Group):
            raise ValueError(f"OMX file {in_path} is missing a /data group.")
        names = set(data_group.keys())
        if "SHAPE" in f.attrs:
            shape_attr = f.attrs["SHAPE"]
            n_zones, n_cols = int(shape_attr[0]), int(shape_attr[1])
        elif names:
            first_ds = data_group[sorted(names)[0]]
            n_zones, n_cols = int(first_ds.shape[0]), int(first_ds.shape[1])
        else:
            raise ValueError(f"OMX file {in_path} has no matrices under /data.")
        if n_zones != n_cols:
            raise ValueError(
                f"Expected square OMX matrix, got shape {(n_zones, n_cols)}."
            )
        offdiag = _offdiag_mask(n_zones)
        zone_ids: np.ndarray | None = None
        lookup_group = f.get("lookup") or f.get("LOOKUP")
        if isinstance(lookup_group, h5py.Group):
            for lkey in ("TAZ", "zone_number", "zone_id"):
                if lkey in lookup_group:
                    zone_ids = np.asarray(lookup_group[lkey][...], dtype=np.int64)
                    break
            if zone_ids is None:
                lookup_keys = sorted(lookup_group.keys())
                if lookup_keys:
                    zone_ids = np.asarray(
                        lookup_group[lookup_keys[0]][...], dtype=np.int64
                    )

        report = RepairReport(
            input_path=str(in_path),
            output_path=str(out_path) if out_path else None,
            dry_run=args.dry_run,
            store_format="omx",
            n_zones=n_zones,
            sov_cap_minutes=args.sov_cap_minutes,
            fit_min_miles=args.fit_min_miles,
            zones_path=str(args.zones.expanduser().resolve()) if args.zones else None,
        )

        hav_dist_est: np.ndarray | None = None
        if args.zones is not None:
            lat, lon = _load_centroids_latlon(
                args.zones.expanduser().resolve(),
                zone_ids=zone_ids,
                n_zones=n_zones,
                zone_id_col=args.zone_id_col,
                lon_col=args.lon_col,
                lat_col=args.lat_col,
            )
            hav_miles = _haversine_matrix_miles(lat, lon)
            if "DIST" in names:
                circuity = _fit_circuity(
                    np.asarray(data_group["DIST"][...]),
                    hav_miles,
                    offdiag,
                    args.fit_min_miles,
                )
                report.circuity_factor = round(circuity, 6)
                hav_dist_est = hav_miles * circuity
            else:
                hav_dist_est = hav_miles

        def _get(mat_name: str) -> np.ndarray | None:
            return np.asarray(data_group[mat_name][...]) if mat_name in names else None

        def _put(mat_name: str, data: np.ndarray) -> None:
            if not args.dry_run:
                data_group[mat_name][...] = data

        # Best available SOVTOLL distance across periods for 2D distance fallbacks.
        sovtoll_dist_ref: np.ndarray | None = None
        for tp in DEFAULT_TIME_PERIODS:
            cand = _get(f"SOVTOLL_DIST__{tp}")
            if cand is None:
                continue
            cand_f = cand.astype(np.float64)
            if sovtoll_dist_ref is None:
                sovtoll_dist_ref = cand_f.copy()
            else:
                fill = (
                    _missing_mask(sovtoll_dist_ref, offdiag)
                    & np.isfinite(cand_f)
                    & (cand_f > 0.0)
                )
                sovtoll_dist_ref[fill] = cand_f[fill]

        repaired_2d_dist: dict[str, np.ndarray] = {}
        for var in ("DIST", "DISTWALK", "DISTBIKE"):
            arr = _get(var)
            if arr is None:
                continue
            fixed, st = _repair_distance_2d(
                var,
                arr,
                offdiag=offdiag,
                sovtoll_dist_ref=sovtoll_dist_ref,
                hav_dist_est=hav_dist_est,
            )
            repaired_2d_dist[var] = fixed
            report.stats.append(st)
            _put(var, fixed.astype(arr.dtype))

        dist_fallback_ref = repaired_2d_dist.get("DIST", hav_dist_est)

        repaired_3d: dict[str, np.ndarray] = {}
        for tp in DEFAULT_TIME_PERIODS:
            raw_sovtoll_dist = _get(f"SOVTOLL_DIST__{tp}")
            raw_sovtoll_time = _get(f"SOVTOLL_TIME__{tp}")
            sov_speed_tp: float | None = None
            for free_prefix, toll_prefix in AUTO_FAMILIES:
                paired_toll_dist = _get(f"{toll_prefix}_DIST__{tp}")
                free_dist_ref = (
                    paired_toll_dist.astype(np.float64)
                    if paired_toll_dist is not None
                    else (
                        raw_sovtoll_dist.astype(np.float64)
                        if raw_sovtoll_dist is not None
                        else None
                    )
                )
                for prefix in (free_prefix, toll_prefix):
                    var = f"{prefix}_DIST"
                    mat = f"{var}__{tp}"
                    arr = _get(mat)
                    if arr is None:
                        continue
                    fixed, st = _repair_distance_2d(
                        var,
                        arr,
                        offdiag=offdiag,
                        sovtoll_dist_ref=free_dist_ref
                        if prefix == free_prefix
                        else None,
                        hav_dist_est=dist_fallback_ref,
                    )
                    st.time_period = tp
                    repaired_3d[mat] = fixed
                    report.stats.append(st)
                    _put(mat, fixed.astype(arr.dtype))

                paired_toll_time = _get(f"{toll_prefix}_TIME__{tp}")
                free_time_ref = (
                    paired_toll_time.astype(np.float64)
                    if paired_toll_time is not None
                    else (
                        raw_sovtoll_time.astype(np.float64)
                        if raw_sovtoll_time is not None
                        else None
                    )
                )
                for prefix in (free_prefix, toll_prefix):
                    var = f"{prefix}_TIME"
                    dist_prefix = f"{prefix}_DIST"
                    mat = f"{var}__{tp}"
                    arr = _get(mat)
                    if arr is None:
                        continue
                    dist_tp = repaired_3d.get(f"{dist_prefix}__{tp}", dist_fallback_ref)
                    speed_mph: float | None = None
                    if dist_tp is not None:
                        try:
                            speed_mph = _fit_speed_mph(
                                dist_tp,
                                arr.astype(np.float64),
                                offdiag,
                                args.fit_min_miles,
                            )
                            if var == "SOV_TIME":
                                sov_speed_tp = speed_mph
                                report.long_haul_speeds_mph[tp] = round(speed_mph, 4)
                        except ValueError:
                            speed_mph = sov_speed_tp
                    else:
                        speed_mph = sov_speed_tp
                    fixed, st = _repair_time_2d(
                        var,
                        tp,
                        arr,
                        offdiag=offdiag,
                        sovtoll_time_ref=free_time_ref
                        if prefix == free_prefix
                        else None,
                        dist_est=dist_tp,
                        speed_mph=speed_mph,
                        cap_minutes=args.sov_cap_minutes
                        if prefix == free_prefix
                        else 0.0,
                    )
                    report.stats.append(st)
                    _put(mat, fixed.astype(arr.dtype))

        for time_var, dist_var in (
            ("WALK_TIME", "DISTWALK"),
            ("BIKE_TIME", "DISTBIKE"),
        ):
            arr = _get(time_var)
            dist_arr = repaired_2d_dist.get(dist_var)
            if arr is None or dist_arr is None:
                continue
            ratio = _fit_min_per_mile(dist_arr, arr.astype(np.float64), offdiag)
            if ratio is None:
                continue
            report.derived_ratios_min_per_mi[time_var] = round(ratio, 6)
            fixed, st = _repair_derived_time_2d(
                time_var, arr, dist_arr, offdiag=offdiag, min_per_mile=ratio
            )
            report.stats.append(st)
            _put(time_var, fixed.astype(arr.dtype))

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Input .omx or .zarr skim store.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .omx or .zarr path (required unless --dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print repair report without writing output.",
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=None,
        help="Optional TAZ centroids CSV/Parquet or GeoJSON/SHP for Tier 3 haversine fallback.",
    )
    parser.add_argument(
        "--zone-id-col",
        type=str,
        default=None,
        help="Zone ID column name in --zones (must match 1..N TAZ IDs).",
    )
    parser.add_argument(
        "--lon-col",
        type=str,
        default=None,
        help="Longitude column name for tabular --zones files.",
    )
    parser.add_argument(
        "--lat-col",
        type=str,
        default=None,
        help="Latitude column name for tabular --zones files.",
    )
    parser.add_argument(
        "--sov-cap-minutes",
        type=float,
        default=120.0,
        help="Minimum imputed SOV_TIME in minutes (default: 120.0; set 0 to disable).",
    )
    parser.add_argument(
        "--fit-min-miles",
        type=float,
        default=40.0,
        help="Minimum distance (mi) for fitting circuity and long-haul speed (default: 40.0).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write JSON audit report.",
    )
    parser.add_argument(
        "--consist-db",
        type=Path,
        default=None,
        help="Optional Consist DuckDB path to record this repair step with input/output lineage.",
    )
    parser.add_argument(
        "--consist-run-dir",
        type=Path,
        default=None,
        help="Optional Consist run_dir (defaults to --output parent).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional Consist run_id (defaults to skim_zero_od_repair_<timestamp>).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="skim_zero_od_repair",
        help="Consist model name (default: skim_zero_od_repair).",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional simulation year to record on the Consist run.",
    )
    parser.add_argument(
        "--tag",
        dest="tags",
        action="append",
        default=[],
        help="Optional Consist run tag (repeatable).",
    )
    args = parser.parse_args()

    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is set.")

    in_path: Path = args.input.expanduser().resolve()
    suffix = in_path.suffix.lower()
    if suffix not in {".omx", ".zarr"}:
        parser.error(
            f"Unsupported input format '{in_path.suffix}'; expected .omx or .zarr."
        )

    def _run_repair() -> RepairReport:
        return _repair_omx(args) if suffix == ".omx" else _repair_zarr(args)

    def _write_json_report(report: RepairReport) -> Path | None:
        if args.report_json is None:
            return None
        rp = args.report_json.expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {rp}")
        return rp

    if args.consist_db is not None and not args.dry_run:
        import consist

        db_path = args.consist_db.expanduser().resolve()
        out_path = args.output.expanduser().resolve()
        run_dir = (args.consist_run_dir or out_path.parent).expanduser().resolve()
        run_id = (
            args.run_id
            or f"{args.model_name}_{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        )
        config = {
            "sov_cap_minutes": args.sov_cap_minutes,
            "fit_min_miles": args.fit_min_miles,
            "zone_id_col": args.zone_id_col,
            "lon_col": args.lon_col,
            "lat_col": args.lat_col,
            "store_format": suffix.lstrip("."),
            "heuristic": "3-tier:sovtoll->transpose->haversine",
        }
        tracker = consist.Tracker(run_dir=run_dir, db_path=db_path)
        with tracker.start_run(
            run_id,
            model=args.model_name,
            config=config,
            year=args.year,
            tags=args.tags or ["skims", "repair", "zero-od"],
        ):
            tracker.log_input(in_path, key="input_skims")
            if args.zones is not None:
                tracker.log_input(args.zones.expanduser().resolve(), key="zones")
            report = _run_repair()
            _print_report(report)
            report_path = _write_json_report(report)
            summary_facet = {
                "n_zones": report.n_zones,
                "circuity_factor": report.circuity_factor,
                "total_zero_before": sum(s.offdiag_zero_before for s in report.stats),
                "total_zero_after": sum(s.offdiag_zero_after for s in report.stats),
                "filled_sovtoll": sum(s.filled_sovtoll for s in report.stats),
                "filled_transpose": sum(s.filled_transpose for s in report.stats),
                "filled_haversine": sum(s.filled_haversine for s in report.stats),
                "filled_ratio": sum(s.filled_ratio for s in report.stats),
            }
            tracker.log_artifact(
                out_path, key="output_skims", direction="output", facet=summary_facet
            )
            if report_path is not None:
                tracker.log_artifact(
                    report_path, key="repair_report", direction="output"
                )
        print(f"\nRecorded Consist run: run_id={run_id} db={db_path}")
    else:
        report = _run_repair()
        _print_report(report)
        _write_json_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
