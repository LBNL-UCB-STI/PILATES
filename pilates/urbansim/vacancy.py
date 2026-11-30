"""Coupler residential vacancy clamping and housing-stock diagnostics for UrbanSim."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Mapping, Optional
import zlib

import h5py
import numpy as np
import pandas as pd

from pilates.config.models import (
    PilatesConfig,
    SettingsLike,
    UrbanSimConfig,
    UrbanSimVacancyPolicyConfig,
)
from pilates.utils.settings_helper import get as get_setting
from pilates.utils.usim_h5 import resolve_usim_h5_table_key

logger = logging.getLogger(__name__)

_VACANCY_FLOAT_TOLERANCE = 1e-4
_UNPLACED_SENTINELS = frozenset({"", "-1", "-1.0", "nan", "none", "<na>"})


@dataclass(frozen=True, slots=True)
class VacancySanitizationReport:
    """Summary of housing-stock counts and any coupler clamping applied."""

    households: int
    initial_units: int
    final_units: int
    unplaced_units_found: int
    dropped_unplaced: int
    dropped_synthetic_vacant: int
    dropped_base_vacant: int
    initial_vacancy: float
    final_vacancy: float
    modified: bool


def resolve_urbansim_vacancy_policy(
    settings: SettingsLike | None,
) -> tuple[UrbanSimVacancyPolicyConfig, int]:
    """Resolve the active vacancy policy and base-stock year cutoff from settings."""
    if settings is None:
        return UrbanSimVacancyPolicyConfig(), 2017

    urbansim_cfg = (
        settings.urbansim
        if isinstance(settings, PilatesConfig)
        else get_setting(settings, "urbansim")
    )
    raw_policy = (
        urbansim_cfg.vacancy_policy
        if isinstance(urbansim_cfg, UrbanSimConfig)
        else get_setting(urbansim_cfg, "vacancy_policy")
        if urbansim_cfg is not None
        else None
    )
    if isinstance(raw_policy, UrbanSimVacancyPolicyConfig):
        policy = raw_policy
    elif isinstance(raw_policy, Mapping):
        policy = UrbanSimVacancyPolicyConfig.model_validate(raw_policy)
    else:
        policy = UrbanSimVacancyPolicyConfig()

    if policy.preserve_year_built_through is not None:
        cutoff = int(policy.preserve_year_built_through)
    else:
        start_year = get_setting(settings, "run.start_year")
        cutoff = (
            int(start_year)
            if isinstance(start_year, (int, str)) and not isinstance(start_year, bool)
            else 2017
        )

    return policy, cutoff


def _normalize_block_ids(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    text = text.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    lowered = text.str.lower()
    is_unplaced = (
        series.isna() | lowered.isin(_UNPLACED_SENTINELS) | text.str.startswith("-")
    )
    # Pad 14-digit numeric Census block GEOIDs where a leading '0' was stripped.
    needs_zfill = (~is_unplaced) & text.str.isdigit() & (text.str.len() == 14)
    if needs_zfill.any():
        text = text.where(~needs_zfill, text.str.zfill(15))
    return text.where(~is_unplaced, "-1")


def _unplaced_unit_mask(units_df: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    if "block_id" in units_df.columns:
        norm_blocks = _normalize_block_ids(units_df["block_id"])
        unplaced = (norm_blocks == "-1").to_numpy(dtype=bool, copy=False)
    else:
        norm_blocks = pd.Series(["0"] * len(units_df), index=units_df.index)
        unplaced = np.zeros(len(units_df), dtype=bool)

    if "lcm_county_id" in units_df.columns:
        county_text = (
            units_df["lcm_county_id"]
            .astype(str)
            .str.strip()
            .str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
        )
        county_lower = county_text.str.lower()
        county_unplaced = (
            units_df["lcm_county_id"].isna()
            | county_lower.isin(_UNPLACED_SENTINELS)
            | county_text.str.startswith("-")
        ).to_numpy(dtype=bool, copy=False)
        unplaced = unplaced | county_unplaced

    return unplaced, norm_blocks


def _allocate_proportional_drops_across_blocks(
    tier_blocks: np.ndarray,
    drops_requested: int,
    rng: np.random.Generator,
) -> dict[str, int]:
    """Allocate exact integer drops proportionally across blocks via largest remainder."""
    if drops_requested <= 0 or len(tier_blocks) == 0:
        return {}

    unique_blocks, counts = np.unique(tier_blocks, return_counts=True)
    total_available = int(counts.sum())
    if drops_requested >= total_available:
        return {
            str(block): int(count)
            for block, count in zip(unique_blocks, counts, strict=True)
        }

    counts_i64 = counts.astype(np.int64, copy=False)
    scaled = counts_i64 * int(drops_requested)
    floors = scaled // total_available
    remainders = scaled % total_available
    shortfall = int(drops_requested - int(floors.sum()))

    if shortfall > 0:
        tie_breaker = rng.permutation(len(unique_blocks))
        # np.lexsort sorts ascending by last key primary; negate remainders for descending.
        priority_order = np.lexsort((tie_breaker, -remainders))
        floors = floors.copy()
        floors[priority_order[:shortfall]] += 1

    return {
        str(block): int(drop_count)
        for block, drop_count in zip(unique_blocks, floors, strict=True)
        if drop_count > 0
    }


def clamp_residential_units_table(
    units_df: pd.DataFrame,
    households_df: pd.DataFrame,
    *,
    policy: UrbanSimVacancyPolicyConfig,
    preserve_year_cutoff: int,
    context_year: Optional[int] = None,
) -> tuple[pd.DataFrame, VacancySanitizationReport]:
    """Clamp excess and unplaced residential units while preserving block occupancy."""
    n_hh = int(len(households_df))
    n_initial = int(len(units_df))
    initial_vacancy = 1.0 - (n_hh / n_initial) if n_initial > 0 else 0.0

    unplaced_mask, norm_unit_blocks = _unplaced_unit_mask(units_df)
    unplaced_found = int(unplaced_mask.sum())

    if not policy.enabled or n_initial == 0:
        return units_df, VacancySanitizationReport(
            households=n_hh,
            initial_units=n_initial,
            final_units=n_initial,
            unplaced_units_found=unplaced_found,
            dropped_unplaced=0,
            dropped_synthetic_vacant=0,
            dropped_base_vacant=0,
            initial_vacancy=initial_vacancy,
            final_vacancy=initial_vacancy,
            modified=False,
        )

    all_positions = np.arange(n_initial, dtype=np.int64)
    if policy.drop_unplaced_units and unplaced_found > 0:
        active_positions = all_positions[~unplaced_mask]
        dropped_unplaced = unplaced_found
    else:
        active_positions = all_positions
        dropped_unplaced = 0

    n_after_unplaced = int(len(active_positions))
    vacancy_after_unplaced = (
        1.0 - (n_hh / n_after_unplaced) if n_after_unplaced > 0 else 0.0
    )

    effective_cap = policy.effective_input_vacancy_rate
    trigger_ceiling = (
        policy.max_tolerated_vacancy_rate
        if policy.max_tolerated_vacancy_rate is not None
        else effective_cap + _VACANCY_FLOAT_TOLERANCE
    )

    if vacancy_after_unplaced <= trigger_ceiling or n_after_unplaced == 0:
        if dropped_unplaced == 0:
            return units_df, VacancySanitizationReport(
                households=n_hh,
                initial_units=n_initial,
                final_units=n_initial,
                unplaced_units_found=unplaced_found,
                dropped_unplaced=0,
                dropped_synthetic_vacant=0,
                dropped_base_vacant=0,
                initial_vacancy=initial_vacancy,
                final_vacancy=initial_vacancy,
                modified=False,
            )
        cleaned = units_df.iloc[active_positions].copy()
        return cleaned, VacancySanitizationReport(
            households=n_hh,
            initial_units=n_initial,
            final_units=n_after_unplaced,
            unplaced_units_found=unplaced_found,
            dropped_unplaced=dropped_unplaced,
            dropped_synthetic_vacant=0,
            dropped_base_vacant=0,
            initial_vacancy=initial_vacancy,
            final_vacancy=vacancy_after_unplaced,
            modified=True,
        )

    # If unplaced units had been kept (drop_unplaced_units=False) when above ceiling,
    # drop them first before touching placed units.
    if not policy.drop_unplaced_units and unplaced_found > 0:
        target_total = max(n_hh, int(round(n_hh / (1.0 - effective_cap))))
        needed_total_drops = max(0, n_initial - target_total)
        unplaced_positions = all_positions[unplaced_mask]
        if needed_total_drops <= unplaced_found:
            keep_mask = np.ones(n_initial, dtype=bool)
            keep_mask[unplaced_positions[:needed_total_drops]] = False
            cleaned = units_df.iloc[keep_mask].copy()
            final_n = int(len(cleaned))
            final_vac = 1.0 - (n_hh / final_n) if final_n > 0 else 0.0
            return cleaned, VacancySanitizationReport(
                households=n_hh,
                initial_units=n_initial,
                final_units=final_n,
                unplaced_units_found=unplaced_found,
                dropped_unplaced=needed_total_drops,
                dropped_synthetic_vacant=0,
                dropped_base_vacant=0,
                initial_vacancy=initial_vacancy,
                final_vacancy=final_vac,
                modified=True,
            )
        active_positions = all_positions[~unplaced_mask]
        dropped_unplaced = unplaced_found
        n_after_unplaced = int(len(active_positions))

    target_units = max(n_hh, int(round(n_hh / (1.0 - effective_cap))))
    excess_placed_to_drop = max(0, n_after_unplaced - target_units)
    if excess_placed_to_drop == 0:
        cleaned = (
            units_df.iloc[active_positions].copy() if dropped_unplaced > 0 else units_df
        )
        final_vac = 1.0 - (n_hh / len(cleaned)) if len(cleaned) > 0 else 0.0
        return cleaned, VacancySanitizationReport(
            households=n_hh,
            initial_units=n_initial,
            final_units=int(len(cleaned)),
            unplaced_units_found=unplaced_found,
            dropped_unplaced=dropped_unplaced,
            dropped_synthetic_vacant=0,
            dropped_base_vacant=0,
            initial_vacancy=initial_vacancy,
            final_vacancy=final_vac,
            modified=dropped_unplaced > 0,
        )

    seed_material = f"urbansim_vacancy|{policy.random_seed}|{context_year or 0}".encode(
        "utf-8"
    )
    rng = np.random.default_rng(zlib.crc32(seed_material))

    active_blocks = norm_unit_blocks.iloc[active_positions].to_numpy(dtype=str)
    if "block_id" in households_df.columns and n_hh > 0:
        hh_blocks = _normalize_block_ids(households_df["block_id"])
        hh_counts_by_block = hh_blocks[hh_blocks != "-1"].value_counts()
    else:
        hh_counts_by_block = pd.Series(dtype="int64")

    if "year_built" in units_df.columns:
        raw_years = pd.to_numeric(
            units_df["year_built"].iloc[active_positions], errors="coerce"
        )
        year_values = raw_years.fillna(-1).to_numpy(dtype=np.int64)
        is_synthetic = (year_values > int(preserve_year_cutoff)).astype(np.int8)
    else:
        year_values = np.full(n_after_unplaced, -1, dtype=np.int64)
        is_synthetic = np.zeros(n_after_unplaced, dtype=np.int8)

    # Sort within each block: base stock before synthetic stock, older year_built before
    # newer year_built, then deterministic random tie-breaker so newest synthetic units
    # sit at the tail of every block.
    row_tie_breaker = rng.permutation(n_after_unplaced)
    order = np.lexsort((row_tie_breaker, year_values, is_synthetic, active_blocks))

    sorted_positions = active_positions[order]
    sorted_blocks = active_blocks[order]
    sorted_is_synthetic = is_synthetic[order].astype(bool)

    # Compute within-block rank (0, 1, ..., U_b - 1) on sorted_blocks
    block_change = np.empty(n_after_unplaced, dtype=bool)
    block_change[0] = True
    block_change[1:] = sorted_blocks[1:] != sorted_blocks[:-1]
    group_starts = np.maximum.accumulate(
        np.where(block_change, np.arange(n_after_unplaced), 0)
    )
    within_block_rank = np.arange(n_after_unplaced) - group_starts

    block_hh_floor = (
        pd.Series(sorted_blocks)
        .map(hh_counts_by_block)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    is_droppable_vacant = within_block_rank >= block_hh_floor

    # Tier A: synthetic vacant surplus (year_built > preserve_year_cutoff)
    tier_a_mask = is_droppable_vacant & sorted_is_synthetic
    # Tier B: base-stock vacant surplus (only used if Tier A is insufficient)
    tier_b_mask = is_droppable_vacant & (~sorted_is_synthetic)

    drop_sorted_mask = np.zeros(n_after_unplaced, dtype=bool)

    def _select_tail_drops_in_tier(tier_mask: np.ndarray, k_drops: int) -> int:
        if k_drops <= 0 or not tier_mask.any():
            return 0
        tier_indices = np.flatnonzero(tier_mask)
        tier_blocks = sorted_blocks[tier_indices]
        drops_by_block = _allocate_proportional_drops_across_blocks(
            tier_blocks, k_drops, rng
        )
        if not drops_by_block:
            return 0
        # tier_blocks is already contiguous per block because sorted_blocks is grouped!
        t_len = len(tier_blocks)
        t_change = np.empty(t_len, dtype=bool)
        t_change[0] = True
        t_change[1:] = tier_blocks[1:] != tier_blocks[:-1]
        start_idx = np.flatnonzero(t_change)
        end_idx = np.append(start_idx[1:], t_len)
        dropped_here = 0
        for s_i, e_i in zip(start_idx, end_idx, strict=True):
            block_key = str(tier_blocks[s_i])
            d_b = drops_by_block.get(block_key, 0)
            if d_b > 0:
                # Take the LAST d_b elements in this block's tier (newest synthetic first)
                chosen = tier_indices[e_i - d_b : e_i]
                drop_sorted_mask[chosen] = True
                dropped_here += len(chosen)
        return dropped_here

    dropped_synthetic = _select_tail_drops_in_tier(tier_a_mask, excess_placed_to_drop)
    remaining_to_drop = excess_placed_to_drop - dropped_synthetic
    dropped_base = _select_tail_drops_in_tier(tier_b_mask, remaining_to_drop)

    surviving_positions = np.sort(sorted_positions[~drop_sorted_mask])
    cleaned = units_df.iloc[surviving_positions].copy()
    final_units = int(len(cleaned))
    final_vacancy = 1.0 - (n_hh / final_units) if final_units > 0 else 0.0

    return cleaned, VacancySanitizationReport(
        households=n_hh,
        initial_units=n_initial,
        final_units=final_units,
        unplaced_units_found=unplaced_found,
        dropped_unplaced=dropped_unplaced,
        dropped_synthetic_vacant=dropped_synthetic,
        dropped_base_vacant=dropped_base,
        initial_vacancy=initial_vacancy,
        final_vacancy=final_vacancy,
        modified=(dropped_unplaced + dropped_synthetic + dropped_base) > 0,
    )


def log_vacancy_sanitization_report(
    report: VacancySanitizationReport,
    *,
    stage_label: str,
    policy: UrbanSimVacancyPolicyConfig,
) -> None:
    """Emit structured log messages when housing-stock sanitization runs."""
    if not report.modified:
        logger.info(
            "[UrbanSim Vacancy][%s] Stock within policy: households=%s, units=%s "
            "(vacancy=%.2f%%, cap=%.2f%%, unplaced=%s).",
            stage_label,
            f"{report.households:,}",
            f"{report.final_units:,}",
            report.final_vacancy * 100.0,
            policy.effective_input_vacancy_rate * 100.0,
            f"{report.unplaced_units_found:,}",
        )
        return

    total_dropped = (
        report.dropped_unplaced
        + report.dropped_synthetic_vacant
        + report.dropped_base_vacant
    )
    logger.warning(
        "[UrbanSim Vacancy][%s] Clamped excess housing stock: %s -> %s units for %s "
        "households (vacancy %.2f%% -> %.2f%%; container target ~%.2f%%). "
        "Dropped %s total (unplaced=%s, synthetic_vacant=%s, base_vacant=%s).",
        stage_label,
        f"{report.initial_units:,}",
        f"{report.final_units:,}",
        f"{report.households:,}",
        report.initial_vacancy * 100.0,
        report.final_vacancy * 100.0,
        report.final_vacancy * policy.container_vacancy_multiplier * 100.0,
        f"{total_dropped:,}",
        f"{report.dropped_unplaced:,}",
        f"{report.dropped_synthetic_vacant:,}",
        f"{report.dropped_base_vacant:,}",
    )


def summarize_urbansim_housing_stock(
    h5_path: Path,
    *,
    year: Optional[int] = None,
    require_tables: bool = False,
) -> Optional[VacancySanitizationReport]:
    """Inspect an UrbanSim HDF5 datastore and return housing-stock counts.

    Returns ``None`` when ``h5_path`` is a non-HDF5 stub file (such as byte stubs
    in unit tests). When ``require_tables`` is True on a real HDF5 file, raises
    ``RuntimeError`` if ``households`` or ``residential_units`` is missing or empty.
    """
    path = Path(h5_path)
    if not path.is_file() or not h5py.is_hdf5(path):
        return None

    with pd.HDFStore(str(path), mode="r") as store:
        hh_key = resolve_usim_h5_table_key(
            store,
            year=year,
            table="households",
            allow_root_fallback=True,
            nearest_year_fallback=False,
        )
        units_key = resolve_usim_h5_table_key(
            store,
            year=year,
            table="residential_units",
            allow_root_fallback=True,
            nearest_year_fallback=False,
        )
        missing = [k for k in (hh_key, units_key) if k not in store]
        if missing:
            if require_tables:
                raise RuntimeError(
                    f"UrbanSim datastore {path} is missing required housing tables "
                    f"{missing}; available={sorted(store.keys())}"
                )
            return None
        hh_df = store[hh_key]
        units_df = store[units_key]

    n_hh = int(len(hh_df))
    n_units = int(len(units_df))
    if require_tables and (n_hh == 0 or n_units == 0):
        raise RuntimeError(
            f"UrbanSim datastore {path} contains empty housing tables: "
            f"households={n_hh}, residential_units={n_units}"
        )
    unplaced_mask, _ = _unplaced_unit_mask(units_df)
    unplaced_count = int(unplaced_mask.sum())
    vacancy = 1.0 - (n_hh / n_units) if n_units > 0 else 0.0
    return VacancySanitizationReport(
        households=n_hh,
        initial_units=n_units,
        final_units=n_units,
        unplaced_units_found=unplaced_count,
        dropped_unplaced=0,
        dropped_synthetic_vacant=0,
        dropped_base_vacant=0,
        initial_vacancy=vacancy,
        final_vacancy=vacancy,
        modified=False,
    )


def sanitize_urbansim_datastore_file(
    datastore_path: Path,
    *,
    settings: SettingsLike | None,
    context_year: Optional[int] = None,
    stage_label: str = "stage_workspace",
) -> Optional[VacancySanitizationReport]:
    """Idempotently clamp a root-table UrbanSim datastore file via atomic rewrite.

    When no units need to be dropped, the file is not rewritten on disk. When
    clamping modifies ``residential_units``, all tables are copied to a fresh
    temporary HDF5 file opened with ``mode='w'`` and atomically ``os.replace``d
    so freed HDF5 pages are reclaimed immediately.
    """
    path = Path(datastore_path)
    policy, cutoff = resolve_urbansim_vacancy_policy(settings)
    if not policy.enabled or not path.is_file() or not h5py.is_hdf5(path):
        return None

    with pd.HDFStore(str(path), mode="r") as store:
        hh_key = resolve_usim_h5_table_key(
            store,
            year=context_year,
            table="households",
            allow_root_fallback=True,
            nearest_year_fallback=False,
        )
        units_key = resolve_usim_h5_table_key(
            store,
            year=context_year,
            table="residential_units",
            allow_root_fallback=True,
            nearest_year_fallback=False,
        )
        if hh_key not in store or units_key not in store:
            return None
        hh_df = store[hh_key]
        units_df = store[units_key]
        has_matching_root_units = (
            units_key != "/residential_units"
            and ("/residential_units" in store or "residential_units" in store)
            and ("/households" in store or "households" in store)
            and len(store["households"]) == len(hh_df)
        )

    cleaned_units, report = clamp_residential_units_table(
        units_df,
        hh_df,
        policy=policy,
        preserve_year_cutoff=cutoff,
        context_year=context_year,
    )
    log_vacancy_sanitization_report(report, stage_label=stage_label, policy=policy)
    if not report.modified:
        return report

    target_unit_keys = {units_key.lstrip("/")}
    if has_matching_root_units:
        target_unit_keys.add("residential_units")

    tmp_path = path.with_name(f".{path.stem}.sanitized.{os.getpid()}{path.suffix}")
    try:
        with pd.HDFStore(str(path), mode="r") as src_store, pd.HDFStore(
            str(tmp_path), mode="w"
        ) as dst_store:
            for key in src_store.keys():
                clean_key = key.lstrip("/")
                if clean_key in target_unit_keys:
                    dst_store[key] = cleaned_units
                else:
                    dst_store[key] = src_store[key]
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return report
