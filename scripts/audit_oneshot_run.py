#!/usr/bin/env python3
"""DuckDB-powered post-run audit for PILATES one-shot ActivitySim -> BEAM runs.

Designed to pressure-test DuckDB analytics over Consist-tracked Parquet/CSV
outputs and verify scaling levers, residual alignment, transit crowding,
denied-boarding forensics, parking spillover, and plan-memory readiness before
launching production plan-memory paper runs (SFBay & Seattle).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import duckdb
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "pilates").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)


def _header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def _sub(title: str) -> None:
    print(f"\n--- {title} ---")


def _q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def _print_df(df: pd.DataFrame, empty_msg: str = "(no rows)") -> None:
    if df.empty:
        print(empty_msg)
    else:
        print(df.to_string(index=False))


def discover_artifacts(
    run_dir: Path, project_root: Optional[Path] = None
) -> Dict[str, Path]:
    """Locate artifacts via Consist's resolve_artifact_path (recovery_roots), falling back to glob."""
    found: Dict[str, Path] = {}
    db_path = run_dir / ".consist" / "snapshots" / "latest" / "provenance.duckdb"
    proj = project_root or _REPO_ROOT

    consist_key_map = {
        "beam_plans_out": "beam_plans_out",
        "plans_beam_in": "plans_beam_in",
        "linkstats": "linkstats",
        "trips": "trips_asim_out",
        "tours": "tours_asim_out",
        "households": "households_asim_out",
        "persons": "persons_asim_out",
        "beam_plans_asim": "beam_plans_asim_out",
    }
    event_types = {
        "ev_modechoice": "ModeChoice",
        "ev_pathtraversal": "PathTraversal",
        "ev_replanning": "Replanning",
        "ev_parking": "ParkingEvent",
        "ev_leaving_parking": "LeavingParkingEvent",
        "ev_personcost": "PersonCost",
        "ev_enters_veh": "PersonEntersVehicle",
        "ev_reserve_rh": "ReserveRideHail",
    }

    if db_path.exists():
        try:
            from pilates.utils.consist_analysis import create_analysis_tracker

            tracker = create_analysis_tracker(
                db_path=db_path, archive_run_dir=run_dir, project_root=proj
            )
            orch_id = run_dir.name
            outputs = tracker.get_artifacts_for_run(orch_id).outputs
            for alias, key in consist_key_map.items():
                art = outputs.get(key)
                if art is not None:
                    resolved = tracker.resolve_artifact_path(
                        art, allow_recovery_roots=True
                    )
                    if resolved is not None and resolved.exists():
                        found[alias] = resolved
            for alias, ev_type in event_types.items():
                suffix = f"_type_{ev_type}"
                matches = [
                    art
                    for k, art in outputs.items()
                    if k.startswith("events_parquet_") and k.endswith(suffix)
                ]
                if matches:
                    resolved = tracker.resolve_artifact_path(
                        matches[-1], allow_recovery_roots=True
                    )
                    if resolved is not None and resolved.exists():
                        found[alias] = resolved
            if found:
                print(
                    f"[Consist] Resolved {len(found)} artifacts via tracker.resolve_artifact_path(allow_recovery_roots=True)"
                )
        except Exception as exc:
            print(
                f"[Consist] Falling back to directory scan ({type(exc).__name__}: {exc})"
            )

    # Fallback glob for any artifacts not resolved via Consist
    search_roots = []
    rec = run_dir / "consist-recovery"
    if rec.is_dir():
        search_roots.append(rec)
    search_roots.append(run_dir)

    patterns = {
        "beam_plans_out": "**/beam_plans_out.csv.gz",
        "plans_beam_in": "**/plans_beam_in.parquet",
        "linkstats": "**/beam_run/**/linkstats.parquet",
        "trips": "**/year-*-iteration-*/trips.parquet",
        "tours": "**/year-*-iteration-*/tours.parquet",
        "households": "**/year-*-iteration-*/households.parquet",
        "persons": "**/year-*-iteration-*/persons.parquet",
        "beam_plans_asim": "**/year-*-iteration-*/beam_plans.parquet",
        "ev_modechoice": "**/events_parquet_*_type_ModeChoice.parquet",
        "ev_pathtraversal": "**/events_parquet_*_type_PathTraversal.parquet",
        "ev_replanning": "**/events_parquet_*_type_Replanning.parquet",
        "ev_parking": "**/events_parquet_*_type_ParkingEvent.parquet",
        "ev_leaving_parking": "**/events_parquet_*_type_LeavingParkingEvent.parquet",
        "ev_personcost": "**/events_parquet_*_type_PersonCost.parquet",
        "ev_enters_veh": "**/events_parquet_*_type_PersonEntersVehicle.parquet",
        "ev_reserve_rh": "**/events_parquet_*_type_ReserveRideHail.parquet",
    }

    for key, pat in patterns.items():
        if key in found:
            continue
        for root in search_roots:
            hits = sorted(
                p for p in root.glob(pat) if "warmstart" not in p.name.lower()
            )
            if hits:
                found[key] = hits[0]
                break
    return found


def register_views(con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]) -> None:
    """Create DuckDB views for Parquet artifacts and materialize beam_plans_out once."""
    for name, path in artifacts.items():
        p_str = str(path).replace("'", "''")
        if name == "beam_plans_out" and path.suffix != ".parquet":
            # beam_plans_out.csv.gz has numeric ActivitySim personIds followed by
            # alphanumeric freight agent IDs (e.g. 'ft-f94a4b1') at the tail.
            # Read once into a temp table (avoiding repeated gzip scans) and split out freight.
            t0 = time.time()
            con.execute(
                f"""
                CREATE TEMP TABLE _beam_plans_out_raw AS
                SELECT
                    TRY_CAST(tripId AS BIGINT) AS tripId,
                    TRY_CAST(tourId AS BIGINT) AS tourId,
                    personId AS personId_raw,
                    TRY_CAST(personId AS BIGINT) AS personId,
                    TRY_CAST(planIndex AS BIGINT) AS planIndex,
                    TRY_CAST(planScore AS DOUBLE) AS planScore,
                    TRY_CAST(planSelected AS BOOLEAN) AS planSelected,
                    planElementType,
                    TRY_CAST(planElementIndex AS BIGINT) AS planElementIndex,
                    activityType,
                    TRY_CAST(legMode AS VARCHAR) AS legMode,
                    TRY_CAST(legDepartureTime AS DOUBLE) AS legDepartureTime,
                    TRY_CAST(trip_dur_min AS DOUBLE) AS trip_dur_min,
                    TRY_CAST(trip_cost_dollars AS DOUBLE) AS trip_cost_dollars,
                    TRY_CAST(legTravelTime AS DOUBLE) AS legTravelTime,
                    TRY_CAST(legRouteDistance AS DOUBLE) AS legRouteDistance,
                    tollChoice
                FROM read_csv_auto(
                    '{p_str}',
                    sample_size=20000,
                    types={{
                        'personId': 'VARCHAR',
                        'tripId': 'VARCHAR',
                        'tourId': 'VARCHAR',
                        'legRouteStartLink': 'VARCHAR',
                        'legRouteEndLink': 'VARCHAR',
                        'tollChoice': 'VARCHAR'
                    }}
                )
                """
            )
            counts = con.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE personId IS NOT NULL) AS n_person_rows,
                    COUNT(*) FILTER (WHERE personId IS NULL) AS n_non_person_rows,
                    COUNT(DISTINCT personId_raw) FILTER (WHERE personId IS NULL) AS n_freight_agents
                FROM _beam_plans_out_raw
                """
            ).fetchone()
            print(
                f"[DuckDB] Materialized beam_plans_out in {time.time() - t0:.1f}s "
                f"(person_rows={counts[0]:,}, freight/non-numeric_rows={counts[1]:,}, freight_agents={counts[2]:,})"
            )
            con.execute(
                "CREATE OR REPLACE VIEW beam_plans_out AS SELECT * FROM _beam_plans_out_raw WHERE personId IS NOT NULL"
            )
        elif path.suffix == ".parquet":
            con.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{p_str}')"
            )
        else:
            con.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_csv_auto('{p_str}', sample_size=20000)"
            )


def audit_plan_scores_and_residuals(
    con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]
) -> None:
    _header("1. PLAN-MEMORY SCORE (planScore) & V_exp - V_skim RESIDUAL AUDIT")
    if "beam_plans_out" not in artifacts:
        print("SKIP: beam_plans_out not found.")
        return

    _sub("1A. Person-day planScore distribution (planSelected = true)")
    df = _q(
        con,
        """
        WITH person_scores AS (
            SELECT
                personId,
                ANY_VALUE(planScore) AS plan_score,
                COUNT(*) FILTER (WHERE planElementType = 'leg') AS n_legs,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(legRouteDistance, 0) ELSE 0 END) / 1609.344 AS daily_miles,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(trip_dur_min, 0) ELSE 0 END) AS skim_dur_min,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(legTravelTime, 0) / 60.0 ELSE 0 END) AS real_dur_min,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(trip_cost_dollars, 0) ELSE 0 END) AS skim_cost_usd,
                BOOL_OR(legMode IN ('walk_transit', 'drive_transit', 'transit', 'bike_transit', 'ride_hail_transit')) AS has_transit,
                BOOL_OR(legMode IN ('ride_hail', 'ride_hail_pooled')) AS has_rh,
                BOOL_OR(legMode IN ('car', 'car_hov2', 'car_hov3')) AS has_car,
                BOOL_OR(legMode IN ('walk', 'bike')) AS has_active
            FROM beam_plans_out
            WHERE planSelected = TRUE
            GROUP BY personId
        )
        SELECT
            COUNT(*) AS n_persons,
            COUNT(*) FILTER (WHERE plan_score IS NULL OR isnan(plan_score) OR isinf(plan_score)) AS n_bad,
            COUNT(*) FILTER (WHERE plan_score = 0.0) AS n_zero,
            ROUND(AVG(plan_score), 4) AS mean,
            ROUND(STDDEV_POP(plan_score), 4) AS std,
            ROUND(QUANTILE_CONT(plan_score, 0.01), 3) AS p01,
            ROUND(QUANTILE_CONT(plan_score, 0.05), 3) AS p05,
            ROUND(QUANTILE_CONT(plan_score, 0.10), 3) AS p10,
            ROUND(QUANTILE_CONT(plan_score, 0.25), 3) AS p25,
            ROUND(QUANTILE_CONT(plan_score, 0.50), 3) AS p50,
            ROUND(QUANTILE_CONT(plan_score, 0.75), 3) AS p75,
            ROUND(QUANTILE_CONT(plan_score, 0.90), 3) AS p90,
            ROUND(QUANTILE_CONT(plan_score, 0.99), 3) AS p99,
            ROUND(MIN(plan_score), 2) AS min_val,
            ROUND(MAX(plan_score), 2) AS max_val
        FROM person_scores
        """,
    )
    _print_df(df)

    _sub("1B. planScore by Person Mode Profile (and Replanning flag)")
    has_rep = "ev_replanning" in artifacts
    rep_cte = (
        """
        rep_persons AS (
            SELECT DISTINCT TRY_CAST(person AS BIGINT) AS person_id FROM ev_replanning
        )
        """
        if has_rep
        else "rep_persons AS (SELECT CAST(NULL AS BIGINT) AS person_id WHERE FALSE)"
    )
    df = _q(
        con,
        f"""
        WITH {rep_cte},
        person_scores AS (
            SELECT
                b.personId,
                ANY_VALUE(b.planScore) AS plan_score,
                SUM(CASE WHEN b.planElementType = 'leg' THEN COALESCE(b.legRouteDistance, 0) ELSE 0 END) / 1609.344 AS daily_miles,
                BOOL_OR(b.legMode IN ('walk_transit', 'drive_transit', 'transit', 'bike_transit', 'ride_hail_transit')) AS has_transit,
                BOOL_OR(b.legMode IN ('ride_hail', 'ride_hail_pooled')) AS has_rh,
                BOOL_OR(b.legMode IN ('car', 'car_hov2', 'car_hov3')) AS has_car,
                BOOL_OR(b.legMode IN ('walk', 'bike')) AS has_active,
                (r.person_id IS NOT NULL) AS had_replanning
            FROM beam_plans_out b
            LEFT JOIN rep_persons r ON b.personId = r.person_id
            WHERE b.planSelected = TRUE
            GROUP BY b.personId, r.person_id
        ),
        labeled AS (
            SELECT *,
                CASE
                    WHEN had_replanning THEN 'had_replanning'
                    WHEN has_transit THEN 'transit_user'
                    WHEN has_rh THEN 'ride_hail_user'
                    WHEN has_car THEN 'car_only_or_active'
                    WHEN has_active THEN 'walk_bike_only'
                    ELSE 'stay_home_or_other'
                END AS profile
            FROM person_scores
        )
        SELECT
            profile,
            COUNT(*) AS n_persons,
            ROUND(AVG(daily_miles), 2) AS avg_miles,
            ROUND(AVG(plan_score), 3) AS mean_score,
            ROUND(QUANTILE_CONT(plan_score, 0.10), 3) AS p10,
            ROUND(QUANTILE_CONT(plan_score, 0.25), 3) AS p25,
            ROUND(QUANTILE_CONT(plan_score, 0.50), 3) AS p50,
            ROUND(QUANTILE_CONT(plan_score, 0.75), 3) AS p75,
            ROUND(QUANTILE_CONT(plan_score, 0.90), 3) AS p90
        FROM labeled
        GROUP BY profile
        ORDER BY n_persons DESC
        """,
    )
    _print_df(df)

    _sub("1C. Car-Only planScore vs. Daily Distance Decile (VMT-slope check)")
    df = _q(
        con,
        """
        WITH car_persons AS (
            SELECT
                personId,
                ANY_VALUE(planScore) AS plan_score,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(legRouteDistance, 0) ELSE 0 END) / 1609.344 AS daily_miles,
                SUM(CASE WHEN planElementType = 'leg' THEN COALESCE(legTravelTime, 0)/60.0 - COALESCE(trip_dur_min, 0) ELSE 0 END) AS dt_min
            FROM beam_plans_out
            WHERE planSelected = TRUE
            GROUP BY personId
            HAVING BOOL_OR(legMode IN ('car', 'car_hov2', 'car_hov3'))
               AND NOT BOOL_OR(legMode IN ('walk_transit', 'drive_transit', 'transit', 'ride_hail', 'ride_hail_pooled'))
        ),
        binned AS (
            SELECT *, NTILE(10) OVER (ORDER BY daily_miles) AS dist_decile
            FROM car_persons
            WHERE daily_miles > 0
        )
        SELECT
            dist_decile,
            COUNT(*) AS n,
            ROUND(MIN(daily_miles), 1) AS min_mi,
            ROUND(MAX(daily_miles), 1) AS max_mi,
            ROUND(AVG(plan_score), 3) AS mean_score,
            ROUND(QUANTILE_CONT(plan_score, 0.50), 3) AS med_score,
            ROUND(AVG(dt_min), 2) AS mean_dt_min
        FROM binned
        GROUP BY dist_decile
        ORDER BY dist_decile
        """,
    )
    _print_df(df)

    _sub(
        "1D. Leg-Level Realized vs. Skimmed Travel Time (real_min - trip_dur_min) by Mode"
    )
    df = _q(
        con,
        """
        SELECT
            legMode,
            COUNT(*) AS n_legs,
            COUNT(*) FILTER (WHERE trip_dur_min IS NULL) AS null_skim,
            ROUND(AVG(legRouteDistance / 1609.344), 2) AS avg_mi,
            ROUND(AVG(trip_dur_min), 2) AS avg_skim_min,
            ROUND(AVG(legTravelTime / 60.0), 2) AS avg_real_min,
            ROUND(AVG(legTravelTime / 60.0 - trip_dur_min), 2) AS mean_dt_min,
            ROUND(QUANTILE_CONT(legTravelTime / 60.0 - trip_dur_min, 0.10), 2) AS p10_dt,
            ROUND(QUANTILE_CONT(legTravelTime / 60.0 - trip_dur_min, 0.50), 2) AS p50_dt,
            ROUND(QUANTILE_CONT(legTravelTime / 60.0 - trip_dur_min, 0.90), 2) AS p90_dt,
            ROUND(AVG(trip_cost_dollars), 2) AS avg_skim_usd
        FROM beam_plans_out
        WHERE planSelected = TRUE AND planElementType = 'leg'
        GROUP BY legMode
        ORDER BY n_legs DESC
        """,
    )
    _print_df(df)

    if "trips" in artifacts:
        _sub(
            "1E. Within-Cell vs. Between-Cell Variance Decomposition of (real_min - skim_min) by (O, D, Period, Mode)"
        )
        df = _q(
            con,
            """
            WITH joined AS (
                SELECT
                    b.legMode,
                    t.origin,
                    t.destination,
                    CASE
                        WHEN t.depart < 6 THEN 'EA'
                        WHEN t.depart < 10 THEN 'AM'
                        WHEN t.depart < 15 THEN 'MD'
                        WHEN t.depart < 19 THEN 'PM'
                        ELSE 'EV'
                    END AS period,
                    (b.legTravelTime / 60.0 - b.trip_dur_min) AS dt_min
                FROM beam_plans_out b
                JOIN trips t ON b.tripId = t.trip_id AND b.personId = t.person_id
                WHERE b.planSelected = TRUE
                  AND b.planElementType = 'leg'
                  AND b.trip_dur_min IS NOT NULL
                  AND b.legTravelTime IS NOT NULL
            ),
            cells AS (
                SELECT
                    legMode, origin, destination, period,
                    COUNT(*) AS n,
                    AVG(dt_min) AS cell_mean,
                    VAR_POP(dt_min) AS cell_var
                FROM joined
                GROUP BY legMode, origin, destination, period
                HAVING COUNT(*) >= 2
            ),
            mode_totals AS (
                SELECT
                    legMode,
                    SUM(n) AS n_trips_in_multi_cells,
                    COUNT(*) AS n_cells,
                    SUM(n * cell_var) / SUM(n) AS within_var,
                    SUM(n * cell_mean) / SUM(n) AS grand_mean
                FROM cells
                GROUP BY legMode
            )
            SELECT
                c.legMode,
                mt.n_trips_in_multi_cells AS n_trips,
                mt.n_cells,
                ROUND(mt.grand_mean, 2) AS mean_dt,
                ROUND(SQRT(mt.within_var), 2) AS within_sd_min,
                ROUND(SQRT(SUM(c.n * POWER(c.cell_mean - mt.grand_mean, 2)) / SUM(c.n)), 2) AS between_sd_min,
                ROUND(
                    100.0 * mt.within_var / NULLIF(
                        mt.within_var + SUM(c.n * POWER(c.cell_mean - mt.grand_mean, 2)) / SUM(c.n),
                        0
                    ),
                    1
                ) AS pct_var_within_cell
            FROM cells c
            JOIN mode_totals mt ON c.legMode = mt.legMode
            GROUP BY c.legMode, mt.n_trips_in_multi_cells, mt.n_cells, mt.grand_mean, mt.within_var
            ORDER BY n_trips DESC
            """,
        )
        _print_df(df)

    if "ev_personcost" in artifacts and "ev_leaving_parking" in artifacts:
        _sub(
            "1F. Person-Day Realized Costs (PersonCost + LeavingParking) vs. Skimmed Cost (trip_cost_dollars)"
        )
        df = _q(
            con,
            """
            WITH skim AS (
                SELECT
                    personId AS person_id,
                    SUM(COALESCE(trip_cost_dollars, 0)) AS skim_usd,
                    BOOL_OR(legMode IN ('car', 'car_hov2', 'car_hov3')) AS has_car,
                    BOOL_OR(legMode IN ('walk_transit', 'drive_transit', 'transit')) AS has_transit
                FROM beam_plans_out
                WHERE planSelected = TRUE AND planElementType = 'leg'
                GROUP BY personId
            ),
            pc AS (
                SELECT
                    TRY_CAST(person AS BIGINT) AS person_id,
                    SUM(TRY_CAST(netCost AS DOUBLE)) AS net_cost_usd,
                    SUM(TRY_CAST(tollCost AS DOUBLE)) AS toll_cost_usd
                FROM ev_personcost
                GROUP BY 1
            ),
            pk AS (
                SELECT
                    TRY_CAST(driver AS BIGINT) AS person_id,
                    SUM(COALESCE(cost, 0)) AS parking_usd
                FROM ev_leaving_parking
                GROUP BY 1
            )
            SELECT
                CASE
                    WHEN s.has_transit THEN 'has_transit'
                    WHEN s.has_car THEN 'car_no_transit'
                    ELSE 'other'
                END AS grp,
                COUNT(*) AS n_persons,
                ROUND(AVG(s.skim_usd), 3) AS avg_skim_usd,
                ROUND(AVG(COALESCE(pc.net_cost_usd, 0)), 3) AS avg_netcost_usd,
                ROUND(AVG(COALESCE(pc.toll_cost_usd, 0)), 3) AS avg_toll_usd,
                ROUND(AVG(COALESCE(pk.parking_usd, 0)), 3) AS avg_parking_usd,
                ROUND(AVG(COALESCE(pc.net_cost_usd, 0) + COALESCE(pk.parking_usd, 0) - s.skim_usd), 3) AS mean_cost_diff_usd
            FROM skim s
            LEFT JOIN pc ON s.person_id = pc.person_id
            LEFT JOIN pk ON s.person_id = pk.person_id
            GROUP BY 1
            ORDER BY n_persons DESC
            """,
        )
        _print_df(df)


def audit_modes_tolls_and_fallbacks(
    con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]
) -> None:
    _header("2. MODE CONFUSION, *PAY TOLL SHARE, SCHOOL_ESCORTING & REPLANNING")

    if "trips" in artifacts and "beam_plans_out" in artifacts:
        _sub("2A. ActivitySim trip_mode -> BEAM legMode & tollChoice (Top 30 pairs)")
        df = _q(
            con,
            """
            SELECT
                t.trip_mode AS asim_mode,
                b.legMode AS beam_mode,
                COALESCE(b.tollChoice, '<none>') AS toll_choice,
                COUNT(*) AS n_trips,
                ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY t.trip_mode), 1) AS pct_of_asim
            FROM trips t
            LEFT JOIN beam_plans_out b
              ON t.trip_id = b.tripId AND t.person_id = b.personId
             AND b.planSelected = TRUE AND b.planElementType = 'leg'
            GROUP BY 1, 2, 3
            ORDER BY n_trips DESC
            LIMIT 30
            """,
        )
        _print_df(df)

        _sub(
            "2B. *PAY Toll Choice Realization (ActivitySim *PAY vs BEAM tollChoice & tollPaid)"
        )
        df = _q(
            con,
            """
            SELECT
                t.trip_mode AS asim_mode,
                COALESCE(b.tollChoice, '<none>') AS toll_choice,
                b.legMode AS beam_mode,
                COUNT(*) AS n_trips,
                ROUND(AVG(b.trip_cost_dollars), 2) AS avg_skim_usd
            FROM trips t
            LEFT JOIN beam_plans_out b
              ON t.trip_id = b.tripId AND t.person_id = b.personId
             AND b.planSelected = TRUE AND b.planElementType = 'leg'
            WHERE t.trip_mode LIKE '%PAY%' OR t.trip_mode LIKE '%FREE%'
            GROUP BY 1, 2, 3
            ORDER BY t.trip_mode, n_trips DESC
            """,
        )
        _print_df(df)
        if "ev_pathtraversal" in artifacts:
            df_toll = _q(
                con,
                """
                SELECT
                    mode,
                    COUNT(*) AS n_legs,
                    COUNT(*) FILTER (WHERE tollPaid > 0) AS n_tolled,
                    ROUND(100.0 * COUNT(*) FILTER (WHERE tollPaid > 0) / COUNT(*), 2) AS pct_tolled,
                    ROUND(AVG(tollPaid) FILTER (WHERE tollPaid > 0), 2) AS avg_toll_usd,
                    ROUND(SUM(tollPaid), 0) AS total_toll_usd
                FROM ev_pathtraversal
                WHERE mode IN ('car', 'car_hov2', 'car_hov3')
                GROUP BY 1
                ORDER BY n_legs DESC
                """,
            )
            _print_df(df_toll)

        _sub(
            "2C. school_escorting Schema Health (trips -> plans_beam_in -> beam_plans_out)"
        )
        has_in = "plans_beam_in" in artifacts
        in_join = (
            "LEFT JOIN (SELECT DISTINCT trip_id FROM plans_beam_in WHERE ActivityElement = 'leg') pi ON t.trip_id = pi.trip_id"
            if has_in
            else "LEFT JOIN (SELECT CAST(NULL AS BIGINT) AS trip_id WHERE FALSE) pi ON FALSE"
        )
        df = _q(
            con,
            f"""
            SELECT
                COALESCE(t.school_escort_direction, '<none>') AS escort_dir,
                COUNT(*) AS n_asim_trips,
                COUNT(pi.trip_id) AS in_plans_beam_in,
                COUNT(b.tripId) AS in_beam_plans_out,
                COUNT(*) FILTER (WHERE b.tripId IS NOT NULL AND b.trip_dur_min IS NULL) AS null_skim_dur,
                COUNT(*) FILTER (WHERE b.tripId IS NOT NULL AND b.legMode IS NULL) AS null_leg_mode
            FROM trips t
            {in_join}
            LEFT JOIN beam_plans_out b
              ON t.trip_id = b.tripId AND t.person_id = b.personId
             AND b.planSelected = TRUE AND b.planElementType = 'leg'
            GROUP BY 1
            ORDER BY n_asim_trips DESC
            """,
        )
        _print_df(df)

    if "ev_replanning" in artifacts:
        _sub("2D. Replanning Events by Reason & Hour")
        df = _q(
            con,
            """
            SELECT
                reason,
                COUNT(*) AS n_events,
                COUNT(DISTINCT person) AS n_persons,
                MIN(CAST(FLOOR(time / 3600) AS INT)) AS min_hr,
                MAX(CAST(FLOOR(time / 3600) AS INT)) AS max_hr
            FROM ev_replanning
            GROUP BY reason
            ORDER BY n_events DESC
            """,
        )
        _print_df(df)

    if (
        "ev_modechoice" in artifacts
        and "households" in artifacts
        and "trips" in artifacts
    ):
        _sub(
            "2E. HH Vehicle Availability Conflicts (ModeChoice personalVehicleAvailable=false on car_based tours)"
        )
        df = _q(
            con,
            """
            WITH conflicts AS (
                SELECT
                    TRY_CAST(mc.person AS BIGINT) AS person_id,
                    TRY_CAST(mc.tripId AS BIGINT) AS trip_id,
                    mc.currentTourMode,
                    mc.mode AS chosen_mode,
                    mc.personalVehicleAvailable
                FROM ev_modechoice mc
                WHERE mc.currentTourMode = 'car_based'
                   OR mc.mode IN ('car', 'car_hov2', 'car_hov3')
            )
            SELECT
                c.currentTourMode,
                c.personalVehicleAvailable,
                c.chosen_mode,
                COUNT(*) AS n_events,
                ROUND(AVG(h.auto_ownership), 2) AS avg_hh_autos,
                ROUND(AVG(h.hhsize), 2) AS avg_hhsize,
                ROUND(AVG(h.num_workers), 2) AS avg_workers
            FROM conflicts c
            LEFT JOIN trips t ON c.trip_id = t.trip_id AND c.person_id = t.person_id
            LEFT JOIN households h ON t.household_id = h.household_id
            GROUP BY 1, 2, 3
            ORDER BY n_events DESC
            LIMIT 20
            """,
        )
        _print_df(df)


def audit_linkstats(con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]) -> None:
    _header("3. LINKSTATS NETWORK SPEEDS, CONGESTION & PEAK-OF-PEAK VARIANCE")
    if "linkstats" not in artifacts:
        print("SKIP: linkstats not found.")
        return

    _sub(
        "3A. Hourly VMT-Weighted Speeds & Congestion (Highway >50mph, Arterial 30-50, Local <30)"
    )
    df = _q(
        con,
        """
        WITH base AS (
            SELECT
                hour,
                CASE
                    WHEN freespeed * 2.236936 > 50 THEN '1_Highway(>50)'
                    WHEN freespeed * 2.236936 >= 30 THEN '2_Arterial(30-50)'
                    ELSE '3_Local(<30)'
                END AS road_class,
                volume,
                volume * length / 1609.344 AS vmt,
                freespeed * 2.236936 AS v_ff_mph,
                (length / NULLIF(traveltime, 0)) * 2.236936 AS v_mph,
                LEAST((length / NULLIF(traveltime, 0)) / NULLIF(freespeed, 0), 1.5) AS speed_ratio
            FROM linkstats
            WHERE stat = 'AVG' AND volume > 0 AND length > 0 AND freespeed > 0 AND traveltime > 0
        )
        SELECT
            road_class,
            CASE
                WHEN hour IN (6) THEN 'AM_shoulder_6'
                WHEN hour IN (7, 8) THEN 'AM_peak_7_8'
                WHEN hour IN (9) THEN 'AM_shoulder_9'
                WHEN hour BETWEEN 10 AND 14 THEN 'MD_10_14'
                WHEN hour IN (15) THEN 'PM_shoulder_15'
                WHEN hour IN (16, 17) THEN 'PM_peak_16_17'
                WHEN hour IN (18) THEN 'PM_shoulder_18'
                ELSE 'OffPeak'
            END AS period_bin,
            ROUND(SUM(vmt), 0) AS total_vmt,
            ROUND(SUM(vmt * v_ff_mph) / SUM(vmt), 1) AS ff_mph,
            ROUND(SUM(vmt * v_mph) / SUM(vmt), 1) AS vmt_w_mph,
            ROUND(SUM(vmt * speed_ratio) / SUM(vmt), 3) AS v_over_vff,
            ROUND(100.0 * SUM(CASE WHEN speed_ratio < 0.30 THEN vmt ELSE 0 END) / SUM(vmt), 2) AS pct_gridlock_lt30,
            ROUND(100.0 * SUM(CASE WHEN speed_ratio < 0.60 THEN vmt ELSE 0 END) / SUM(vmt), 2) AS pct_cong_lt60,
            ROUND(100.0 * SUM(CASE WHEN speed_ratio > 0.95 THEN vmt ELSE 0 END) / SUM(vmt), 2) AS pct_ff_gt95
        FROM base
        GROUP BY 1, 2
        ORDER BY 1,
            CASE period_bin
                WHEN 'AM_shoulder_6' THEN 1 WHEN 'AM_peak_7_8' THEN 2 WHEN 'AM_shoulder_9' THEN 3
                WHEN 'MD_10_14' THEN 4 WHEN 'PM_shoulder_15' THEN 5 WHEN 'PM_peak_16_17' THEN 6
                WHEN 'PM_shoulder_18' THEN 7 ELSE 8
            END
        """,
    )
    _print_df(df)

    _sub("3B. Small-Sample Lumpiness in AM Peak (hours 7-8)")
    df = _q(
        con,
        """
        SELECT
            CASE
                WHEN volume <= 1 THEN 'vol_1'
                WHEN volume <= 5 THEN 'vol_2_5'
                WHEN volume <= 20 THEN 'vol_6_20'
                ELSE 'vol_gt20'
            END AS vol_bucket,
            COUNT(*) AS n_link_hours,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_links,
            ROUND(100.0 * SUM(volume * length) / SUM(SUM(volume * length)) OVER (), 1) AS pct_vmt
        FROM linkstats
        WHERE stat = 'AVG' AND hour IN (7, 8) AND volume > 0
        GROUP BY 1
        ORDER BY 1
        """,
    )
    _print_df(df)


def audit_transit_and_denied_boardings(
    con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]
) -> None:
    _header("4. TRANSIT CAPACITY, LOAD FACTORS & DENIED-BOARDING FORENSICS")
    if "ev_pathtraversal" not in artifacts:
        print("SKIP: PathTraversal not found.")
        return

    _sub("4A. Transit Vehicle Load Factors by Mode & Period (PathTraversal)")
    df = _q(
        con,
        """
        WITH pt AS (
            SELECT
                mode,
                CASE
                    WHEN CAST(FLOOR(departureTime / 3600) AS INT) IN (7, 8) THEN 'AM_peak(7-8)'
                    WHEN CAST(FLOOR(departureTime / 3600) AS INT) IN (6, 9) THEN 'AM_shldr(6,9)'
                    WHEN CAST(FLOOR(departureTime / 3600) AS INT) IN (16, 17) THEN 'PM_peak(16-17)'
                    ELSE 'Other'
                END AS period,
                numPassengers,
                capacity,
                seatingCapacity,
                CAST(numPassengers AS DOUBLE) / NULLIF(capacity, 0) AS load_fac
            FROM ev_pathtraversal
            WHERE mode IN ('bus', 'rail', 'subway', 'tram', 'ferry', 'cable_car', 'gondola', 'funicular')
              AND capacity > 0
        )
        SELECT
            mode,
            period,
            COUNT(*) AS veh_legs,
            COUNT(*) FILTER (WHERE numPassengers > 0) AS loaded_legs,
            SUM(numPassengers) AS pax_legs,
            ROUND(AVG(capacity), 1) AS avg_cap,
            ROUND(QUANTILE_CONT(load_fac, 0.50) FILTER (WHERE numPassengers > 0), 3) AS p50_lf,
            ROUND(QUANTILE_CONT(load_fac, 0.90) FILTER (WHERE numPassengers > 0), 3) AS p90_lf,
            ROUND(QUANTILE_CONT(load_fac, 0.99) FILTER (WHERE numPassengers > 0), 3) AS p99_lf,
            COUNT(*) FILTER (WHERE load_fac >= 0.999) AS legs_at_100pct,
            ROUND(100.0 * COUNT(*) FILTER (WHERE load_fac >= 0.999) / NULLIF(COUNT(*) FILTER (WHERE numPassengers > 0), 0), 2) AS pct_loaded_at_100
        FROM pt
        GROUP BY 1, 2
        ORDER BY pax_legs DESC
        """,
    )
    _print_df(df)

    _sub(
        "4B. Top 15 Most-Saturated Transit Agencies / GTFS Trips (legs hitting 100% capacity)"
    )
    df = _q(
        con,
        """
        SELECT
            SPLIT_PART(vehicle, ':', 1) AS agency,
            vehicle,
            mode,
            ANY_VALUE(capacity) AS cap,
            COUNT(*) AS total_legs,
            COUNT(*) FILTER (WHERE numPassengers >= capacity) AS full_legs,
            MAX(numPassengers) AS max_pax,
            MIN(CAST(FLOOR(departureTime / 3600) AS INT)) AS start_hr
        FROM ev_pathtraversal
        WHERE mode IN ('bus', 'rail', 'subway', 'tram', 'ferry')
          AND capacity > 0 AND numPassengers >= capacity
        GROUP BY 1, 2, 3
        ORDER BY full_legs DESC, max_pax DESC
        LIMIT 15
        """,
    )
    _print_df(df)

    if "ev_replanning" in artifacts and "ev_modechoice" in artifacts:
        _sub(
            "4C. Denied Transit Boardings -> Agent -> ActivitySim OD -> GTFS Trip -> Post-Denial Action"
        )
        df_rate = _q(
            con,
            """
            WITH transit_boardings AS (
                SELECT COUNT(*) AS n_boarded
                FROM ev_enters_veh
                WHERE vehicle LIKE '%:%' AND vehicle NOT LIKE 'rideHail%'
            ),
            denials AS (
                SELECT reason, COUNT(*) AS n_denied, COUNT(DISTINCT person) AS n_persons
                FROM ev_replanning
                WHERE LOWER(reason) LIKE '%transit%' OR LOWER(reason) LIKE '%board%' OR LOWER(reason) LIKE '%full%' OR LOWER(reason) LIKE '%pickup%'
                GROUP BY reason
            )
            SELECT
                d.reason,
                d.n_denied,
                d.n_persons,
                tb.n_boarded,
                ROUND(100.0 * d.n_denied / NULLIF(d.n_denied + tb.n_boarded, 0), 3) AS denial_rate_pct
            FROM denials d
            CROSS JOIN transit_boardings tb
            ORDER BY d.n_denied DESC
            """,
        )
        _print_df(df_rate, "(no transit denial replanning events found)")

        # Trace denied agents to ModeChoice before & after + ActivitySim trips + planScore
        has_trips = "trips" in artifacts
        has_plans = "beam_plans_out" in artifacts
        df_trace = _q(
            con,
            """
            WITH denials AS (
                SELECT
                    ReplanningEventId AS rep_id,
                    person,
                    TRY_CAST(person AS BIGINT) AS person_id,
                    time AS rep_time,
                    CAST(FLOOR(time / 3600) AS INT) AS rep_hr,
                    reason
                FROM ev_replanning
                WHERE LOWER(reason) LIKE '%transit%' OR LOWER(reason) LIKE '%board%' OR LOWER(reason) LIKE '%full%' OR LOWER(reason) LIKE '%pickup%'
            ),
            prev_mc AS (
                SELECT
                    d.rep_id,
                    mc.tripId,
                    mc.mode AS prev_mode,
                    mc.legVehicleIds AS prev_vehicles,
                    ROW_NUMBER() OVER (PARTITION BY d.rep_id ORDER BY mc.time DESC) AS rn
                FROM denials d
                JOIN ev_modechoice mc ON d.person = mc.person AND mc.time <= d.rep_time AND mc.time >= d.rep_time - 7200
            ),
            next_mc AS (
                SELECT
                    d.rep_id,
                    mc.mode AS next_mode,
                    mc.time - d.rep_time AS delay_sec,
                    ROW_NUMBER() OVER (PARTITION BY d.rep_id ORDER BY mc.time ASC) AS rn
                FROM denials d
                JOIN ev_modechoice mc ON d.person = mc.person AND mc.time >= d.rep_time AND mc.time <= d.rep_time + 3600
            )
            SELECT
                p.prev_mode,
                COALESCE(n.next_mode, '<none>') AS post_denial_mode,
                COUNT(*) AS n_denials,
                ROUND(AVG(n.delay_sec), 1) AS avg_replan_sec
            FROM denials d
            LEFT JOIN prev_mc p ON d.rep_id = p.rep_id AND p.rn = 1
            LEFT JOIN next_mc n ON d.rep_id = n.rep_id AND n.rn = 1
            GROUP BY 1, 2
            ORDER BY n_denials DESC
            LIMIT 15
            """,
        )
        _print_df(df_trace)

        if has_trips:
            _sub(
                "4D. Top 15 Denied-Boarding (Origin TAZ -> Dest TAZ, Hour, Purpose, GTFS Vehicle)"
            )
            df_od = _q(
                con,
                """
                WITH denials AS (
                    SELECT
                        ReplanningEventId AS rep_id,
                        person,
                        TRY_CAST(person AS BIGINT) AS person_id,
                        time AS rep_time,
                        CAST(FLOOR(time / 3600) AS INT) AS rep_hr
                    FROM ev_replanning
                    WHERE LOWER(reason) LIKE '%transit%' OR LOWER(reason) LIKE '%board%' OR LOWER(reason) LIKE '%full%' OR LOWER(reason) LIKE '%pickup%'
                ),
                prev_mc AS (
                    SELECT
                        d.rep_id, d.person_id, d.rep_hr,
                        TRY_CAST(mc.tripId AS BIGINT) AS trip_id,
                        mc.legVehicleIds,
                        ROW_NUMBER() OVER (PARTITION BY d.rep_id ORDER BY mc.time DESC) AS rn
                    FROM denials d
                    JOIN ev_modechoice mc ON d.person = mc.person AND mc.time <= d.rep_time AND mc.time >= d.rep_time - 7200
                )
                SELECT
                    t.origin AS orig_taz,
                    t.destination AS dest_taz,
                    p.rep_hr AS hr,
                    t.purpose,
                    COUNT(*) AS n_denials,
                    ANY_VALUE(p.legVehicleIds) AS sample_gtfs_vehicles
                FROM prev_mc p
                LEFT JOIN trips t ON p.trip_id = t.trip_id AND p.person_id = t.person_id
                WHERE p.rn = 1
                GROUP BY 1, 2, 3, 4
                ORDER BY n_denials DESC
                LIMIT 15
                """,
            )
            _print_df(df_od)

        if has_plans:
            _sub(
                "4D-ii. Denied-Boarding Transit Users vs. Undenied Transit Users (planScore)"
            )
            df_dp = _q(
                con,
                """
                WITH denied_persons AS (
                    SELECT DISTINCT TRY_CAST(person AS BIGINT) AS person_id
                    FROM ev_replanning
                    WHERE LOWER(reason) LIKE '%transit%' OR LOWER(reason) LIKE '%board%' OR LOWER(reason) LIKE '%full%' OR LOWER(reason) LIKE '%pickup%'
                ),
                transit_persons AS (
                    SELECT
                        b.personId AS person_id,
                        ANY_VALUE(b.planScore) AS plan_score
                    FROM beam_plans_out b
                    WHERE b.planSelected = TRUE
                    GROUP BY b.personId
                    HAVING BOOL_OR(b.legMode IN ('walk_transit', 'drive_transit', 'transit', 'bike_transit', 'ride_hail_transit'))
                )
                SELECT
                    (d.person_id IS NOT NULL) AS was_denied,
                    COUNT(*) AS n_persons,
                    ROUND(AVG(tp.plan_score), 3) AS mean_score,
                    ROUND(QUANTILE_CONT(tp.plan_score, 0.10), 3) AS p10,
                    ROUND(QUANTILE_CONT(tp.plan_score, 0.50), 3) AS p50,
                    ROUND(QUANTILE_CONT(tp.plan_score, 0.90), 3) AS p90
                FROM transit_persons tp
                LEFT JOIN denied_persons d ON tp.person_id = d.person_id
                GROUP BY 1
                ORDER BY 1 DESC
                """,
            )
            _print_df(df_dp)

    _sub("4E. Transit Walk Access/Egress Leg Distance Distribution (meters)")
    df = _q(
        con,
        """
        SELECT
            currentTripMode,
            COUNT(*) AS n_walk_legs,
            ROUND(AVG(length), 1) AS mean_m,
            ROUND(QUANTILE_CONT(length, 0.25), 1) AS p25_m,
            ROUND(QUANTILE_CONT(length, 0.50), 1) AS p50_m,
            ROUND(QUANTILE_CONT(length, 0.75), 1) AS p75_m,
            ROUND(QUANTILE_CONT(length, 0.90), 1) AS p90_m,
            ROUND(QUANTILE_CONT(length, 0.95), 1) AS p95_m
        FROM ev_pathtraversal
        WHERE mode = 'walk' AND currentTripMode IN ('walk_transit', 'drive_transit', 'bike_transit', 'ride_hail_transit')
        GROUP BY 1
        ORDER BY n_walk_legs DESC
        """,
    )
    _print_df(df)


def audit_parking(con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]) -> None:
    _header("5. PARKING ALLOCATION, SPILLOVER & PRICING AUDIT")
    if "ev_leaving_parking" not in artifacts or "ev_parking" not in artifacts:
        print("SKIP: ParkingEvent or LeavingParkingEvent not found.")
        return

    _sub("5A. LeavingParkingEvent Pricing & Duration by parkingType / pricingModel")
    df = _q(
        con,
        """
        SELECT
            parkingType,
            COALESCE(pricingModel, '<none>') AS pricing_model,
            COUNT(*) AS n_events,
            COUNT(*) FILTER (WHERE cost > 0) AS n_paid,
            ROUND(100.0 * COUNT(*) FILTER (WHERE cost > 0) / COUNT(*), 2) AS pct_paid,
            ROUND(AVG(cost), 3) AS avg_cost_usd,
            ROUND(QUANTILE_CONT(cost, 0.50) FILTER (WHERE cost > 0), 3) AS p50_paid,
            ROUND(QUANTILE_CONT(cost, 0.90) FILTER (WHERE cost > 0), 3) AS p90_paid,
            ROUND(QUANTILE_CONT(cost, 0.99) FILTER (WHERE cost > 0), 3) AS p99_paid,
            ROUND(MAX(cost), 2) AS max_cost,
            ROUND(AVG(score), 3) AS avg_score
        FROM ev_leaving_parking
        GROUP BY 1, 2
        ORDER BY n_events DESC
        """,
    )
    _print_df(df)

    _sub("5B. Unallocated / Emergency / Last-Resort Parking Check (ParkingEvent)")
    df = _q(
        con,
        """
        SELECT
            CASE
                WHEN parkingZoneId IS NULL OR parkingZoneId = '' THEN 'null_zone'
                WHEN LOWER(parkingZoneId) LIKE '%emergency%' THEN 'emergency'
                WHEN LOWER(parkingZoneId) LIKE '%last%' THEN 'last_resort'
                WHEN LOWER(parkingZoneId) LIKE '%default%' THEN 'default_fallback'
                WHEN LOWER(parkingZoneId) LIKE '%obstructive%' THEN 'obstructive'
                WHEN TRY_CAST(parkingTaz AS INT) IS NULL THEN 'non_numeric_taz:' || COALESCE(parkingTaz, 'NULL')
                ELSE 'normal_taz_stall'
            END AS stall_class,
            COUNT(*) AS n_events,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 3) AS pct
        FROM ev_parking
        GROUP BY 1
        ORDER BY n_events DESC
        """,
    )
    _print_df(df)

    if "ev_pathtraversal" in artifacts:
        _sub(
            "5C. Parking-to-Activity Walk Egress Distance Distribution (ParkingEvent -> next walk PathTraversal)"
        )
        df = _q(
            con,
            """
            WITH pk_walk AS (
                SELECT
                    p.ParkingEventEventId,
                    p.parkingType,
                    p.parkingTaz,
                    CAST(FLOOR(p.time / 3600) AS INT) AS arr_hr,
                    pt.length AS walk_m,
                    ROW_NUMBER() OVER (PARTITION BY p.ParkingEventEventId ORDER BY pt.departureTime ASC) AS rn
                FROM ev_parking p
                JOIN ev_pathtraversal pt
                  ON p.driver = pt.driver
                 AND pt.mode = 'walk'
                 AND pt.departureTime >= p.time
                 AND pt.departureTime <= p.time + 30
            )
            SELECT
                parkingType,
                COUNT(*) AS n_matched,
                ROUND(100.0 * COUNT(*) FILTER (WHERE walk_m = 0) / COUNT(*), 1) AS pct_0m,
                ROUND(100.0 * COUNT(*) FILTER (WHERE walk_m > 0 AND walk_m <= 200) / COUNT(*), 1) AS pct_1_200m,
                ROUND(100.0 * COUNT(*) FILTER (WHERE walk_m > 200 AND walk_m <= 500) / COUNT(*), 1) AS pct_200_500m,
                ROUND(100.0 * COUNT(*) FILTER (WHERE walk_m > 500 AND walk_m <= 1000) / COUNT(*), 1) AS pct_500_1000m,
                ROUND(100.0 * COUNT(*) FILTER (WHERE walk_m > 1000) / COUNT(*), 1) AS pct_gt1km,
                ROUND(QUANTILE_CONT(walk_m, 0.50), 1) AS p50_m,
                ROUND(QUANTILE_CONT(walk_m, 0.90), 1) AS p90_m,
                ROUND(QUANTILE_CONT(walk_m, 0.99), 1) AS p99_m
            FROM pk_walk
            WHERE rn = 1
            GROUP BY 1
            ORDER BY n_matched DESC
            """,
        )
        _print_df(df)


def audit_ridehail(con: duckdb.DuckDBPyConnection, artifacts: Dict[str, Path]) -> None:
    _header("6. RIDEHAIL (TNC) DEMAND & UNMATCHED RATE")
    if "ev_reserve_rh" not in artifacts:
        print("SKIP: ReserveRideHail not found.")
        return
    df = _q(
        con,
        """
        WITH res AS (
            SELECT COUNT(*) AS n_requests, COUNT(DISTINCT person) AS n_persons
            FROM ev_reserve_rh
        ),
        unmatched AS (
            SELECT COUNT(*) AS n_unmatched
            FROM ev_replanning
            WHERE LOWER(reason) LIKE '%ridehail%' OR LOWER(reason) LIKE '%ride_hail%'
        )
        SELECT
            res.n_requests,
            res.n_persons,
            u.n_unmatched,
            ROUND(100.0 * u.n_unmatched / NULLIF(res.n_requests, 0), 2) AS unmatched_pct
        FROM res CROSS JOIN unmatched u
        """,
    )
    _print_df(df)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DuckDB audit of a PILATES one-shot ActivitySim -> BEAM run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    artifacts = discover_artifacts(args.run_dir.expanduser().resolve())
    _header(f"DISCOVERED ARTIFACTS ({len(artifacts)} found in {args.run_dir.name})")
    for k, v in sorted(artifacts.items()):
        print(
            f"  {k:<20} -> {v.relative_to(args.run_dir.expanduser().resolve())} ({v.stat().st_size / 1e6:.1f} MB)"
        )

    con = duckdb.connect()
    con.execute(f"SET threads = {max(1, args.threads)}")
    con.execute("SET preserve_insertion_order = false")
    register_views(con, artifacts)

    audit_plan_scores_and_residuals(con, artifacts)
    audit_modes_tolls_and_fallbacks(con, artifacts)
    audit_linkstats(con, artifacts)
    audit_transit_and_denied_boardings(con, artifacts)
    audit_parking(con, artifacts)
    audit_ridehail(con, artifacts)

    print(f"\nAudit complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
