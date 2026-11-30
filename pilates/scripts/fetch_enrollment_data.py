"""Standalone CLI to download K-12 school and college enrollment data from Urban Institute's Education Data API.

Use this offline-prep script when bootstrapping a new region so that
``pilates/activitysim/preprocessor.py`` can remain strictly offline and read
``schools.csv`` / ``colleges.csv`` from ``pilates/utils/data/<region>/``.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_COLLEGE_ENROLLMENT_URL = (
    "https://educationdata.urban.org/api/v1/"
    "{t}/{so}/{e}/{y}/{l}/?{f}&{s}&{r}&{cl}&{ds}&{fips}"
)
_DIRECTORY_URL = (
    "https://educationdata.urban.org/api/v1/"
    "{topic}/{source}/{endpoint}/{year}/?{filters}"
)


def _fetch_college_level_enrollment(
    state_fips: str,
    year: str,
    *,
    ftpt: int,
    column_name: str,
) -> pd.Series:
    """Download undergraduate + graduate college enrollment for a full/part-time flag."""
    levels = ("undergraduate", "graduate")
    enroll_list: list[pd.DataFrame] = []
    for level in levels:
        level_url = _COLLEGE_ENROLLMENT_URL.format(
            t="college-university",
            so="ipeds",
            e="fall-enrollment",
            y=year,
            l=level,
            f=f"ftpt={ftpt}",
            s="sex=99",
            r="race=99",
            cl="class_level=99",
            ds="degree_seeking=99",
            fips=f"fips={state_fips}",
        )
        response = requests.get(level_url, timeout=60)
        response.raise_for_status()
        enroll = pd.DataFrame(response.json()["results"])
        if enroll.empty:
            enroll = pd.DataFrame(columns=["unitid", level]).set_index("unitid")
        else:
            enroll = enroll[["unitid", "enrollment_fall"]].rename(
                columns={"enrollment_fall": level}
            )
            enroll[level] = enroll[level].clip(lower=0)
            enroll = enroll.set_index("unitid")
        enroll_list.append(enroll)

    combined = pd.concat(enroll_list, axis=1).fillna(0)
    combined[column_name] = combined["undergraduate"] + combined["graduate"]
    series = combined[column_name]
    assert series.index.name == "unitid"
    return series


def _get_full_time_enrollment(state_fips: str, year: str = "2015") -> pd.Series:
    """Download full-time college enrollment data from educationdata.urban.org."""
    return _fetch_college_level_enrollment(
        state_fips, year, ftpt=1, column_name="full_time"
    )


def _get_part_time_enrollment(state_fips: str, year: str = "2015") -> pd.Series:
    """Download part-time college enrollment data from educationdata.urban.org."""
    return _fetch_college_level_enrollment(
        state_fips, year, ftpt=2, column_name="part_time"
    )


def _get_school_enrollment(
    state_fips: str,
    county_codes: list[str],
    *,
    year: str = "2015",
) -> pd.DataFrame:
    """Download K-12 school enrollment data from educationdata.urban.org."""
    logger.info("Downloading school enrollment data from educationdata.urban.org!")
    enroll_url = _DIRECTORY_URL.format(
        topic="schools",
        source="ccd",
        endpoint="directory",
        year=year,
        filters=f"fips={state_fips}",
    )

    school_tables: list[pd.DataFrame] = []
    count = 0
    while True:
        resp = requests.get(enroll_url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        count = payload["count"]
        next_page = payload["next"]
        school_tables.append(pd.DataFrame(payload["results"]))
        if next_page is not None:
            enroll_url = next_page
            time.sleep(2)
        else:
            break

    enrollment = pd.concat(school_tables, axis=0)
    assert len(enrollment) == count
    enrollment = enrollment[
        ["ncessch", "county_code", "latitude", "longitude", "enrollment"]
    ].set_index("ncessch")
    enrollment["county_code"] = enrollment["county_code"].astype(str).str[-3:]
    enrollment = enrollment[enrollment["county_code"].isin(county_codes)]
    enrollment = enrollment.rename(columns={"longitude": "x", "latitude": "y"})
    enrollment["enrollment"] = enrollment["enrollment"].clip(lower=0)
    enrollment = enrollment[~enrollment["enrollment"].isna()]
    return enrollment


def _get_college_enrollment(
    state_fips: str,
    county_codes: list[str],
    *,
    year: str = "2015",
) -> pd.DataFrame:
    """Download college directory and enrollment data from educationdata.urban.org."""
    logger.info("Downloading college data from educationdata.urban.org!")
    colleges_list: list[pd.DataFrame] = []
    total_count = 0
    for county in county_codes:
        county_fips = f"{state_fips}{county}"
        college_url = _DIRECTORY_URL.format(
            topic="college-university",
            source="ipeds",
            endpoint="directory",
            year=year,
            filters=f"county_fips={county_fips}",
        )
        resp = requests.get(college_url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        total_count += payload["count"]
        colleges_list.append(pd.DataFrame(payload["results"]))
        time.sleep(2)

    colleges = pd.concat(colleges_list)
    assert len(colleges) == total_count
    colleges = colleges[["unitid", "inst_name", "longitude", "latitude"]].set_index(
        "unitid"
    )
    colleges = colleges.rename(columns={"longitude": "x", "latitude": "y"})

    logger.info(
        "Downloading college full-time enrollment data from educationdata.urban.org!"
    )
    fte = _get_full_time_enrollment(state_fips, year)
    colleges["full_time_enrollment"] = fte.reindex(colleges.index)

    logger.info(
        "Downloading college part-time enrollment data from educationdata.urban.org!"
    )
    pte = _get_part_time_enrollment(state_fips, year)
    colleges["part_time_enrollment"] = pte.reindex(colleges.index)
    return colleges


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch K-12 school and college enrollment CSVs from educationdata.urban.org "
            "for offline use by PILATES ActivitySim preprocessing."
        )
    )
    parser.add_argument(
        "--state-fips",
        required=True,
        help="2-digit state FIPS code (e.g., 06 for CA, 53 for WA).",
    )
    parser.add_argument(
        "--counties",
        required=True,
        nargs="+",
        help="3-digit county FIPS codes (e.g., 033 035 053 061).",
    )
    parser.add_argument(
        "--year",
        default="2015",
        help="Academic/directory year to query (default: 2015).",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=("schools", "colleges"),
        default=["schools", "colleges"],
        help="Enrollment tables to download (default: schools colleges).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for schools.csv / colleges.csv.",
    )
    parser.add_argument(
        "--region",
        default=None,
        help=(
            "Region name; if --output-dir is omitted, writes to "
            "pilates/utils/data/<region>/."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)

    if args.output_dir is not None:
        output_dir = args.output_dir
    elif args.region:
        output_dir = (
            Path(__file__).resolve().parents[1] / "utils" / "data" / args.region
        )
    else:
        output_dir = Path.cwd()

    output_dir.mkdir(parents=True, exist_ok=True)
    county_codes = [str(code).zfill(3) for code in args.counties]

    if "schools" in args.types:
        schools = _get_school_enrollment(
            args.state_fips, county_codes, year=str(args.year)
        )
        schools_path = output_dir / "schools.csv"
        schools.to_csv(schools_path)
        logger.info("Wrote %d schools to %s", len(schools), schools_path)

    if "colleges" in args.types:
        colleges = _get_college_enrollment(
            args.state_fips, county_codes, year=str(args.year)
        )
        colleges_path = output_dir / "colleges.csv"
        colleges.to_csv(colleges_path)
        logger.info("Wrote %d colleges to %s", len(colleges), colleges_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
