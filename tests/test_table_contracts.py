from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pilates.workflows.table_contracts import assert_table_contract


def _write_parquet(path: Path, data: dict[str, list[object]]) -> Path:
    table = pa.table(data)
    pq.write_table(table, path)
    return path


def _write_csv(path: Path, text: str, *, gzipped: bool = False) -> Path:
    if gzipped:
        import gzip

        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_assert_table_contract_parquet_valid(tmp_path: Path) -> None:
    p = _write_parquet(
        tmp_path / "households.parquet",
        {"household_id": [1, 2, 3], "zone_id": [10, 20, 30], "income": [50, 60, 70]},
    )
    assert_table_contract(
        p,
        required_columns=("household_id", "zone_id", "income"),
        non_null_columns=("household_id", "zone_id"),
        unique_key=("household_id",),
        min_rows=3,
    )


def test_assert_table_contract_csv_and_csv_gz_valid(tmp_path: Path) -> None:
    csv_text = "person_id,household_id,age\n1,10,30\n2,10,25\n3,20,40\n"
    p_csv = _write_csv(tmp_path / "persons.csv", csv_text)
    p_gz = _write_csv(tmp_path / "persons.csv.gz", csv_text, gzipped=True)

    for p in (p_csv, p_gz):
        assert_table_contract(
            p,
            required_columns=("person_id", "household_id", "age"),
            non_null_columns=("person_id", "household_id"),
            unique_key=("person_id",),
            min_rows=2,
        )


def test_assert_table_contract_missing_column_raises(tmp_path: Path) -> None:
    p = _write_parquet(tmp_path / "jobs.parquet", {"job_id": [1, 2]})
    with pytest.raises(ValueError, match="missing required column"):
        assert_table_contract(p, required_columns=("job_id", "zone_id"))
    with pytest.raises(ValueError, match="missing required column"):
        assert_table_contract(p, non_null_columns=("zone_id",))
    with pytest.raises(ValueError, match="missing required column"):
        assert_table_contract(p, unique_key=("zone_id",))


def test_assert_table_contract_min_rows_raises(tmp_path: Path) -> None:
    p = _write_csv(tmp_path / "empty.csv", "id,val\n1,a\n")
    with pytest.raises(ValueError, match="below minimum 2"):
        assert_table_contract(p, required_columns=("id",), min_rows=2)


def test_assert_table_contract_null_violation_raises(tmp_path: Path) -> None:
    p = _write_parquet(
        tmp_path / "nulls.parquet",
        {"id": [1, 2], "zone_id": [10, None]},
    )
    with pytest.raises(ValueError, match="zone_id=1"):
        assert_table_contract(p, non_null_columns=("zone_id",))


def test_assert_table_contract_duplicate_composite_key_raises(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "dupes.csv.gz",
        "hh_id,per_id,val\n1,1,a\n1,2,b\n1,1,c\n",
        gzipped=True,
    )
    with pytest.raises(ValueError, match=r"duplicate key\(s\).*\(1, 1\)"):
        assert_table_contract(p, unique_key=("hh_id", "per_id"))
