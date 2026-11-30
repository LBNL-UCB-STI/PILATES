"""Lightweight PyArrow schema, row-count, null, and uniqueness contract checks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


def _is_csv_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".csv") or name.endswith(".csv.gz")


def _check_missing_columns(
    path: Path,
    available: set[str],
    *,
    required_columns: Sequence[str],
    non_null_columns: Sequence[str],
    unique_key: Sequence[str],
) -> None:
    expected = dict.fromkeys([*required_columns, *non_null_columns, *unique_key])
    missing = [col for col in expected if col not in available]
    if missing:
        raise ValueError(f"{path}: missing required column(s): {missing}")


def _check_nulls(path: Path, table: pa.Table, non_null_columns: Sequence[str]) -> None:
    violations: list[str] = []
    for col in non_null_columns:
        arr = table.column(col)
        null_count = int(arr.null_count)
        if pa.types.is_floating(arr.type):
            nan_scalar = pc.sum(pc.is_nan(arr)).as_py()
            if nan_scalar is not None:
                null_count += int(nan_scalar)
        if null_count > 0:
            violations.append(f"{col}={null_count}")
    if violations:
        raise ValueError(
            f"{path}: null violation(s) in non-null column(s): {', '.join(violations)}"
        )


def _check_unique_key(path: Path, table: pa.Table, unique_key: Sequence[str]) -> None:
    if not unique_key or table.num_rows == 0:
        return
    key_cols = [table.column(col).to_pylist() for col in unique_key]
    seen: set[tuple[object, ...]] = set()
    duplicates: list[tuple[object, ...]] = []
    for row_key in zip(*key_cols):
        if row_key in seen:
            if row_key not in duplicates:
                duplicates.append(row_key)
            if len(duplicates) >= 5:
                break
        else:
            seen.add(row_key)
    if duplicates:
        formatted = [k[0] if len(unique_key) == 1 else k for k in duplicates]
        raise ValueError(f"{path}: duplicate key(s) on {list(unique_key)}: {formatted}")


def assert_table_contract(
    path: Path,
    *,
    required_columns: Sequence[str] = (),
    non_null_columns: Sequence[str] = (),
    unique_key: Sequence[str] = (),
    min_rows: int = 0,
) -> None:
    """Validate Parquet or CSV(.gz) schema, row floor, nulls, and key uniqueness via PyArrow."""
    table_path = Path(path)
    if not table_path.exists():
        raise ValueError(f"{table_path}: table file does not exist")

    needed_cols = list(dict.fromkeys([*non_null_columns, *unique_key]))

    if table_path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(table_path)
        available = set(pf.schema_arrow.names)
        _check_missing_columns(
            table_path,
            available,
            required_columns=required_columns,
            non_null_columns=non_null_columns,
            unique_key=unique_key,
        )
        num_rows = int(pf.metadata.num_rows)
        if num_rows < min_rows:
            raise ValueError(
                f"{table_path}: row count {num_rows} is below minimum {min_rows}"
            )
        if needed_cols:
            table = pf.read(columns=needed_cols)
            _check_nulls(table_path, table, non_null_columns)
            _check_unique_key(table_path, table, unique_key)
        return

    if _is_csv_path(table_path):
        with pacsv.open_csv(table_path) as reader:
            available = set(reader.schema.names)
        _check_missing_columns(
            table_path,
            available,
            required_columns=required_columns,
            non_null_columns=non_null_columns,
            unique_key=unique_key,
        )
        if needed_cols:
            table = pacsv.read_csv(
                table_path,
                convert_options=pacsv.ConvertOptions(include_columns=needed_cols),
            )
            num_rows = int(table.num_rows)
            if num_rows < min_rows:
                raise ValueError(
                    f"{table_path}: row count {num_rows} is below minimum {min_rows}"
                )
            _check_nulls(table_path, table, non_null_columns)
            _check_unique_key(table_path, table, unique_key)
        elif min_rows > 0:
            num_rows = 0
            with pacsv.open_csv(table_path) as reader:
                for batch in reader:
                    num_rows += int(batch.num_rows)
                    if num_rows >= min_rows:
                        break
            if num_rows < min_rows:
                raise ValueError(
                    f"{table_path}: row count {num_rows} is below minimum {min_rows}"
                )
        return

    raise ValueError(
        f"{table_path}: unsupported table format (expected .parquet, .csv, or .csv.gz)"
    )
