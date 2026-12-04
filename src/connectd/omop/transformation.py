import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from connectd.exceptions import ColumnConversionError, TransformationInstructionError
from connectd.omop.helpers import (
    _aligned_source,
    _assign_column,
    _column_name,
    _convert_column,
)
from connectd.omop.rowset import Rowset

__all__: list[str] = []


def _strip_time(values: pd.Series) -> pd.Series:
    try:
        return _strip_time_values(values)
    except (ColumnConversionError, ValueError, TypeError, OverflowError):
        result = values.astype(object).copy()
        for position, value in enumerate(values):
            try:
                date_value = _strip_time_values(pd.Series([value], dtype=object))
            except (ColumnConversionError, ValueError, TypeError, OverflowError):
                # Invalid source values remain available for column Issues.
                continue
            result.iloc[position] = date_value.iloc[0]
        return result


def _strip_time_values(values: pd.Series) -> pd.Series:
    """Extract represented calendar dates without shifting timezone offsets."""
    try:
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            return values.dt.tz_localize(None).dt.floor("D").astype("datetime64[ns]")
        if pd.api.types.is_datetime64_dtype(values.dtype):
            return values.dt.floor("D").astype("datetime64[ns]")

        def calendar_date(value: object) -> object:
            if pd.isna(value):
                return pd.NaT
            if isinstance(value, str):
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?", value):
                    raise ColumnConversionError(
                        "Dates must be complete ISO dates or datetimes."
                    ) from None
            elif not isinstance(value, (date, np.datetime64)):
                raise ColumnConversionError(
                    "Date extraction requires dates, datetimes or ISO text."
                ) from None
            return pd.Timestamp(value).date()

        return pd.to_datetime(values.map(calendar_date), errors="raise").astype(
            "datetime64[ns]"
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise ColumnConversionError(
            "Cannot extract an in-range local calendar date."
        ) from error


def _dates_from_parts(parts: pd.DataFrame) -> pd.Series:
    def convert(frame: pd.DataFrame) -> pd.Series:
        integers = pd.DataFrame(
            {name: _convert_column(frame[name], "integer") for name in frame.columns}
        )
        if integers.isna().any().any():
            raise ColumnConversionError("Missing datetime components.") from None
        return pd.to_datetime(integers.astype("int64"), errors="raise").astype(
            "datetime64[ns]"
        )

    errors = (ColumnConversionError, ValueError, TypeError, OverflowError)
    try:
        return convert(parts)
    except errors:
        values: list[object] = []
        for position, attempted in enumerate(parts.itertuples(index=False, name=None)):
            try:
                value = convert(parts.iloc[[position]].reset_index(drop=True)).iloc[0]
            except errors:
                value = attempted
            values.append(value)
        return pd.Series(values, dtype=object)


def _allocate_ids(start: int, count: int) -> pd.Series:
    """Allocate a vector of positive Int64 IDs; the caller owns counter state."""
    if type(start) is not int or start < 1:
        raise TransformationInstructionError(
            "ID start must be a positive integer."
            " Check the helper arguments and source references."
        ) from None
    if type(count) is not int or count < 0:
        raise TransformationInstructionError(
            "ID count must be a non-negative integer."
            " Check the helper arguments and source references."
        ) from None
    if start + max(count - 1, 0) > 2**63 - 1:
        raise ColumnConversionError(
            "Generated IDs exceed the build-time Int64 range."
            " Check the target datatype, numeric range, date format and text length."
        ) from None
    return pd.Series(range(start, start + count), dtype="Int64")


def _copy_column(
    rowset: Rowset,
    source_column: str,
    target_column: str,
    *,
    null_fallback: str | int | float | None = None,
    transform: Callable[[pd.Series], pd.Series] | None = None,
) -> None:
    """Copy through lineage, converting to the schema dtype without silent data loss."""
    values = _aligned_source(rowset, source_column)
    if transform is not None:
        values = transform(values.copy(deep=True))
        if not isinstance(values, pd.Series):
            raise TransformationInstructionError(
                "Column transforms must return a pandas Series."
                " Check the helper arguments and source references."
            ) from None
    _assign_column(rowset, _with_null_fallback(values, null_fallback), target_column)
    rowset.table[target_column]._record_source(rowset)


def _with_null_fallback(
    values: pd.Series, fallback: str | int | float | None
) -> pd.Series:
    if fallback is None:
        return values
    if isinstance(fallback, bool) or not isinstance(fallback, (str, int, float)):
        raise TransformationInstructionError(
            "null_fallback must be a string, integer, float or None."
            " Check the helper arguments and source references."
        ) from None
    if pd.isna(fallback):
        raise TransformationInstructionError(
            "null_fallback must not itself be null."
            " Check the helper arguments and source references."
        ) from None
    return values.astype(object).where(values.notna(), fallback)


def _combine_columns(
    rowset: Rowset,
    source_columns: Sequence[str],
    target_column: str,
    separator: str = "",
    *,
    null_policy: Literal["fail", "propagate", "skip"] = "fail",
    transforms: Mapping[str, Callable[[pd.Series], pd.Series]] | None = None,
) -> None:
    """Combine aligned string representations; default to failing on any null."""
    if null_policy not in {"fail", "propagate", "skip"}:
        raise TransformationInstructionError(
            f"Unknown combine null policy {null_policy!r}."
            " Check the helper arguments and source references."
        ) from None
    if not source_columns or isinstance(source_columns, str):
        raise TransformationInstructionError(
            "Provide a non-empty sequence of source column names."
            " Check the helper arguments and source references."
        ) from None
    if not isinstance(separator, str):
        raise TransformationInstructionError(
            "separator must be a string."
            " Check the helper arguments and source references."
        ) from None
    names = [_column_name(column, rowset.source_table) for column in source_columns]
    if len(set(names)) != len(names):
        raise TransformationInstructionError(
            "Source column references must be unique."
            " Check the helper arguments and source references."
        ) from None
    conversions: dict[str, Callable[[pd.Series], pd.Series]] = {}
    for reference, transform in (transforms or {}).items():
        name = _column_name(reference, rowset.source_table)
        if name in conversions:
            raise TransformationInstructionError(
                "Transform keys must be unique ignoring case."
                " Check the helper arguments and source references."
            ) from None
        if name not in names:
            raise TransformationInstructionError(
                "Transform keys must be listed source columns."
                " Check the helper arguments and source references."
            ) from None
        conversions[name] = transform
    parts: list[pd.Series] = []
    for column, name in zip(source_columns, names, strict=True):
        values = _aligned_source(rowset, column)
        if name in conversions:
            converted = conversions[name](values.copy(deep=True))
            if not isinstance(converted, pd.Series) or len(converted) != len(values):
                raise TransformationInstructionError(
                    "Column transforms must return a same-length Series."
                    " Check the helper arguments and source references."
                ) from None
            values = converted.reset_index(drop=True)
        parts.append(values.astype("string"))
    missing = pd.concat([part.isna() for part in parts], axis=1).any(axis=1)
    if null_policy == "fail" and missing.any():
        raise TransformationInstructionError(
            f"Cannot combine null source components at target rows "
            f"{missing[missing].index.tolist()}; choose a null_policy explicitly."
            " Check the helper arguments and source references."
        ) from None
    if null_policy == "skip":
        result = parts[0]
        for part in parts[1:]:
            combined = result.str.cat(part, sep=separator)
            result = combined.where(result.notna() & part.notna(), result.fillna(part))
    else:
        result = parts[0]
        for part in parts[1:]:
            result = result.str.cat(part, sep=separator)
    _assign_column(rowset, result, target_column)
    rowset.table[target_column]._record_source(rowset)
