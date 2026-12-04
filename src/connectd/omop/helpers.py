from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import pandas as pd
from valediction.validation.helpers import invalid_mask_integer

from connectd.exceptions import (
    ColumnConversionError,
    OMOPSchemaError,
    TransformationInstructionError,
)

if TYPE_CHECKING:
    from connectd.omop.rowset import Rowset
    from connectd.omop.schema import Column, Table

PandasDtype = Literal["Int64", "Float64", "datetime64[ns]", "string"]


def _column_reference(reference: str) -> tuple[str, str]:
    parts = reference.split(".")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise TransformationInstructionError(
            f"Expected 'table.column', got {reference!r}."
            " Check the helper arguments and source references."
        ) from None
    return parts[0].strip().casefold(), parts[1].strip().casefold()


def _column_name(reference: str, table: str) -> str:
    if "." not in reference:
        return reference.strip().casefold()
    source, column = _column_reference(reference)
    if source != table.strip().casefold():
        raise TransformationInstructionError(
            f"Column {reference!r} does not belong to table {table!r}."
            " Check the helper arguments and source references."
        ) from None
    return column


def _source_column_name(frame: pd.DataFrame, reference: str, table: str) -> str:
    name = _column_name(reference, table)
    matches = [
        column
        for column in frame.columns
        if isinstance(column, str) and column.strip().casefold() == name
    ]
    if len(matches) != 1:
        raise TransformationInstructionError(
            f"Source column {reference!r} in {table!r} must resolve "
            f"unambiguously. Available columns: {list(frame.columns)}"
            " Check the helper arguments and source references."
        ) from None
    return matches[0]


def _cdm_to_pandas_dtype(cdm_type: str) -> PandasDtype:
    """Choose a build-time dtype without relaxing the original CDM constraints."""
    normalised = cdm_type.strip().casefold()
    dtypes: dict[str, PandasDtype] = {
        "integer": "Int64",
        "float": "Float64",
        "date": "datetime64[ns]",
        "datetime": "datetime64[ns]",
    }
    if normalised in dtypes:
        return dtypes[normalised]
    if re.fullmatch(r"varchar\(([1-9]\d*|max)\)", normalised):
        return "string"
    raise OMOPSchemaError(
        f"Unsupported OMOP CDM datatype {cdm_type!r}. "
        "Supported datatypes: integer, float, date, datetime, varchar(n), varchar(MAX)."
        " Check the supported CDM version and table/column specification."
    ) from None


def _assign_column(rowset: Rowset, values: pd.Series, target_column: str) -> None:
    rowset.table[target_column].data = values


def _working_column(values: pd.Series, column: Column) -> pd.Series:
    """Convert representable values, retaining rejected input for Issues inspection."""
    if not isinstance(values, pd.Series):
        raise TransformationInstructionError(
            "Column data must be a pandas Series."
        ) from None
    values = values.reset_index(drop=True)
    errors = (
        ColumnConversionError,
        ValueError,
        TypeError,
        OverflowError,
        InvalidOperation,
    )
    try:
        return _convert_column(values, column.cdm_type.casefold()).rename(column.name)
    except errors:
        result = values.astype(object).copy(deep=True)
        invalid = False
        for position, value in enumerate(values):
            try:
                converted = _convert_column(
                    pd.Series([value], dtype=object), column.cdm_type.casefold()
                )
            except errors:
                # The original value remains in the frame and is exposed by .issues.
                invalid = True
            else:
                result.iloc[position] = converted.iloc[0]
        if invalid:
            return result.rename(column.name)
        return _convert_column(result, column.cdm_type.casefold()).rename(column.name)


def _working_frame(values: pd.DataFrame, table: Table) -> pd.DataFrame:
    if (
        not isinstance(values, pd.DataFrame)
        or tuple(values.columns) != table.column_names
    ):
        raise TransformationInstructionError(
            f"Working data for {table.name!r} must be a DataFrame with the schema columns in order."
        ) from None
    return pd.DataFrame(
        {
            column.name: _working_column(values[column.name], column)
            for column in table.columns
        }
    )


def _patch_values(
    frame: pd.DataFrame,
    values: pd.Series,
    positions: pd.Index,
    column: Column,
) -> None:
    expected = _cdm_to_pandas_dtype(column.cdm_type)
    if pd.api.types.is_dtype_equal(
        frame[column.name].dtype, expected
    ) and pd.api.types.is_dtype_equal(values.dtype, expected):
        frame.loc[positions, column.name] = values.array
        return
    candidate = frame[column.name].astype(object).copy()
    candidate.iloc[positions] = values.array
    frame[column.name] = _working_column(candidate, column).array


def _numeric_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, Real, Decimal)):
        raise ColumnConversionError(
            f"Expected numeric text or a number, got {value!r}."
            " Check the target datatype, numeric range, date format and text length."
        ) from None
    if isinstance(value, Real) and not isinstance(value, Integral):
        return Decimal.from_float(float(value))
    return Decimal(str(value).strip())


def _convert_column(values: pd.Series, cdm_type: str) -> pd.Series:
    dtype = _cdm_to_pandas_dtype(cdm_type)
    if cdm_type in {"integer", "float"}:
        kind = pd.api.types.infer_dtype(values, skipna=True)
        if kind not in {
            "empty",
            "integer",
            "floating",
            "mixed-integer-float",
            "decimal",
            "string",
            "mixed",
            "mixed-integer",
        }:
            raise ColumnConversionError(
                f"Cannot copy {kind} values into a numeric column."
                " Check the target datatype, numeric range, date format and text length."
            ) from None
        if cdm_type == "integer":
            if invalid_mask_integer(values, tolerance=0).any():
                raise ColumnConversionError(
                    "Expected a finite whole number within the Int64 range."
                    " Check the target datatype, numeric range, date format and text length."
                ) from None

            def integer(value: object) -> object:
                if pd.isna(value):
                    return pd.NA
                number = _numeric_decimal(value)
                if not number.is_finite() or number != number.to_integral_value():
                    raise ColumnConversionError(
                        f"Expected a finite whole number, got {value!r}."
                        " Check the target datatype, numeric range, date format and text length."
                    ) from None
                if not -(2**63) <= number <= 2**63 - 1:
                    raise ColumnConversionError(
                        f"Integer {value!r} exceeds the Int64 range."
                        " Check the target datatype, numeric range, date format and text length."
                    ) from None
                return int(number)

            return pd.Series([integer(value) for value in values.array], dtype=dtype)

        def floating(value: object) -> object:
            if pd.isna(value):
                return pd.NA
            number = _numeric_decimal(value)
            converted = float(number)
            if not number.is_finite() or not isfinite(converted):
                raise ColumnConversionError(
                    f"Expected a finite number, got {value!r}."
                    " Check the target datatype, numeric range, date format and text length."
                ) from None
            if number != 0 and converted == 0:
                raise ColumnConversionError(
                    f"Float conversion would lose precision in {value!r}."
                    " Check the target datatype, numeric range, date format and text length."
                ) from None
            if number == number.to_integral_value() and int(converted) != int(number):
                raise ColumnConversionError(
                    f"Float conversion would lose precision in {value!r}."
                    " Check the target datatype, numeric range, date format and text length."
                ) from None
            return converted

        return pd.Series([floating(value) for value in values.array], dtype=dtype)
    if cdm_type in {"date", "datetime"}:
        kind = pd.api.types.infer_dtype(values, skipna=True)
        if kind == "string":
            valid = values.dropna().str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?")
            if not valid.all():
                raise ColumnConversionError(
                    "Dates must be complete ISO dates or datetimes."
                    " Check the target datatype, numeric range, date format and text length."
                ) from None
            converted = pd.to_datetime(values, format="ISO8601", errors="raise")
        elif kind in {"empty", "datetime", "datetime64", "date"}:
            converted = pd.to_datetime(values, errors="raise")
        else:
            raise ColumnConversionError(
                f"Cannot copy {kind} values into a date/datetime column."
                " Check the target datatype, numeric range, date format and text length."
            ) from None
        if isinstance(converted.dtype, pd.DatetimeTZDtype):
            raise ColumnConversionError(
                "Timezone-aware datetimes need an explicit timezone policy."
                " Check the target datatype, numeric range, date format and text length."
            ) from None
        return converted.astype(dtype)
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind not in {
        "empty",
        "string",
        "integer",
        "floating",
        "mixed-integer-float",
        "decimal",
        "boolean",
        "datetime",
        "datetime64",
        "date",
        "mixed",
        "mixed-integer",
    }:
        raise ColumnConversionError(
            f"Cannot copy {kind} values into a string column."
            " Check the target datatype, numeric range, date format and text length."
        ) from None
    if kind in {"mixed", "mixed-integer"} and any(
        not isinstance(value, (str, Real, Decimal, date)) for value in values.dropna()
    ):
        raise ColumnConversionError(
            "Cannot copy arbitrary object values into a string column."
            " Check the target datatype, numeric range, date format and text length."
        ) from None
    return values.astype(dtype)


def _aligned_source(rowset: Rowset, source_column: str) -> pd.Series:
    rowset.validate_alignment()
    return (
        rowset.source_column(source_column)
        .iloc[pd.Index(rowset.lineage["source_position"], dtype="int64")]
        .reset_index(drop=True)
    )
