from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing

import pandas as pd

from connectd.exceptions import SQLFilterError, TransformationInstructionError


def _source_tables(
    values: str | Sequence[str] | None, available: Sequence[str]
) -> tuple[str, ...]:
    names = {name.strip().casefold(): name for name in available}
    if values is None:
        return tuple(names)
    requested: tuple[str, ...]
    if isinstance(values, str):
        requested = (values,)
    elif isinstance(values, Sequence):
        requested = tuple(values)
    else:
        requested = ()
    if not requested or any(
        not isinstance(value, str) or not value.strip() for value in requested
    ):
        raise TransformationInstructionError(
            "where_source_table requires a source-table name or non-empty sequence."
        ) from None
    normalized = tuple(value.strip().casefold() for value in requested)
    if len(set(normalized)) != len(normalized) or not set(normalized) <= names.keys():
        raise TransformationInstructionError(
            f"where_source_table must contain unique known tables; available: {tuple(names)}."
        ) from None
    return normalized


def _where_positions(
    frame: pd.DataFrame, where: str | None, *, context: str
) -> pd.Index:
    """Evaluate SQL without round-tripping the selected source values."""
    if where is not None and not isinstance(where, str):
        raise SQLFilterError(
            f"{context}: where must be a string or None."
            " Use where_source for raw data, where_omop for target rows, and where_mapping for mapping metadata."
        ) from None
    if where is None or not where.strip():
        return pd.RangeIndex(len(frame))
    expression = re.sub(r"^\s*WHERE\b", "", where, count=1, flags=re.IGNORECASE).strip()
    if not expression:
        raise SQLFilterError(
            f"Invalid {context} filter {where!r}: missing WHERE expression."
            " Use where_source for raw data, where_omop for target rows, and where_mapping for mapping metadata."
        ) from None
    names = {str(name).casefold() for name in frame.columns}
    if len(names) != len(frame.columns):
        raise SQLFilterError(
            f"{context}: SQL filtering requires unique column names."
            " Use where_source for raw data, where_omop for target rows, and where_mapping for mapping metadata."
        ) from None
    marker = "__connectd_position"
    while marker.casefold() in names:
        marker += "_"
    staged = frame.copy(deep=True)
    staged[marker] = range(len(frame))
    with closing(sqlite3.connect(":memory:")) as connection:
        staged.to_sql("source_data", connection, index=False)
        try:
            selected = {
                row[0]
                for row in connection.execute(
                    f'SELECT "{marker}" FROM source_data WHERE ({expression})'
                )
            }
        except sqlite3.Error as error:
            raise SQLFilterError(
                f"Invalid {context} filter {where!r}: {error}"
                " Use where_source for raw data, where_omop for target rows, and where_mapping for mapping metadata."
            ) from error
    positions = pd.RangeIndex(len(frame))
    return positions[positions.isin(selected)]
