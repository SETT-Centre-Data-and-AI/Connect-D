from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import InvalidOperation
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from valediction.validation.helpers import mask_to_ranges
from valediction.validation.issues import Issues, IssueType, Range

from connectd.exceptions import ColumnConversionError
from connectd.issues import ConnectDIssueType
from connectd.omop.helpers import _convert_column, _numeric_decimal

if TYPE_CHECKING:
    from connectd.omop.schema import Column, Table


_DATA_ERRORS = (
    ColumnConversionError,
    ValueError,
    TypeError,
    OverflowError,
    InvalidOperation,
)


@dataclass
class _IssueParent:
    name: str
    _data: pd.DataFrame | Callable[[], pd.DataFrame]
    primary_keys: list[str]
    _dictionary_runtimes: dict[str, timedelta] = field(default_factory=dict)
    _padding: int = 0

    ### Properties ###

    @property
    def data(self) -> pd.DataFrame:
        frame = self._data() if callable(self._data) else self._data
        return frame.copy(deep=True)

    @property
    def is_dataframe(self) -> bool:
        return True

    @property
    def is_path(self) -> bool:
        return False

    @property
    def column_count(self) -> int:
        return len(self.data.columns)


def _copy_issues(issues: Issues, parent: _IssueParent | None = None) -> Issues:
    result = Issues()
    for issue in issues:
        result.add(
            issue.type,
            issue.table,
            issue.column,
            issue.ranges,
            issue.parent if parent is None else parent,
        )
    return result


def _remap_issues(
    issues: Issues,
    selected: pd.Index,
    destinations: pd.Index,
    parent: _IssueParent,
) -> Issues:
    """Project stored ranges through a selection without reading column data."""
    result = Issues()
    for issue in issues:
        mask = np.zeros(len(selected), dtype=bool)
        for span in issue.ranges:
            mask |= (selected >= span.start) & (selected <= span.end)
        positions = destinations[mask].unique().sort_values().to_numpy(dtype="int64")
        if not len(positions):
            continue
        breaks = np.flatnonzero(np.diff(positions) != 1)
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, len(positions) - 1]
        result.add(
            issue.type,
            issue.table,
            issue.column,
            [
                Range(int(positions[start]), int(positions[end]))
                for start, end in zip(starts, ends, strict=True)
            ],
            parent,
        )
    return result


def _patch_issues(
    previous: Issues,
    incoming: Issues,
    selected: pd.Index,
    locations: pd.Index,
    size: int,
    parent: _IssueParent,
) -> Issues:
    if not previous and not incoming:
        return Issues()
    retained = pd.RangeIndex(size).difference(locations)
    result = _remap_issues(previous, retained, retained, parent)
    result.extend(_remap_issues(incoming, selected, locations, parent))
    return result


def _column_issues(values: pd.Series, column: Column, parent: _IssueParent) -> Issues:
    """Check supplied data at a write boundary, not when reading stored Issues."""
    issues = Issues()
    if values.empty:
        return issues
    masks: dict[IssueType, pd.Series] = {}

    def record(kind: IssueType, mask: pd.Series) -> None:
        if mask.any():
            masks[kind] = masks.get(kind, pd.Series(False, index=values.index)) | mask

    if column.required or column.primary_key:
        record(
            IssueType.PK_NULL if column.primary_key else IssueType.REQUIRED_NULL,
            values.isna(),
        )
    try:
        converted = _convert_column(values, column.cdm_type.casefold())
    except _DATA_ERRORS:
        converted = values.astype(object).copy()
        for position, value in enumerate(values):
            try:
                scalar = _convert_column(
                    pd.Series([value], dtype=object), column.cdm_type.casefold()
                )
                converted.iloc[position] = scalar.iloc[0]
            except _DATA_ERRORS:
                kind = IssueType.TYPE_MISMATCH
                if column.cdm_type.casefold() == "integer":
                    try:
                        number = _numeric_decimal(value)
                        if number.is_finite() and not -(2**63) <= number <= 2**63 - 1:
                            kind = IssueType.INTEGER_OUT_OF_RANGE
                    except _DATA_ERRORS:
                        kind = IssueType.TYPE_MISMATCH
                if kind not in masks:
                    masks[kind] = pd.Series(False, index=values.index)
                masks[kind].iloc[position] = True
    if column.max_length is not None:
        record(
            IssueType.TEXT_TOO_LONG,
            converted.map(
                lambda value: isinstance(value, str) and len(value) > column.max_length
            ),
        )
    if column.cdm_type.casefold() == "date":
        record(
            IssueType.INCONSISTENT_DATE,
            converted.map(
                lambda value: isinstance(value, pd.Timestamp)
                and not pd.isna(value)
                and value != value.normalize()
            ),
        )
    for kind, mask in masks.items():
        issues.add(kind, parent.name, column.name, mask_to_ranges(mask, 0), parent)
    return issues


def _table_issues(
    frame: pd.DataFrame,
    definition: Table,
    column: str | None = None,
    *,
    resolutions: Mapping[str, pd.DataFrame | None] | None = None,
) -> Issues:
    parent = _IssueParent(
        definition.name,
        frame,
        [item.name for item in definition.columns if item.primary_key],
    )
    issues = Issues()
    for item in definition.columns:
        if column is None or item.name == column:
            issues.extend(_column_issues(frame[item.name], item, parent))
            resolution = None if resolutions is None else resolutions.get(item.name)
            if resolution is not None:
                unmapped = (
                    resolution["outcome"]
                    .eq("unmapped")
                    .reindex(range(len(frame)), fill_value=False)
                    .fillna(False)
                )
                if unmapped.any():
                    issues.add(
                        ConnectDIssueType.VOCABULARY_MISMATCH,
                        definition.name,
                        item.name,
                        mask_to_ranges(unmapped, 0),
                        parent,
                    )
    return issues
