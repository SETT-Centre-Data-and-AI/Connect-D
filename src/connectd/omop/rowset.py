from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from connectd.exceptions import RowAlignmentError, TransformationStateError
from connectd.omop.helpers import _patch_values, _source_column_name
from connectd.omop.issues import _patch_issues, _remap_issues, _table_issues

if TYPE_CHECKING:
    from connectd.omop.builder import Builder
    from connectd.omop.schema import Table
    from connectd.omop.table import OMOPTable

LINEAGE_COLUMNS = (
    "source_table",
    "source_row",
    "source_position",
    "mapping_branch",
    "target_table",
    "target_id",
)

COLUMN_LINEAGE_COLUMNS = ("source_table", "source_row", "target_row")


@dataclass
class _ColumnWrite:
    positions: pd.Index
    lineage: tuple[_LineageBlock, ...]
    resolution: pd.DataFrame | None = None
    source_columns: frozenset[str] = frozenset()


def _patch_resolution(
    previous: pd.DataFrame | None,
    incoming: pd.DataFrame,
    selected: pd.Index,
    locations: pd.Index,
    size: int,
) -> pd.DataFrame | None:
    if not len(locations) and size:
        return previous
    if len(locations) == size:
        result = incoming.iloc[selected].copy(deep=True)
        result.index = locations
        return result.sort_index()
    if previous is None:
        previous = incoming.iloc[:0]
    result = previous.reindex(range(size)).copy(deep=True)
    for field in incoming:
        result.loc[locations, field] = incoming.iloc[selected][field].array
        if not result[field].isna().any():
            result[field] = result[field].astype(incoming[field].dtype)
    return result


def _clear_resolution(
    previous: pd.DataFrame | None,
    positions: pd.Index,
    size: int,
) -> pd.DataFrame | None:
    if len(positions) == size:
        return None
    if previous is None or not len(positions):
        return previous
    result = previous.reindex(range(size)).convert_dtypes()
    result.loc[positions] = pd.NA
    return result


@dataclass(frozen=True, eq=False)
class _LineageBlock:
    source_table: str
    source_rows: pd.Index
    target_start: int = 0

    ### Public ###

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "source_table": pd.Series(
                    self.source_table,
                    index=range(len(self.source_rows)),
                    dtype="string",
                ),
                "source_row": self.source_rows,
                "target_row": range(
                    self.target_start, self.target_start + len(self.source_rows)
                ),
            }
        )

    def shifted(self, offset: int) -> _LineageBlock:
        return (
            self
            if offset == 0
            else _LineageBlock(
                self.source_table, self.source_rows, self.target_start + offset
            )
        )


def _select_lineage(
    blocks: tuple[_LineageBlock, ...],
    positions: pd.Index,
    length: int,
    cache: dict[int, _LineageBlock | None],
) -> tuple[_LineageBlock, ...]:
    if positions.equals(pd.RangeIndex(length)):
        return blocks
    result = []
    for block in blocks:
        if id(block) not in cache:
            selected = (positions >= block.target_start) & (
                positions < block.target_start + len(block.source_rows)
            )
            locations = pd.RangeIndex(len(positions))[selected]
            cache[id(block)] = (
                _LineageBlock(
                    block.source_table,
                    block.source_rows.take(positions[selected] - block.target_start),
                    int(locations[0]),
                )
                if len(locations)
                else None
            )
        mapped = cache[id(block)]
        if mapped is not None:
            result.append(mapped)
    return tuple(result)


def _lineage_runs(
    source_table: str, source_rows: pd.Index, targets: pd.Index
) -> tuple[_LineageBlock, ...]:
    if not len(targets):
        return ()
    breaks = [
        0,
        *(
            int(position) + 1
            for position in (targets[1:] != targets[:-1] + 1).nonzero()[0]
        ),
        len(targets),
    ]
    return tuple(
        _LineageBlock(source_table, source_rows[start:stop], int(targets[start]))
        for start, stop in zip(breaks[:-1], breaks[1:], strict=True)
    )


def _coalesce_lineage(blocks: tuple[_LineageBlock, ...]) -> tuple[_LineageBlock, ...]:
    result: list[_LineageBlock] = []
    for block in sorted(blocks, key=lambda value: value.target_start):
        if (
            result
            and result[-1].source_table == block.source_table
            and result[-1].target_start + len(result[-1].source_rows)
            == block.target_start
        ):
            previous = result.pop()
            result.append(
                _LineageBlock(
                    block.source_table,
                    previous.source_rows.append(block.source_rows),
                    previous.target_start,
                )
            )
        elif len(block.source_rows):
            result.append(block)
    return tuple(result)


def _share_lineage(
    blocks: tuple[_LineageBlock, ...],
    shared: list[_LineageBlock],
) -> tuple[_LineageBlock, ...]:
    result = []
    for block in _coalesce_lineage(blocks):
        matched = next(
            (
                previous
                for previous in shared
                if previous.source_table == block.source_table
                and previous.target_start == block.target_start
                and previous.source_rows.equals(block.source_rows)
            ),
            None,
        )
        if matched is None:
            matched = block
            shared.append(matched)
        result.append(matched)
    return tuple(result)


def _retain_lineage(
    blocks: tuple[_LineageBlock, ...],
    replaced: pd.Index,
    cache: dict[int, tuple[_LineageBlock, ...]],
) -> tuple[_LineageBlock, ...]:
    result: list[_LineageBlock] = []
    for block in blocks:
        if id(block) not in cache:
            start = block.target_start
            left = replaced.searchsorted(start)
            right = replaced.searchsorted(start + len(block.source_rows))
            if left == right:
                cache[id(block)] = (block,)
            else:
                kept = pd.RangeIndex(len(block.source_rows)).difference(
                    replaced[left:right] - start, sort=False
                )
                cache[id(block)] = _lineage_runs(
                    block.source_table, block.source_rows.take(kept), kept + start
                )
        result.extend(cache[id(block)])
    return tuple(result)


def _place_lineage(
    blocks: tuple[_LineageBlock, ...],
    destinations: pd.Index,
    cache: dict[int, tuple[_LineageBlock, ...]],
) -> tuple[_LineageBlock, ...]:
    result: list[_LineageBlock] = []
    for block in blocks:
        if id(block) not in cache:
            targets = destinations[
                block.target_start : block.target_start + len(block.source_rows)
            ]
            if targets.equals(
                pd.RangeIndex(block.target_start, block.target_start + len(targets))
            ):
                cache[id(block)] = (block,)
            else:
                keep = targets >= 0
                cache[id(block)] = _lineage_runs(
                    block.source_table, block.source_rows[keep], targets[keep]
                )
        result.extend(cache[id(block)])
    return tuple(result)


class Rowset:
    """Destination rows with an explicit positional relationship to a source batch."""

    def __init__(
        self,
        source_table: str,
        target: Table,
        source: pd.DataFrame,
        data: pd.DataFrame,
        lineage: pd.DataFrame,
        _owner: Builder,
        *,
        _validate: bool = True,
    ) -> None:
        from connectd.omop.helpers import _working_frame
        from connectd.omop.table import OMOPTable

        self.source_table = source_table
        self.target = target
        self.source = source.copy(deep=True) if _validate else source
        self._data = _working_frame(data, target) if _validate else data.copy(deep=True)
        self.lineage = lineage.copy(deep=True)
        self._owner = _owner
        self._generation = _owner[target.name]._generation
        self._submitted = False
        self._mapping: _LineageBlock | None = None
        self._target_positions = pd.RangeIndex(len(data))
        self._staged = False
        self._id_floor: int | None = None
        self._initial = False
        self._branch_context = self.lineage
        self._table = OMOPTable(_owner, target, rowset=self)
        if _validate:
            for column in self.table.columns.values():
                column._issues = _table_issues(self._data, target, column.name)

    ### Properties ###

    @property
    def table(self) -> OMOPTable:
        return self._table

    @property
    def data(self) -> pd.DataFrame:
        return self.table.data

    @data.setter
    def data(self, values: pd.DataFrame) -> None:
        self.table.data = values

    ### Public ###

    def validate_alignment(self) -> None:
        if self._generation != self._owner[self.target.name]._generation:
            raise TransformationStateError(
                "The target table was restarted; create a new rowset before building or submitting."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        if (
            tuple(self._data.columns) != self.target.column_names
            or tuple(self.lineage.columns) != LINEAGE_COLUMNS
            or len(self._data) != len(self.lineage)
        ):
            raise RowAlignmentError(
                "Rowset data and lineage no longer have matching schema/rows."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        positions = self.lineage["source_position"]
        if (
            not pd.api.types.is_integer_dtype(positions.dtype)
            or positions.isna().any()
            or ((positions < 0) | (positions >= len(self.source))).any()
        ):
            raise RowAlignmentError(
                "Rowset lineage contains invalid source positions."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        key = self._owner._identity_column(self.target.name)
        ids = self.lineage["target_id"]
        if (
            not pd.api.types.is_integer_dtype(ids.dtype)
            or ids.isna().any()
            or ids.le(0).any()
            or ids.duplicated().any()
        ):
            raise RowAlignmentError(
                "Rowset internal row IDs must be unique positive integers."
            ) from None
        if key is not None and (
            not self._data[key]
            .reset_index(drop=True)
            .equals(self.lineage["target_id"].reset_index(drop=True).rename(key))
        ):
            raise RowAlignmentError(
                "Rowset target IDs no longer match their lineage."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        if (
            self.lineage["source_table"].ne(self.source_table).any()
            or self.lineage["target_table"].ne(self.target.name).any()
            or (
                len(self.lineage)
                and not pd.api.types.is_integer_dtype(self.lineage["source_row"].dtype)
            )
            or self.lineage["source_row"].isna().any()
            or self.lineage["source_row"].lt(0).any()
            or self.lineage["mapping_branch"].isna().any()
            or not all(
                isinstance(value, str) and bool(value.strip())
                for value in self.lineage["mapping_branch"]
            )
        ):
            raise RowAlignmentError(
                "Rowset lineage contains invalid source/target branches."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None

    def source_column(self, name: str) -> pd.Series:
        return self.source[_source_column_name(self.source, name, self.source_table)]

    ### Support ###

    def _source_mapping(self) -> _LineageBlock:
        self.validate_alignment()
        source_rows = pd.Index(self.lineage["source_row"], dtype="int64")
        if self._mapping is None or not self._mapping.source_rows.equals(source_rows):
            self._mapping = _LineageBlock(
                self.source_table, source_rows.copy(deep=True)
            )
        return self._mapping

    def _selected(self, positions: pd.Index) -> Rowset:
        """Stage a subset without changing the caller's rowset or shared blocks."""
        selected = Rowset(
            self.source_table,
            self.target,
            self.source,
            self._data.iloc[positions].reset_index(drop=True),
            self.lineage.iloc[positions].reset_index(drop=True),
            self._owner,
            _validate=False,
        )
        selected._target_positions = self._target_positions.take(positions)
        selected._staged = self._staged
        if positions.equals(pd.RangeIndex(len(self._data))):
            selected._mapping = self._source_mapping()
        selected._id_floor = self._id_floor
        selected._initial = self._initial
        selected._branch_context = pd.concat(
            [self._branch_context, self.lineage], ignore_index=True
        ).drop_duplicates("target_id", keep="last")
        cache: dict[int, _LineageBlock | None] = {}
        for name, column in self.table.columns.items():
            target = selected.table[name]
            target._issues = _remap_issues(
                column._issues,
                positions,
                pd.RangeIndex(len(positions)),
                selected.table._issue_parent(),
            )
            target._lineage = _select_lineage(
                column._lineage, positions, len(self._data), cache
            )
            target._lineage_written = column._lineage_written
            target._null_count = None
            target._started = column._started
            target._source_columns = set(column._source_columns)
            target._written_positions = pd.RangeIndex(len(positions))[
                positions.isin(column._written_positions)
            ]
            if column._resolution is not None:
                target._resolution = (
                    column._resolution.iloc[positions]
                    .reset_index(drop=True)
                    .copy(deep=True)
                )
        return selected

    def _adopt(self, incoming: Rowset) -> None:
        self._data, self.lineage = incoming._data, incoming.lineage
        self.table._row_count = len(self._data)
        self.table._contributing_tables = set(incoming.table._contributing_tables)
        self._target_positions, self._id_floor = (
            incoming._target_positions,
            incoming._id_floor,
        )
        for name, patch in incoming.table.columns.items():
            column = self.table[name]
            column._lineage = patch._lineage
            column._lineage_written = patch._lineage_written
            column._null_count = patch._null_count
            column._started = patch._started
            column._source_columns = set(patch._source_columns)
            column._written_positions = patch._written_positions
            column._resolution = patch._resolution
            column._issues = patch._issues

    def _merge(self, incoming: Rowset) -> None:
        """Merge a staged column operation without changing unselected rows."""
        destinations = pd.Index(self.lineage["target_id"]).get_indexer(
            incoming.lineage["target_id"]
        )
        added = destinations < 0
        destinations[added] = range(len(self._data), len(self._data) + int(added.sum()))
        destinations = pd.Index(destinations, dtype="int64")
        old_data = self._data
        candidate = pd.concat(
            [self._data, incoming._data.loc[added]], ignore_index=True
        )
        lineage = pd.concat(
            [self.lineage, incoming.lineage.loc[added]], ignore_index=True
        )
        parent = self.table._issue_parent()
        parent._data = candidate
        null_deltas: dict[str, int] = {}
        for name, patch in incoming.table.columns.items():
            column = self.table[name]
            selected = (
                patch._written_positions.union(
                    pd.RangeIndex(len(incoming._data))[added]
                ).sort_values()
                if patch._lineage_written
                else pd.RangeIndex(len(incoming._data))[added]
            )
            column._issues = _patch_issues(
                column._issues,
                patch._issues,
                selected,
                destinations.take(selected),
                len(candidate),
                parent,
            )
            if not patch._lineage_written:
                continue
            locations = destinations.take(patch._written_positions)
            existing = locations < len(old_data)
            if column._null_count is not None and existing.any():
                old_values = old_data[name].iloc[locations[existing]]
                new_values = incoming._data[name].iloc[
                    patch._written_positions[existing]
                ]
                null_deltas[name] = int(new_values.isna().sum()) - int(
                    old_values.isna().sum()
                )
            _patch_values(
                candidate,
                incoming._data.iloc[patch._written_positions][name],
                locations,
                column.definition,
            )
            column._lineage = tuple(
                sorted(
                    _retain_lineage(column._lineage, locations.sort_values(), {})
                    + _place_lineage(
                        _select_lineage(
                            patch._lineage,
                            patch._written_positions,
                            len(incoming._data),
                            {},
                        ),
                        locations,
                        {},
                    ),
                    key=lambda block: block.target_start,
                )
            )
            column._written_positions = column._written_positions.union(
                locations
            ).sort_values()
            column._lineage_written = True
            if patch._resolution is not None:
                column._resolution = _patch_resolution(
                    column._resolution,
                    patch._resolution,
                    patch._written_positions,
                    locations,
                    len(candidate),
                )
            elif column._resolution is not None:
                column._resolution = _clear_resolution(
                    column._resolution, locations, len(candidate)
                )
        self._target_positions = self._target_positions.append(
            incoming._target_positions[added]
        )
        appended = candidate.iloc[len(old_data) :]
        self.table._row_count = len(candidate)
        for name, column in self.table.columns.items():
            patch = incoming.table[name]
            column._started = column._started or patch._started
            column._source_columns.update(patch._source_columns)
            if column._null_count is not None:
                delta = null_deltas.get(name, 0)
                if len(appended):
                    delta += int(appended[name].isna().sum())
                column._null_count += delta
        if len(incoming._data):
            self.table._contributing_tables.add(self.source_table)
        self._data = candidate
        self.lineage = lineage
        self._id_floor = incoming._id_floor
        shared = [self._source_mapping()]
        for column in self.table.columns.values():
            column._lineage = _share_lineage(column._lineage, shared)
