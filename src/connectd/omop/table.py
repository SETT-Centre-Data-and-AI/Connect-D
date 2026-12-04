from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import pandas as pd
from valediction.validation.issues import Issues

from connectd.exceptions import (
    OMOPSchemaError,
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
)
from connectd.omop.column import OMOPColumn
from connectd.omop.helpers import _patch_values, _working_column, _working_frame
from connectd.omop.issues import (
    _copy_issues,
    _IssueParent,
    _patch_issues,
    _table_issues,
)
from connectd.omop.rowset import (
    _clear_resolution,
    _LineageBlock,
    _place_lineage,
    _retain_lineage,
    _select_lineage,
)
from connectd.omop.transformation import _allocate_ids

if TYPE_CHECKING:
    from connectd.omop.builder import Builder
    from connectd.omop.rowset import Rowset
    from connectd.omop.schema import Table


class OMOPTable:
    """Schema-bound target data owned by a Builder or one of its rowsets."""

    def __init__(
        self, builder: Builder, definition: Table, *, rowset: Rowset | None = None
    ) -> None:
        if definition != builder.schema.get_table(definition.name):
            raise OMOPSchemaError(
                "Table definition does not match the attached Builder schema."
                " Check the supported CDM version and table/column specification."
            ) from None
        if rowset is not None and rowset._owner is not builder:
            raise RowAlignmentError(
                "A rowset must belong to its attached Builder."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        self._builder = builder
        self._definition = definition
        self._rowset = rowset
        self._generation = 0
        self._alignment: _LineageBlock | None = None
        self._internal_ids = pd.Series(dtype="Int64")
        self._source_lineage = pd.DataFrame(
            {
                "source_table": pd.Series(dtype="string"),
                "source_row": pd.Series(dtype="int64"),
                "mapping_branch": pd.Series(dtype="string"),
                "target_id": pd.Series(dtype="Int64"),
            }
        )
        self._columns = {
            column.name: OMOPColumn(self, column) for column in definition.columns
        }
        self._row_count = len(rowset._data) if rowset is not None else 0
        self._contributing_tables: set[str] = (
            {rowset.source_table} if rowset is not None and len(rowset._data) else set()
        )

    ### Magic ###

    def __repr__(self) -> str:
        definition = self.definition
        columns = "\n".join(
            f" - {name}: required={column.definition.required}, "
            f"started={column.started}"
            for name, column in self._columns.items()
        )
        return (
            f"OMOPTable(name={definition.name!r}, schema={definition.schema!r}, "
            f"required={definition.required}, rows={self.row_count}, "
            f"columns={len(self._columns)}, started={self.started}, "
            f"contributing_tables={sorted(self._contributing_tables)!r})"
            f"\n{columns}"
        )

    def __getitem__(self, name: str) -> OMOPColumn:
        return self._columns[self.definition.get_column(name).name]

    def __getattr__(self, name: str) -> OMOPColumn:
        if name.startswith("_"):
            raise AttributeError(name) from None
        try:
            return self[name]
        except OMOPSchemaError as error:
            raise AttributeError(str(error)) from error

    ### Properties ###

    @property
    def builder(self) -> Builder:
        return self._builder

    @property
    def definition(self) -> Table:
        return self._definition

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def row_count(self) -> int:
        return self._row_count

    @property
    def started(self) -> bool:
        return self._row_count > 0 or any(
            column.started for column in self._columns.values()
        )

    @property
    def contributing_tables(self) -> tuple[str, ...]:
        return tuple(sorted(self._contributing_tables))

    @property
    def columns(self) -> Mapping[str, OMOPColumn]:
        return MappingProxyType(self._columns)

    @property
    def lineage(self) -> pd.DataFrame:
        """Construct distinct row links, materialising shared mappings only once."""
        self.builder._require_validated()
        parts = []
        seen: set[int] = set()
        for column in self._columns.values():
            for block in column._lineage:
                if id(block) not in seen:
                    seen.add(id(block))
                    parts.append(block.frame())
        if parts:
            return (
                pd.concat(parts, ignore_index=True)
                .drop_duplicates()
                .sort_values("target_row", kind="stable")
                .reset_index(drop=True)
            )
        return next(iter(self._columns.values())).lineage

    @property
    def data(self) -> pd.DataFrame:
        return self._frame().copy(deep=True)

    @data.setter
    def data(self, values: pd.DataFrame) -> None:
        self._require_writable()
        candidate = _working_frame(values, self.definition)
        current = self._frame()
        if len(candidate) != len(current):
            raise RowAlignmentError(
                "Table values must match the established target row count."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        for column in self.definition.columns:
            if column.primary_key and not candidate[column.name].equals(
                current[column.name].reset_index(drop=True)
            ):
                raise TransformationInstructionError(
                    "Primary keys are managed by the Builder."
                    " Check the helper arguments and source references."
                ) from None
        self._replace(candidate)
        self._replace_progress(candidate)
        for item in self._columns.values():
            count = len(
                pd.RangeIndex(len(candidate)).intersection(item._written_positions)
            )
            self._report_overwrite(item, count)
            item._resolution = None
            item._lineage = ()
            item._lineage_written = True
            item._written_positions = pd.RangeIndex(len(candidate))
            item._issues = _table_issues(candidate, self.definition, item.name)

    @property
    def issues(self) -> Issues:
        issues = Issues()
        for column in self.columns.values():
            issues.extend(column._issues)
        return issues

    ### Public ###

    def restart(self) -> None:
        """Empty this Builder-owned table and reset its construction state."""
        self.builder._require_collecting()
        if self._rowset is not None:
            raise TransformationStateError(
                "Restart the Builder-owned table, not a rowset table."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        self.builder._restart_table(self.name)

    ### Support ###

    def _column_null_count(self, column: OMOPColumn) -> int:
        if column._null_count is None:
            if self._rowset is not None:
                values = self._rowset._data[column.name]
            elif self.builder._batches[self.name]:
                column._null_count = sum(
                    int(batch[column.name].isna().sum())
                    for batch in self.builder._batches[self.name]
                )
                return column._null_count
            else:
                values = self.builder._tables[self.name][column.name]
            column._null_count = int(values.isna().sum())
        return column._null_count

    def _append_progress(
        self, values: pd.DataFrame, started_columns: tuple[str, ...] = ()
    ) -> None:
        self._row_count += len(values)
        null_counts = values.isna().sum()
        started = set(started_columns)
        for name, column in self._columns.items():
            if column._null_count is not None:
                column._null_count += int(null_counts[name])
            if name in started:
                column._started = True

    def _replace_progress(self, values: pd.DataFrame) -> None:
        self._row_count = len(values)
        null_counts = values.isna().sum()
        for name, column in self._columns.items():
            column._null_count = int(null_counts[name])
            column._started = True

    def _patch_progress(
        self,
        column: OMOPColumn,
        old_values: pd.Series,
        new_values: pd.Series,
        *,
        started: bool = True,
    ) -> None:
        if column._null_count is not None:
            column._null_count += int(new_values.isna().sum()) - int(
                old_values.isna().sum()
            )
        if started:
            column._started = True

    def _row_ids(self) -> pd.Series:
        if self._rowset is not None:
            return self._rowset.lineage["target_id"]
        key = self.builder._identity_column(self.name)
        return self._frame()[key] if key is not None else self._internal_ids

    def _frame(self) -> pd.DataFrame:
        self.builder._require_validated()
        if self._rowset is not None:
            return self._rowset._data
        batches = self.builder._batches[self.name]
        if batches:
            return pd.concat(batches, ignore_index=True)
        return self.builder._tables[self.name]

    def _require_writable(self) -> None:
        self.builder._require_collecting()
        if self._rowset is not None:
            if self._rowset._owner is not self.builder:
                raise RowAlignmentError(
                    "A rowset must belong to its attached Builder."
                    " Rebuild the affected rows from an unchanged source with matching lineage."
                ) from None
            if self._rowset._submitted:
                raise TransformationStateError(
                    "Submitted rowsets cannot be modified."
                    " Check the construction order; restart the affected table or create a new Builder when necessary."
                ) from None
            self._rowset.validate_alignment()
        elif self.builder._batches[self.name]:
            raise TransformationStateError(
                "Cannot mix table replacement and pending batches; use rowsets."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None

    def _issue_parent(self) -> _IssueParent:
        if self._rowset is not None:
            data = self._rowset._data
        elif self.builder._batches[self.name]:
            batches = tuple(self.builder._batches[self.name])
            return _IssueParent(
                self.name,
                lambda: pd.concat(batches, ignore_index=True),
                [
                    column.name
                    for column in self.definition.columns
                    if column.primary_key
                ],
            )
        else:
            data = self.builder._tables[self.name]
        return _IssueParent(
            self.name,
            data,
            [column.name for column in self.definition.columns if column.primary_key],
        )

    def _replace(self, candidate: pd.DataFrame) -> None:
        if self._rowset is not None:
            self._rowset._data = candidate
        else:
            self.builder._tables[self.name] = candidate
        parent = self._issue_parent()
        for column in self.columns.values():
            column._issues = _copy_issues(column._issues, parent)

    def _report_overwrite(self, column: OMOPColumn, count: int) -> None:
        if self._rowset is not None and self._rowset._staged:
            return
        if count and column._lineage_written and not column.definition.primary_key:
            print(
                f"{self.name}.{column.name}: overwriting {count} already mapped rows."
            )

    def _assign(self, column: OMOPColumn, values: pd.Series) -> None:
        self._require_writable()
        if column.table is not self:
            raise RowAlignmentError(
                "Column belongs to another table."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        if column.definition.primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the Builder, not column helpers."
                " Check the helper arguments and source references."
            ) from None
        if not isinstance(values, pd.Series):
            raise TransformationInstructionError(
                "Column data must be a pandas Series."
                " Check the helper arguments and source references."
            ) from None
        current = self._frame()
        if len(values) != len(current):
            raise RowAlignmentError(
                "Column values must match the established target row count."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        converted = _working_column(values, column.definition)
        candidate = current.copy(deep=True)
        candidate[column.name] = converted.array
        self._replace(candidate)
        self._patch_progress(column, current[column.name], converted)
        count = len(
            pd.RangeIndex(len(candidate)).intersection(column._written_positions)
        )
        self._report_overwrite(column, count)
        column._lineage = ()
        column._lineage_written = True
        column._written_positions = pd.RangeIndex(len(candidate))
        column._issues = _table_issues(candidate, self.definition, column.name)

    def _assign_selected(
        self,
        column: OMOPColumn,
        values: pd.Series,
        positions: pd.Index,
        source_lineage: tuple[_LineageBlock, ...] = (),
    ) -> None:
        self._require_writable()
        if column.definition.primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the Builder."
            ) from None
        converted = _working_column(values, column.definition)
        if len(converted) != len(positions):
            raise RowAlignmentError(
                "Selected values must match selected target rows."
            ) from None
        current = self._frame()
        candidate = current.copy(deep=True)
        _patch_values(candidate, converted, positions, column.definition)
        blocks = _retain_lineage(column._lineage, positions, {})
        selected = _select_lineage(source_lineage, positions, len(candidate), {})
        blocks += _place_lineage(selected, positions, {})
        all_rows = positions.equals(pd.RangeIndex(len(candidate)))
        resolution = _clear_resolution(column._resolution, positions, len(candidate))
        self._replace(candidate)
        self._patch_progress(
            column,
            current[column.name].iloc[positions],
            candidate[column.name].iloc[positions],
        )
        count = len(positions.intersection(column._written_positions))
        self._report_overwrite(column, count)
        column._lineage = (
            source_lineage
            if all_rows
            else tuple(sorted(blocks, key=lambda block: block.target_start))
        )
        column._resolution = resolution
        column._lineage_written = True
        column._written_positions = positions
        selected_frame = candidate.iloc[positions].reset_index(drop=True)
        incoming = _table_issues(selected_frame, self.definition, column.name)
        column._issues = _patch_issues(
            column._issues,
            incoming,
            pd.RangeIndex(len(positions)),
            positions,
            len(candidate),
            self._issue_parent(),
        )

    def _assign_translation(
        self,
        column: OMOPColumn,
        resolution: pd.DataFrame,
        field: str,
        source_lineage: tuple[_LineageBlock, ...],
    ) -> pd.DataFrame:
        """Assign selected candidates, reusing stable source/column branch
        identities."""
        self._require_writable()
        if column.definition.primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the Builder, not column helpers."
            ) from None
        rows = self._rowset
        if rows is None:
            raise RowAlignmentError(
                "Translation requires a staged source contribution."
            ) from None
        current = rows._data
        key = self.builder._identity_column(self.name)
        current_ids = rows.lineage["target_id"]
        context = pd.concat([rows._branch_context, rows.lineage], ignore_index=True)
        registry = {
            (int(link.source_row), str(link.mapping_branch)): int(link.target_id)
            for link in context.itertuples()
        }
        allowed = set(int(value) for value in current_ids)
        start = max(
            rows._id_floor or self.builder._next_ids.get(self.name, 1),
            int(current_ids.max()) + 1 if len(current) else 1,
        )
        marker = f"/translate:{column.name}:"
        origins: list[int] = []
        records: list[int] = []
        branches: list[str] = []
        ids: list[int] = []
        seen: set[int] = set()
        for position, candidates in resolution.groupby("input_row", sort=False):
            position = int(position)
            link = rows.lineage.iloc[position]
            original = str(link["mapping_branch"])
            own_rank = (
                int(original.split(marker, 1)[1].split("/", 1)[0])
                if marker in original
                else None
            )
            for rank, record in enumerate(candidates.index):
                if own_rank is not None and rank != own_rank:
                    continue
                branch = (
                    original
                    if own_rank is not None or rank == 0
                    else f"{original}{marker}{rank}"
                )
                identity = (int(link["source_row"]), branch)
                target_id = registry.get(identity)
                if target_id is not None and target_id not in allowed:
                    continue
                if target_id is None:
                    target_id = int(_allocate_ids(start, 1).iloc[0])
                    start += 1
                    registry[identity] = target_id
                if target_id in seen:
                    continue
                seen.add(target_id)
                origins.append(position)
                records.append(int(record))
                branches.append(branch)
                ids.append(target_id)
        positions = pd.Index(origins, dtype="int64")
        applied = resolution.iloc[records].reset_index(drop=True).copy(deep=True)
        converted = _working_column(applied[field], column.definition)
        expanded = rows._selected(positions)
        if key is not None:
            expanded._data[key] = pd.Series(ids, dtype="Int64")
        expanded._data[column.name] = converted.array
        expanded.lineage["target_id"] = pd.Series(ids, dtype="Int64")
        expanded.lineage["mapping_branch"] = pd.Series(branches, dtype="string")
        expanded._id_floor = start
        applied["input_row"] = rows._target_positions.take(positions).to_numpy()
        extra = pd.RangeIndex(len(ids))[
            ~expanded.lineage["target_id"].isin(current_ids)
        ]
        for name, item in expanded.table.columns.items():
            if len(extra) and (
                item._lineage_written or item._lineage or item._resolution is not None
            ):
                item._written_positions = item._written_positions.union(
                    extra
                ).sort_values()
                item._lineage_written = True
            if name == column.name:
                item._lineage = _select_lineage(
                    source_lineage, positions, len(current), {}
                )
                item._lineage_written = True
                item._started = True
                item._written_positions = pd.RangeIndex(len(expanded._data))
                item._resolution = applied.copy(deep=True)
                item._issues = _table_issues(
                    expanded._data,
                    self.definition,
                    item.name,
                    resolutions={item.name: item._resolution},
                )
        if rows._initial:
            rows._adopt(expanded)
        else:
            rows._merge(expanded)
        return applied
