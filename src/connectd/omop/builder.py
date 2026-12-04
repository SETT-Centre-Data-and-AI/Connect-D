from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from numbers import Integral
from types import MappingProxyType
from typing import Literal

import pandas as pd
from valediction.datasets.datasets import DatasetItem
from valediction.io.csv_readers import FrameChunk
from valediction.support import calculate_runtime
from valediction.validation.issues import Issues

from connectd.dataset import Dataset
from connectd.exceptions import (
    ColumnConversionError,
    DatasetNotValidatedError,
    DecodeError,
    NullDecodeKeyError,
    OMOPSchemaError,
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
    UnresolvedDecodeKeyError,
)
from connectd.issues import ConnectDIssueType
from connectd.omop.filtering import _where_positions
from connectd.omop.helpers import (
    _column_reference,
    _patch_values,
    _source_column_name,
    _working_frame,
)
from connectd.omop.issues import (
    _copy_issues,
    _patch_issues,
    _remap_issues,
    _table_issues,
)
from connectd.omop.logging import log_frame
from connectd.omop.results import BuildReport, BuildResult, OutputIssue, check_output
from connectd.omop.rowset import (
    LINEAGE_COLUMNS,
    Rowset,
    _clear_resolution,
    _ColumnWrite,
    _LineageBlock,
    _patch_resolution,
    _place_lineage,
    _retain_lineage,
    _select_lineage,
    _share_lineage,
)
from connectd.omop.schema import Schema
from connectd.omop.table import OMOPTable
from connectd.omop.transformation import (
    _allocate_ids,
    _combine_columns,
    _copy_column,
)
from connectd.progress import Progress


class Builder:
    """Own schema-bound targets, row identity, lineage and batch assembly."""

    def __init__(
        self,
        dataset: Dataset,
        schema: Schema | None = None,
        *,
        chunk_size: int = 10_000_000,
        enforce_standard_vocabularies: bool = False,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TransformationInstructionError(
                "Builder requires a Connect-D Dataset."
                " Check the helper arguments and source references."
            ) from None
        if type(chunk_size) is not int or chunk_size <= 0:
            raise TransformationInstructionError(
                "chunk_size must be a positive integer."
                " Check the helper arguments and source references."
            ) from None
        if type(enforce_standard_vocabularies) is not bool:
            raise TransformationInstructionError(
                "enforce_standard_vocabularies must be a bool."
                " Check the helper arguments and source references."
            ) from None
        self.dataset = dataset
        self._require_validated()
        self.schema = schema if schema is not None else Schema()
        self.chunk_size = chunk_size
        self.enforce_standard_vocabularies = enforce_standard_vocabularies
        self._tables = self.schema.create_empty_tables()
        self._batches: dict[str, list[pd.DataFrame]] = {
            name: [] for name in self.schema.tables
        }
        self._assembled = False
        self._transformation_attempt_id = 0
        self._transformation_records: list[dict[str, object]] = []
        self._progress: Progress | None = None
        self._next_ids: dict[str, int] = {}
        self._crosswalk_columns: dict[str, tuple[str, ...]] = {}
        self._crosswalks: dict[str, dict[tuple[Hashable, ...], int]] = {}
        self._additional_crosswalk_columns: dict[
            str, dict[tuple[str, ...], tuple[str, ...]]
        ] = {}
        self._additional_crosswalks: dict[
            str, dict[tuple[str, ...], dict[tuple[Hashable, ...], int]]
        ] = {}
        self._crosswalk_source_tables: dict[str, set[str]] = {}
        self._rowset_owner = self
        self._rowset_branches: list[tuple[str, _LineageBlock, pd.Index]] = []
        self._submitted_rows: dict[str, dict[tuple[str, int, str], tuple[int, int]]] = (
            {}
        )
        self._alignment_issues: tuple[OutputIssue, ...] = ()
        self._column_sources: dict[str, set[str]] = {}
        self._source_hashes: dict[str, dict[str, pd.Series]] = {}
        self._unique_keys: dict[str, tuple[str, str]] = {}
        self._items = {
            name: OMOPTable(self, definition)
            for name, definition in self.schema.tables.items()
        }

    ### Magic ###

    def __repr__(self) -> str:
        tables = "\n".join(
            f" - {name}: required={table.definition.required}, "
            f"started={table.started}, rows={table.row_count}"
            for name, table in self._items.items()
        )
        return (
            f"Builder(schema_version={self.schema.version!r}, "
            f"chunk_size={self.chunk_size}, table_count={len(self._items)})\n{tables}"
        )

    def __getitem__(self, name: str) -> OMOPTable:
        return self._items[self.schema.get_table(name).name]

    def __getattr__(self, name: str) -> OMOPTable:
        if name.startswith("_"):
            raise AttributeError(name) from None
        try:
            return self[name]
        except OMOPSchemaError as error:
            raise AttributeError(str(error)) from error

    ### Properties ###

    @property
    def transformation_log(self) -> pd.DataFrame:
        """Return detached attempt metadata without reading or validating data."""
        return log_frame(self._transformation_records)

    @property
    def tables(self) -> Mapping[str, OMOPTable]:
        """Schema-bound targets; their data snapshots are not certified OMOP output."""
        return MappingProxyType(self._items)

    @property
    def issues(self) -> Issues:
        issues = Issues()
        for table in self._items.values():
            issues.extend(table.issues)
        return issues

    @property
    def lineage(self) -> pd.DataFrame:
        """Construct distinct row links, labelled by destination table."""
        self._require_validated()
        parts = []
        for table in self._items.values():
            lineage = table.lineage
            if not lineage.empty:
                lineage["target_table"] = pd.Series(
                    table.name, index=lineage.index, dtype="string"
                )
                parts.append(lineage)
        if parts:
            return pd.concat(parts, ignore_index=True)
        empty = next(iter(self._items.values())).lineage
        empty["target_table"] = pd.Series(dtype="string")
        return empty

    ### Public ###

    def get_or_create_ids(self, table: str, keys: pd.DataFrame) -> pd.Series:
        """Resolve entity keys, allocating only previously unseen keys."""
        self._require_collecting()
        name = self._id_table(table)
        index = self._key_index(name, keys)
        crosswalk = self._crosswalks.get(name, {})
        new_keys = [key for key in index.unique() if key not in crosswalk]
        ids = self.allocate_ids(name, len(new_keys))
        crosswalk.update(zip(new_keys, ids.tolist(), strict=True))
        self._crosswalks[name] = crosswalk
        self._crosswalk_columns[name] = tuple(str(name) for name in index.names)
        return pd.Series(
            index.map(crosswalk), dtype="Int64", name=self._id_column(name)
        )

    def lookup_ids(
        self,
        table: str,
        keys: pd.DataFrame | None = None,
        *,
        source_keys: str | Sequence[str] | None = None,
    ) -> pd.Series:
        """Resolve existing entity keys without creating missing entities."""
        self._require_validated()
        name = self._id_table(table)
        if source_keys is not None:
            if keys is not None:
                raise DecodeError(
                    "Provide keys or source_keys, not both."
                    " Use the parent decode's registered key names and order."
                ) from None
            if isinstance(source_keys, str):
                source_keys = [source_keys]
            if not source_keys:
                raise DecodeError(
                    "Provide a qualified source key or a non-empty sequence."
                    " Use the parent decode's registered key names and order."
                ) from None
            references = [_column_reference(key) for key in source_keys]
            source = references[0][0]
            if any(table != source for table, _ in references):
                raise DecodeError(
                    "ID source keys must belong to one source table."
                    " Use the parent decode's registered key names and order."
                ) from None
            if len(set(references)) != len(references):
                raise DecodeError(
                    "Source key columns must be unique ignoring case."
                    " Use the parent decode's registered key names and order."
                ) from None
            parts: list[pd.Series] = []
            for chunk in self.iterate_source_chunks(source):
                columns = [
                    _source_column_name(chunk.df, column, source)
                    for _, column in references
                ]
                parts.append(self.lookup_ids(name, chunk.df.loc[:, columns]))
            if not parts:
                empty = pd.DataFrame(columns=self._source_item(source).headers)
                columns = [
                    _source_column_name(empty, column, source)
                    for _, column in references
                ]
                return self.lookup_ids(name, empty.loc[:, columns])
            return pd.concat(parts, ignore_index=True)
        if keys is None:
            raise DecodeError(
                "Provide keys or qualified source_keys for ID lookup."
                " Use the parent decode's registered key names and order."
            ) from None
        index = self._key_index(name, keys, allow_schema_mismatch=True)
        entries = self._crosswalk_entries(name)
        requested_schema = tuple(str(column).casefold() for column in index.names)
        candidates = [
            crosswalk
            for columns, crosswalk in entries
            if tuple(column.casefold() for column in columns) == requested_schema
        ]
        if (
            not candidates
            and len(requested_schema) == 1
            and len(self._crosswalk_source_tables.get(name, set())) > 1
        ):
            single_key_entries = [
                (columns, crosswalk)
                for columns, crosswalk in entries
                if len(columns) == 1
            ]
            candidates = [crosswalk for _, crosswalk in single_key_entries]
        if not candidates:
            self._key_index(name, keys)
        resolved: list[int] = []
        missing_rows: list[int] = []
        for position, key in enumerate(index):
            matches = {crosswalk[key] for crosswalk in candidates if key in crosswalk}
            if len(matches) > 1:
                raise DecodeError(
                    "A source key matches crosswalks with conflicting target IDs."
                    " Check that source identifiers are globally unique."
                ) from None
            if not matches:
                missing_rows.append(position)
            else:
                resolved.append(matches.pop())
        if missing_rows:
            raise UnresolvedDecodeKeyError(
                f"Unresolved {name!r} crosswalk keys at source rows {missing_rows}."
                " Build the parent entities and their decode before linking these non-null keys."
            ) from None
        return pd.Series(resolved, dtype="Int64", name=self._id_column(name))

    def get_decode(self, table: str) -> pd.Series:
        """Return a detached source-key-to-ID decode for an established table."""
        self._require_validated()
        name = self._id_table(table)
        entries = self._crosswalk_entries(name)
        if not entries:
            raise UnresolvedDecodeKeyError(
                f"No crosswalk has been established for {name!r}."
                " Build the parent entities and their decode before linking these non-null keys."
            ) from None
        if len(entries) == 1:
            columns, crosswalk = entries[0]
            index = pd.MultiIndex.from_tuples(list(crosswalk), names=columns)
            return pd.Series(
                list(crosswalk.values()),
                index=index,
                dtype="Int64",
                name=self._id_column(name),
            )
        values = [
            (tuple(columns), tuple(key), value)
            for columns, crosswalk in entries
            for key, value in crosswalk.items()
        ]
        index = pd.MultiIndex.from_tuples(
            [(columns, key) for columns, key, _ in values],
            names=["key_columns", "key_values"],
        )
        return pd.Series(
            [value for _, _, value in values],
            index=index,
            dtype="Int64",
            name=self._id_column(name),
        )

    def create_rowset(
        self,
        source_table: str,
        chunk: FrameChunk,
        target_table: str,
        *,
        positions: Sequence[int] | None = None,
        branches: Sequence[str] | None = None,
        where_source: str | None = None,
    ) -> Rowset:
        """Establish selected/expanded event rows before populating their columns."""
        self._require_collecting()
        source = self._source_item(source_table).name.strip().casefold()
        selected = self._positions(chunk, positions)
        if branches is None:
            values = pd.Series(selected, dtype="int64")
            branch_names = (
                values.groupby(values, sort=False).cumcount().astype(str).tolist()
            )
        else:
            branch_names = list(branches)
        if (
            len(branch_names) != len(selected)
            or any(
                not isinstance(branch, str) or not branch.strip()
                for branch in branch_names
            )
            or len(set(zip(selected, branch_names, strict=True))) != len(selected)
        ):
            raise TransformationInstructionError(
                "Each selected source row needs a unique, non-empty branch."
                " Check the helper arguments and source references."
            ) from None
        eligible = _where_positions(chunk.df, where_source, context=f"source {source}")
        keep = pd.Index(selected, dtype="int64").isin(eligible)
        retained = [
            (position, branch)
            for position, branch, included in zip(
                selected, branch_names, keep, strict=True
            )
            if included
        ]
        selected = [position for position, _ in retained]
        branch_names = [branch for _, branch in retained]
        ids = self._allocate_row_ids(target_table, len(selected))
        return self._make_rowset(
            source, chunk, target_table, selected, ids, branch_names
        )

    def create_entity_rowset(
        self,
        source_table: str,
        chunk: FrameChunk,
        target_table: str,
        key_columns: Sequence[str],
        *,
        positions: Sequence[int] | None = None,
        where_source: str | None = None,
    ) -> Rowset:
        """Establish only new distinct entities and retain their reusable crosswalk."""
        self._require_collecting()
        source = self._source_item(source_table).name.strip().casefold()
        eligible = self._positions(chunk, positions)
        filtered = _where_positions(chunk.df, where_source, context=f"source {source}")
        eligible = pd.Index(eligible, dtype="int64")[
            pd.Index(eligible, dtype="int64").isin(filtered)
        ].tolist()
        name = self.schema.get_table(target_table).name
        if not key_columns or isinstance(key_columns, str):
            raise TransformationInstructionError(
                "Provide a non-empty sequence of source key columns."
                " Check the helper arguments and source references."
            ) from None
        keys = chunk.df.iloc[eligible].loc[
            :, [_source_column_name(chunk.df, column, source) for column in key_columns]
        ]
        index = self._key_index(name, keys)
        known = self._crosswalks.get(name, {})
        new_positions = [
            position
            for position, new in enumerate(
                ~index.isin(list(known)) & ~index.duplicated()
            )
            if new
        ]
        ids = (
            self.get_or_create_ids(name, keys)
            .iloc[pd.Index(new_positions, dtype="int64")]
            .reset_index(drop=True)
        )
        return self._make_rowset(
            source,
            chunk,
            name,
            [eligible[position] for position in new_positions],
            ids,
            ["entity"] * len(new_positions),
        )

    def add_rowset(self, rowset: Rowset) -> None:
        self._require_collecting()
        if rowset._owner is not self._rowset_owner:
            raise TransformationStateError(
                "A rowset must be submitted to the Builder that created it."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        rowset.validate_alignment()
        name = rowset.target.name
        if name in self._column_sources:
            raise TransformationStateError(
                "Cannot mix batches and whole-column operations on a table."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        if rowset.lineage.duplicated(["source_row", "mapping_branch"]).any():
            raise RowAlignmentError(
                "Each source row needs a unique mapping branch."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        identities = [
            (rowset.source_table, int(source_row), branch)
            for source_row, branch in zip(
                rowset.lineage["source_row"],
                rowset.lineage["mapping_branch"],
                strict=True,
            )
        ]
        known = self._submitted_rows.get(name, {})
        data = _working_frame(rowset.data, rowset.target)
        if data.empty:
            rowset._submitted = True
            return
        key = self._identity_column(name)
        retained_ids = self[name]._row_ids()
        incoming_ids = rowset.lineage["target_id"].copy(deep=True)
        batches = self._batches[name]
        offsets = []
        offset = 0
        for batch in batches:
            offsets.append(offset)
            offset += len(batch)
        written = [
            column.name
            for column in rowset.table.columns.values()
            if column._lineage_written and not column.definition.primary_key
        ]
        new_positions: list[int] = []
        destinations: list[int] = []
        updates: dict[int, list[tuple[int, int]]] = {}
        new_identities: dict[tuple[str, int, str], tuple[int, int]] = {}
        for position, identity in enumerate(identities):
            if identity in known:
                batch_index, local_row = known[identity]
                updates.setdefault(batch_index, []).append((position, local_row))
                destinations.append(offsets[batch_index] + local_row)
                incoming_ids.iloc[position] = retained_ids.iloc[
                    offsets[batch_index] + local_row
                ]
                if key is not None:
                    data.at[position, key] = incoming_ids.iloc[position]
            else:
                local_row = len(new_positions)
                new_identities[identity] = (len(batches), local_row)
                new_positions.append(position)
                destinations.append(offset + local_row)
        staged_batches = {}
        patched_rows: dict[tuple[int, str], list[int]] = {}
        for batch_index, pairs in updates.items():
            candidate = batches[batch_index].copy(deep=True)
            for column_name in written:
                selected_rows = rowset.table[column_name]._written_positions
                selected_pairs = [
                    (incoming, target)
                    for incoming, target in pairs
                    if incoming in selected_rows
                ]
                incoming_rows = [incoming for incoming, _ in selected_pairs]
                target_rows = [target for _, target in selected_pairs]
                if not selected_pairs:
                    continue
                patched_rows[(batch_index, column_name)] = target_rows
                _patch_values(
                    candidate,
                    data.iloc[incoming_rows][column_name],
                    pd.Index(target_rows),
                    rowset.target.get_column(column_name),
                )
            staged_batches[batch_index] = candidate
        progress_patches = [
            (
                column_name,
                batches[batch_index][column_name].iloc[positions],
                staged_batches[batch_index][column_name].iloc[positions],
            )
            for (batch_index, column_name), positions in patched_rows.items()
        ]
        target_positions = pd.Index(destinations, dtype="int64")
        repeated = target_positions[target_positions < offset].sort_values()
        appended = target_positions.where(target_positions >= offset, -1)
        incoming_cache: dict[int, tuple[_LineageBlock, ...]] = {}
        appended_cache: dict[int, tuple[_LineageBlock, ...]] = {}
        lineages = {}
        for column in rowset.table.columns.values():
            previous = self[name][column.name]._lineage
            if column.name in written:
                selected_repeated = (
                    target_positions.take(column._written_positions)
                    .intersection(repeated)
                    .sort_values()
                )
                previous = _retain_lineage(previous, selected_repeated, {})
                incoming = _place_lineage(
                    column._lineage, target_positions, incoming_cache
                )
            else:
                incoming = _place_lineage(column._lineage, appended, appended_cache)
            lineages[column.name] = tuple(
                sorted(previous + incoming, key=lambda block: block.target_start)
            )
        mapping = rowset._source_mapping()
        if len(new_positions) != len(data):
            mapping = _LineageBlock(
                rowset.source_table, mapping.source_rows.take(new_positions)
            )
        branches = pd.Index(rowset.lineage["mapping_branch"]).take(new_positions)
        lineage = rowset.lineage.copy(deep=True)
        lineage["target_id"] = incoming_ids.array
        for batch_index, candidate in staged_batches.items():
            batches[batch_index] = candidate
        if new_positions:
            batches.append(data.iloc[new_positions].reset_index(drop=True))
            self[name]._append_progress(data.iloc[new_positions])
            if key is None:
                self[name]._internal_ids = pd.concat(
                    [self[name]._internal_ids, incoming_ids.iloc[new_positions]],
                    ignore_index=True,
                )
            self._rowset_branches.append((name, mapping, branches))
            self._submitted_rows.setdefault(name, {}).update(new_identities)
        for column_name, old_values, new_values in progress_patches:
            self[name]._patch_progress(
                self[name][column_name], old_values, new_values, started=False
            )
        self[name]._contributing_tables.add(rowset.source_table)
        for column_name, blocks in lineages.items():
            column = self[name][column_name]
            patch = rowset.table[column_name]
            column._source_columns.update(patch._source_columns)
            column._started = column._started or patch._started
            column._lineage = blocks
            selected = (
                patch._written_positions.union(
                    pd.Index(new_positions, dtype="int64")
                ).sort_values()
                if column_name in written
                else pd.Index(new_positions, dtype="int64")
            )
            locations = target_positions.take(selected)
            incoming_issues = _table_issues(
                data,
                rowset.target,
                column_name,
                resolutions={column_name: patch._resolution},
            )
            column._issues = _patch_issues(
                column._issues,
                incoming_issues,
                selected,
                locations,
                offset + len(new_positions),
                self[name]._issue_parent(),
            )
            if patch._resolution is not None:
                column._resolution = _patch_resolution(
                    column._resolution,
                    patch._resolution,
                    selected,
                    locations,
                    offset + len(new_positions),
                )
            elif column._resolution is not None:
                column._resolution = _clear_resolution(
                    column._resolution,
                    locations,
                    offset + len(new_positions),
                )
            if patch._lineage_written:
                column._lineage_written = True
        rowset._data = data
        rowset.lineage = lineage
        rowset._submitted = True
        if len(repeated):
            print(
                f"{name}: {len(repeated)} rows already mapped; "
                f"overwrote {len(written)} columns; appended {len(new_positions)} rows."
            )

    def iterate_source_chunks(self, table: str) -> Iterator[FrameChunk]:
        """Yield isolated source chunks without importing or applying source dtypes."""
        self._require_validated()
        item = self._source_item(table)
        chunks = iter(
            item.iterate_data_chunks(chunk_size=self.chunk_size, apply_dtypes=False)
        )
        while True:
            self._require_validated()
            try:
                chunk = next(chunks)
            except StopIteration:
                return
            yield chunk._replace(df=chunk.df.copy(deep=True))

    def add_batch(self, table: str, batch: pd.DataFrame) -> None:
        """Collect a schema-shaped batch, taking ownership of a defensive copy."""
        self._require_collecting()
        definition = self.schema.get_table(table)
        if definition.name in self._column_sources:
            raise TransformationStateError(
                "Cannot mix batches and whole-column operations on a table."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        converted = _working_frame(batch, definition)
        if not batch.empty:
            if definition.schema != "VOCAB" and not any(
                column.primary_key for column in definition.columns
            ):
                ids = self._allocate_row_ids(definition.name, len(converted))
                self[definition.name]._internal_ids = pd.concat(
                    [self[definition.name]._internal_ids, ids], ignore_index=True
                )
            target = self[definition.name]
            self._batches[definition.name].append(converted)
            target._append_progress(converted, tuple(target.columns))
            size = target.row_count
            locations = pd.RangeIndex(size - len(converted), size)
            for column in target.columns.values():
                incoming = _table_issues(converted, definition, column.name)
                column._issues = _patch_issues(
                    column._issues,
                    incoming,
                    pd.RangeIndex(len(converted)),
                    locations,
                    size,
                    target._issue_parent(),
                )

    def assemble_tables(self) -> Mapping[str, pd.DataFrame]:
        """Concatenate each populated table once and close batch collection."""
        self._assemble_batches()
        return MappingProxyType(
            {name: table.data for name, table in self.tables.items()}
        )

    def build(self) -> None:
        self._require_validated()
        raise NotImplementedError(
            "OMOP transformation recipes are not implemented. Builder currently "
            "supports development batch assembly only, not a validated OMOP dataset."
        ) from None

    def finalise(
        self,
        *,
        feedback: bool = True,
        progress_description: str = "Finalising:",
    ) -> tuple[OutputIssue, ...]:
        """Lock this Builder and collect output-integrity issues."""
        progress = Progress(
            desc=progress_description,
            est_total=2,
            unit="step",
            starting_step="Preparing finalisation",
            enabled=feedback,
        )
        try:
            progress.begin_step("Assembling tables and locking Builder")
            self._assemble_batches()
            progress.complete_step()

            progress.begin_step("Collecting output issues")
            lineage = self.lineage
            crosswalks = {
                name: self.get_decode(name)
                for name in dict.fromkeys(
                    (*self._crosswalks, *self._additional_crosswalks)
                )
            }
            issues = self._alignment_issues + check_output(
                self.schema,
                self._tables,
                crosswalks,
                lineage,
            )
            data_issues = self.issues
            issues += tuple(
                OutputIssue(
                    "vocabulary",
                    issue.table,
                    issue.column,
                    tuple(
                        row
                        for span in issue.ranges
                        for row in range(span.start, span.end + 1)
                    ),
                    "Source value has no translation in the selected vocabularies.",
                )
                for issue in data_issues
                if issue.type == ConnectDIssueType.VOCABULARY_MISMATCH
            )
            progress.complete_step()
        except BaseException:
            runtime = calculate_runtime(start=progress.full_start).message
            progress.finish(
                postfix=f"Finalisation interrupted ({runtime})",
                good=False,
                complete=False,
            )
            raise
        else:
            runtime = calculate_runtime(start=progress.full_start).message
            progress.finish(
                postfix=(
                    f"Completed with issues ({runtime})"
                    if issues
                    else f"Completed ({runtime})"
                ),
                good=not issues,
            )
            return issues
        finally:
            progress.close()

    def to_result(self, *, feedback: bool = False) -> BuildResult:
        """Create a detached BuildResult explicitly from this finalised Builder."""
        issues = self.finalise(feedback=feedback)
        tables = {name: frame.copy(deep=True) for name, frame in self._tables.items()}
        data_issues = self.issues
        return BuildResult(
            MappingProxyType(tables),
            self.lineage,
            BuildReport(
                schema_version=self.schema.version,
                schema_provenance=MappingProxyType(dict(self.schema.provenance)),
                row_counts=MappingProxyType(
                    {name: len(frame) for name, frame in tables.items()}
                ),
                issues=issues,
            ),
            crosswalks=MappingProxyType(
                {
                    name: self.get_decode(name)
                    for name in dict.fromkeys(
                        (*self._crosswalks, *self._additional_crosswalks)
                    )
                }
            ),
            issues=data_issues,
        )

    def allocate_ids(
        self,
        table: str,
        count: int = 1,
    ) -> pd.Series:
        """Allocate IDs in the Builder-owned target namespace."""
        self._require_collecting()
        name = self.schema.get_table(table).name
        column = self._id_column(name)
        return self._allocate_row_ids(name, count).rename(column)

    ### Support ###

    def _assemble_batches(self) -> None:
        self._require_validated()
        if self._assembled:
            return
        assembled = {
            name: pd.concat(batches, ignore_index=True)
            for name, batches in self._batches.items()
            if batches
        }
        self._tables.update(assembled)
        if self._rowset_branches:
            links = pd.concat(
                [
                    pd.DataFrame(
                        {
                            "source_table": mapping.source_table,
                            "source_row": mapping.source_rows,
                            "mapping_branch": branches,
                            "target_table": table,
                        }
                    )
                    for table, mapping, branches in self._rowset_branches
                ],
                ignore_index=True,
            )
            duplicate = links.duplicated(keep=False)
            if duplicate.any():
                self._alignment_issues = (
                    OutputIssue(
                        "lineage_duplicate",
                        "lineage",
                        None,
                        tuple(int(index) for index in links.index[duplicate]),
                        "Source row and mapping branch were submitted more than once.",
                        scope="lineage",
                    ),
                )
        self._rowset_branches.clear()
        for table in self._items.values():
            table._alignment = None
        self._source_hashes.clear()
        for batches in self._batches.values():
            batches.clear()
        for table in self._items.values():
            parent = table._issue_parent()
            for column in table.columns.values():
                column._issues = _copy_issues(column._issues, parent)
        self._assembled = True

    def _require_validated(self) -> None:
        if not self.dataset.validated:
            raise DatasetNotValidatedError(
                "OMOP construction requires whole-dataset validation. "
                "First run `dataset.validate()` successfully."
            ) from None

    def _require_collecting(self) -> None:
        self._require_validated()
        if self._assembled:
            raise TransformationStateError(
                "Target tables have already been assembled. Start a new Builder "
                "to collect more batches."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None

    def _restart_table(self, table: str) -> None:
        self._require_collecting()
        target = self[table]
        empty = self.schema.create_empty_table(target.name)
        name = target.name
        self._tables[name] = empty
        self._batches[name].clear()
        self._next_ids.pop(name, None)
        self._crosswalks.pop(name, None)
        self._crosswalk_columns.pop(name, None)
        self._additional_crosswalks.pop(name, None)
        self._additional_crosswalk_columns.pop(name, None)
        self._crosswalk_source_tables.pop(name, None)
        self._column_sources.pop(name, None)
        self._source_hashes.pop(name, None)
        self._unique_keys.pop(name, None)
        self._submitted_rows.pop(name, None)
        self._rowset_branches = [
            record for record in self._rowset_branches if record[0] != name
        ]
        target._alignment = None
        target._internal_ids = pd.Series(dtype="Int64")
        target._source_lineage = target._source_lineage.iloc[:0].copy()
        target._row_count = 0
        target._contributing_tables.clear()
        target._generation += 1
        for column in target.columns.values():
            column._resolution = None
            column._lineage = ()
            column._lineage_written = False
            column._written_positions = pd.Index([], dtype="int64")
            column._null_count = 0
            column._started = False
            column._source_columns.clear()
            column._issues = Issues()
        self._transformation_records = [
            record
            for record in self._transformation_records
            if record["target_table"] != name
        ]

    def _identity_column(self, table: str) -> str | None:
        """Return a supported schema key, or use internal identity for keyless
        tables."""
        definition = self.schema.get_table(table)
        keys = [column for column in definition.columns if column.primary_key]
        if (
            definition.schema == "VOCAB"
            or len(keys) > 1
            or (keys and keys[0].cdm_type.casefold() != "integer")
        ):
            raise TransformationInstructionError(
                f"Row construction for {definition.name!r} requires a non-vocabulary "
                "table with no primary key or one integer primary key."
            ) from None
        return keys[0].name if keys else None

    def _id_column(self, table: str) -> str:
        column = self._identity_column(table)
        if column is None:
            raise TransformationInstructionError(
                f"ID allocation for {table!r} requires a non-vocabulary "
                "table with one integer primary key."
                " Build its ordinary columns instead; internal row IDs are not OMOP keys."
            ) from None
        return column

    def _allocate_row_ids(self, table: str, count: int) -> pd.Series:
        self._require_collecting()
        name = self.schema.get_table(table).name
        self._identity_column(name)
        start = self._next_ids.get(name, 1)
        ids = _allocate_ids(start, count)
        if count:
            self._next_ids[name] = start + count
        return ids

    @contextmanager
    def _column_transaction(self, target: str) -> Iterator[None]:
        table = self[target]
        data, provenance, alignment = (
            self._tables[target],
            table._source_lineage,
            table._alignment,
        )
        internal_ids = table._internal_ids
        row_count = table._row_count
        contributing_tables = set(table._contributing_tables)
        sources = {name: values.copy() for name, values in self._column_sources.items()}
        hashes = {name: values.copy() for name, values in self._source_hashes.items()}
        counters = self._next_ids.copy()
        states = {
            name: (
                column._lineage,
                column._resolution,
                column._lineage_written,
                column._written_positions,
                column._issues,
                column._null_count,
                column._started,
                set(column._source_columns),
            )
            for name, column in table.columns.items()
        }
        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            if not succeeded:
                self._tables[target] = data
                table._source_lineage, table._alignment = provenance, alignment
                table._internal_ids = internal_ids
                table._row_count = row_count
                table._contributing_tables = contributing_tables
                self._column_sources, self._source_hashes, self._next_ids = (
                    sources,
                    hashes,
                    counters,
                )
                for name, state in states.items():
                    column = table[name]
                    (
                        column._lineage,
                        column._resolution,
                        column._lineage_written,
                        column._written_positions,
                        column._issues,
                        column._null_count,
                        column._started,
                        column._source_columns,
                    ) = state

    def _prepare_column(
        self,
        source_table: str,
        target_table: str,
        operation: Callable[[Rowset], None],
        *,
        read_source: bool = True,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        dict[str, _ColumnWrite],
        dict[str, Issues],
    ]:
        self._require_collecting()
        source = self._source_item(source_table).name.strip().casefold()
        target = self.schema.get_table(target_table).name
        existing = source in self._column_sources.get(target, set())
        if target in self._unique_keys and source != self._unique_keys[target][0]:
            raise RowAlignmentError(
                "Unique entity construction retains its original source. Use explicit entity rowsets for additional sources."
            ) from None
        if self._batches[target]:
            raise TransformationStateError(
                "Cannot mix whole-column operations and batches on a table."
            ) from None
        current = self._tables[target]
        self._identity_column(target)
        provenance = self[target]._source_lineage
        source_rows = provenance.loc[provenance["source_table"].eq(source)]
        hashes_before = self._source_hashes.get(target, {}).get(source)
        start = self._next_ids.get(target, 1)
        # Reserve base IDs before allocating mapping branches, independent of chunks.
        total = (
            len(hashes_before)
            if hashes_before is not None
            else sum(len(chunk.df) for chunk in self.iterate_source_chunks(source))
        )
        expansion_start = start if existing else start + total
        data_parts = []
        lineage_parts = []
        hash_parts = []
        writes: dict[str, list[_ColumnWrite]] = {}
        stored = {name: Issues() for name in self[target].columns}
        offset = 0
        target_offset = 0

        def apply(rows: Rowset) -> None:
            nonlocal expansion_start, target_offset
            rows._staged = True
            rows._id_floor = expansion_start
            rows._initial = not existing
            operation(rows)
            rows.validate_alignment()
            if len(rows._data):
                expansion_start = max(
                    expansion_start, int(rows.lineage["target_id"].max()) + 1
                )
            for name, column in rows.table.columns.items():
                stored[name].extend(
                    _remap_issues(
                        column._issues,
                        pd.RangeIndex(len(rows._data)),
                        pd.RangeIndex(target_offset, target_offset + len(rows._data)),
                        rows.table._issue_parent(),
                    )
                )
                if column._lineage_written:
                    writes.setdefault(name, []).append(
                        _ColumnWrite(
                            column._written_positions + target_offset,
                            _place_lineage(
                                _select_lineage(
                                    column._lineage,
                                    column._written_positions,
                                    len(rows._data),
                                    {},
                                ),
                                column._written_positions + target_offset,
                                {},
                            ),
                            (
                                column._resolution.set_axis(
                                    range(
                                        target_offset, target_offset + len(rows._data)
                                    )
                                )
                                if column._resolution is not None
                                else None
                            ),
                            frozenset(column._source_columns),
                        )
                    )
            data_parts.append(rows.data)
            lineage_parts.append(rows.lineage)
            target_offset += len(rows._data)

        if not read_source:
            positions = pd.Index(source_rows.index, dtype="int64")
            data = current.loc[positions].reset_index(drop=True)
            lineage = source_rows.reset_index(drop=True).copy()
            lineage["source_position"] = pd.Series(range(len(data)), dtype="int64")
            lineage["target_table"] = target
            lineage = lineage.loc[:, list(LINEAGE_COLUMNS)]
            rows = Rowset(
                source,
                self.schema.get_table(target),
                pd.DataFrame(index=range(len(data))),
                data,
                lineage,
                self,
                _validate=False,
            )
            rows._target_positions = positions
            cache: dict[int, _LineageBlock | None] = {}
            for name, column in self[target].columns.items():
                rows.table[name]._issues = _remap_issues(
                    column._issues,
                    positions,
                    pd.RangeIndex(len(data)),
                    rows.table._issue_parent(),
                )
                rows.table[name]._lineage = _select_lineage(
                    column._lineage, positions, len(current), cache
                )
                if column._resolution is not None:
                    rows.table[name]._resolution = (
                        column._resolution.iloc[positions]
                        .reset_index(drop=True)
                        .copy(deep=True)
                    )
            apply(rows)
            if hashes_before is not None:
                hash_parts.append(hashes_before)
                offset = len(hashes_before)
        for chunk in self.iterate_source_chunks(source) if read_source else ():
            if chunk.start != offset:
                raise RowAlignmentError(
                    "Source chunks must have contiguous positional offsets."
                ) from None
            size = len(chunk.df)
            hashes = pd.util.hash_pandas_object(chunk.df, index=False).reset_index(
                drop=True
            )
            if existing:
                if hashes_before is None or not hashes.equals(
                    hashes_before.iloc[offset : offset + size].reset_index(drop=True)
                ):
                    raise RowAlignmentError(
                        "Source rows changed after target alignment; start a new Builder."
                    ) from None
                links = source_rows.loc[
                    source_rows["source_row"].ge(offset)
                    & source_rows["source_row"].lt(offset + size)
                ]
                positions = links.index
                data = current.loc[positions].reset_index(drop=True)
                lineage = links.reset_index(drop=True).copy()
                lineage["source_position"] = lineage["source_row"] - chunk.start
                lineage["target_table"] = target
                lineage = lineage.loc[:, list(LINEAGE_COLUMNS)]
                rows = Rowset(
                    source,
                    self.schema.get_table(target),
                    chunk.df,
                    data,
                    lineage,
                    self,
                    _validate=False,
                )
                rows._target_positions = pd.Index(positions, dtype="int64")
                cache = {}
                for name, column in self[target].columns.items():
                    rows.table[name]._issues = _remap_issues(
                        column._issues,
                        pd.Index(positions),
                        pd.RangeIndex(len(data)),
                        rows.table._issue_parent(),
                    )
                    rows.table[name]._lineage = _select_lineage(
                        column._lineage, rows._target_positions, len(current), cache
                    )
                    if column._resolution is not None:
                        rows.table[name]._resolution = (
                            column._resolution.iloc[positions]
                            .reset_index(drop=True)
                            .copy(deep=True)
                        )
            else:
                rows = self._make_rowset(
                    source,
                    chunk,
                    target,
                    list(range(size)),
                    _allocate_ids(start + offset, size),
                    ["column"] * size,
                )
                rows._target_positions = pd.RangeIndex(
                    len(current) + offset, len(current) + offset + size
                )
            apply(rows)
            hash_parts.append(hashes)
            offset += size
        if existing and hashes_before is not None and offset != len(hashes_before):
            raise RowAlignmentError(
                "Source row count changed; start a new Builder."
            ) from None
        if not data_parts:
            data = self.schema.create_empty_table(target)
            lineage = pd.DataFrame(columns=list(LINEAGE_COLUMNS))
            lineage["source_position"] = pd.Series(dtype="int64")
            lineage["source_row"] = pd.Series(dtype="int64")
            lineage["target_id"] = pd.Series(dtype="Int64")
            rows = Rowset(
                source,
                self.schema.get_table(target),
                pd.DataFrame(columns=self._source_item(source).headers),
                data,
                lineage,
                self,
            )
            apply(rows)
        recorded = {}
        for name, parts in writes.items():
            positions = pd.Index(
                [int(pos) for part in parts for pos in part.positions], dtype="int64"
            )
            lineage = tuple(block for part in parts for block in part.lineage)
            resolutions = [
                part.resolution for part in parts if part.resolution is not None
            ]
            resolution = (
                pd.concat(resolutions).reindex(range(target_offset))
                if resolutions
                else None
            )
            source_columns = frozenset().union(*(part.source_columns for part in parts))
            recorded[name] = _ColumnWrite(
                positions, lineage, resolution, source_columns
            )
        return (
            pd.concat(data_parts, ignore_index=True),
            pd.concat(lineage_parts, ignore_index=True),
            (
                pd.concat(hash_parts, ignore_index=True)
                if hash_parts
                else pd.Series(dtype="uint64")
            ),
            recorded,
            stored,
        )

    def _commit_column(
        self,
        source: str,
        target: str,
        prepared: tuple[
            pd.DataFrame,
            pd.DataFrame,
            pd.Series,
            dict[str, _ColumnWrite],
            dict[str, Issues],
        ],
    ) -> None:
        data, lineage, hashes, recorded, stored = prepared
        source = self._source_item(source).name.strip().casefold()
        table = self[target]
        current = self._tables[target]
        destinations = pd.Index(table._row_ids()).get_indexer(lineage["target_id"])
        added = destinations < 0
        destinations[added] = range(len(current), len(current) + int(added.sum()))
        destinations = pd.Index(destinations, dtype="int64")
        candidate = pd.concat([current, data.loc[added]], ignore_index=True)
        new_links = lineage.loc[
            added, ["source_table", "source_row", "mapping_branch", "target_id"]
        ]
        provenance = pd.concat([table._source_lineage, new_links], ignore_index=True)
        column_states = {}
        for name, column in table.columns.items():
            blocks = column._lineage
            resolution = column._resolution
            if resolution is not None:
                resolution = resolution.reindex(range(len(candidate))).copy(deep=True)
            patch = recorded.get(name)
            if patch is not None:
                selected = patch.positions
                locations = destinations.take(selected)
                _patch_values(
                    candidate, data.iloc[selected][name], locations, column.definition
                )
                blocks = _retain_lineage(blocks, locations.sort_values(), {})
                blocks += _place_lineage(patch.lineage, destinations, {})
                blocks = tuple(sorted(blocks, key=lambda block: block.target_start))
                if patch.resolution is not None:
                    resolution = _patch_resolution(
                        resolution,
                        patch.resolution,
                        selected,
                        locations,
                        len(candidate),
                    )
                elif resolution is not None:
                    resolution = _clear_resolution(
                        resolution, locations, len(candidate)
                    )
            column_states[name] = (blocks, resolution)
        self._tables[target] = candidate
        table._source_lineage = provenance
        if self._identity_column(target) is None:
            table._internal_ids = pd.concat(
                [table._internal_ids, lineage.loc[added, "target_id"]],
                ignore_index=True,
            )
        self._column_sources.setdefault(target, set()).add(source)
        self._source_hashes.setdefault(target, {})[source] = hashes
        table._alignment = (
            _LineageBlock(source, pd.Index(provenance["source_row"], dtype="int64"))
            if len(self._column_sources[target]) == 1
            else None
        )
        if len(candidate):
            self._next_ids[target] = max(
                self._next_ids.get(target, 1), int(provenance["target_id"].max()) + 1
            )
        shared = [
            block for column in table.columns.values() for block in column._lineage
        ]
        for name, (blocks, resolution) in column_states.items():
            column = table[name]
            if name in recorded:
                column._lineage_written = True
                column._started = True
                column._source_columns.update(recorded[name].source_columns)
                column._written_positions = column._written_positions.union(
                    destinations.take(recorded[name].positions)
                ).sort_values()
            column._lineage = _share_lineage(blocks, shared)
            column._resolution = resolution
            patch = recorded.get(name)
            selected = (
                patch.positions.union(pd.RangeIndex(len(data))[added]).sort_values()
                if patch is not None
                else pd.RangeIndex(len(data))[added]
            )
            column._issues = _patch_issues(
                column._issues,
                stored[name],
                selected,
                destinations.take(selected),
                len(candidate),
                table._issue_parent(),
            )
        table._row_count = len(candidate)
        appended = candidate.iloc[len(current) :]
        for name, column in table.columns.items():
            if column._null_count is not None:
                delta = int(appended[name].isna().sum())
                patch = recorded.get(name)
                if patch is not None:
                    locations = destinations.take(patch.positions)
                    existing = locations < len(current)
                    if existing.any():
                        old_values = current[name].iloc[locations[existing]]
                        new_values = candidate[name].iloc[locations[existing]]
                        delta += int(new_values.isna().sum()) - int(
                            old_values.isna().sum()
                        )
                column._null_count += delta
        if len(data):
            table._contributing_tables.add(source)

    def _build_id_column(
        self,
        target_column: str,
        source_keys: str | Sequence[str] | None,
        source_table: str | None,
    ) -> pd.Series:
        self._require_collecting()
        if isinstance(source_keys, str):
            source_keys = [source_keys]
        target, column = _column_reference(target_column)
        if self.schema.get_table(target).get_column(column).name != self._id_column(
            target
        ):
            raise TransformationInstructionError(
                "ID building requires the target's integer primary key."
                " Check the helper arguments and source references."
            ) from None
        if target in self._unique_keys:
            unique_source, key = self._unique_keys[target]
            if (
                source_table is not None
                and source_table.strip().casefold() != unique_source
            ):
                raise RowAlignmentError(
                    "Unique target is aligned to a different source table."
                    " Rebuild the affected rows from an unchanged source with matching lineage."
                ) from None
            if source_keys is not None and (
                [_column_reference(value) for value in source_keys]
                != [(unique_source, key)]
            ):
                raise DecodeError(
                    "Unique target source_keys must match its established key."
                    " Use the parent decode's registered key names and order."
                ) from None
            prepared = self._prepare_column(unique_source, target, lambda rows: None)
            self._commit_column(unique_source, target, prepared)
            return self._tables[target][column].copy(deep=True)
        if source_keys is not None and not source_keys:
            raise TransformationInstructionError(
                "Provide a qualified source key or a non-empty sequence."
                " Check the helper arguments and source references."
            ) from None
        references = (
            [_column_reference(key) for key in source_keys]
            if source_keys is not None
            else []
        )
        source = (
            source_table.strip().casefold()
            if source_table is not None
            else references[0][0] if references else None
        )
        if source is None and not references and target in self._column_sources:
            return self._tables[target][column].copy(deep=True)
        if source is None:
            raise TransformationInstructionError(
                "First ID building requires source_keys or source_table."
                " Check the helper arguments and source references."
            ) from None
        if any(table != source for table, _ in references):
            raise TransformationInstructionError(
                "ID source keys must all belong to the aligned source table."
                " Check the helper arguments and source references."
            ) from None
        if len(set(references)) != len(references):
            raise TransformationInstructionError(
                "Source key columns must be unique ignoring case."
                " Check the helper arguments and source references."
            ) from None
        key_parts: list[pd.DataFrame] = []

        def collect(rows: Rowset) -> None:
            rows.table[column]._record_source(rows)
            if references:
                key_parts.append(
                    pd.DataFrame(
                        {
                            _source_column_name(rows.source, name, source): (
                                rows.source_column(name)
                                .iloc[
                                    pd.Index(
                                        rows.lineage["source_position"], dtype="int64"
                                    )
                                ]
                                .reset_index(drop=True)
                            )
                            for _, name in references
                        }
                    )
                )

        prepared = self._prepare_column(source, target, collect)
        ids = prepared[0][self._id_column(target)]
        if references:
            keys = (
                pd.concat(key_parts, ignore_index=True)
                if key_parts
                else pd.DataFrame(columns=[name for _, name in references])
            )
            if len(keys.columns) != len(references):
                raise TransformationInstructionError(
                    "Source key columns must be unique."
                    " Check the helper arguments and source references."
                ) from None
            index = self._key_index(target, keys, allow_schema_mismatch=True)
            if index.has_duplicates:
                raise DecodeError(
                    "Whole-column entity keys must be unique; use "
                    "create_entity_rowset() to deduplicate explicitly."
                    " Use the parent decode's registered key names and order."
                ) from None
            columns = tuple(str(name) for name in index.names)
            schema_key = tuple(name.casefold() for name in columns)
            main_schema_key = tuple(
                name.casefold() for name in self._crosswalk_columns.get(target, ())
            )
            if target not in self._crosswalks:
                crosswalk = {}
            elif schema_key == main_schema_key:
                crosswalk = self._crosswalks[target].copy()
            else:
                crosswalk = (
                    self._additional_crosswalks.get(target, {})
                    .get(schema_key, {})
                    .copy()
                )
            entries = self._crosswalk_entries(target)
            for key, value in zip(index, ids.tolist(), strict=True):
                if key in crosswalk and crosswalk[key] != value:
                    raise DecodeError(
                        "Existing crosswalk conflicts with aligned target IDs."
                        " Use the parent decode's registered key names and order."
                    ) from None
                if len(schema_key) == 1:
                    for other_schema, other_crosswalk in entries:
                        if len(other_schema) == 1 and key in other_crosswalk:
                            if other_crosswalk[key] != value:
                                raise DecodeError(
                                    "A single source key maps to conflicting target IDs "
                                    "across crosswalks."
                                    " Check that source identifiers are globally unique."
                                ) from None
                crosswalk[key] = value
            if target not in self._crosswalks or schema_key == main_schema_key:
                self._crosswalks[target] = crosswalk
                self._crosswalk_columns[target] = columns
            else:
                additional = self._additional_crosswalks.setdefault(target, {})
                additional[schema_key] = crosswalk
                self._additional_crosswalk_columns.setdefault(target, {})[
                    schema_key
                ] = columns
        self._commit_column(source, target, prepared)
        if references:
            self._crosswalk_source_tables.setdefault(target, set()).add(source)
        return ids.copy(deep=True)

    def _build_unique_column(self, source_column: str, target_column: str) -> None:
        self._require_collecting()
        source, key = _column_reference(source_column)
        source = self._source_item(source).name.strip().casefold()
        target, column = _column_reference(target_column)
        definition = self.schema.get_table(target)
        if definition.get_column(column).primary_key:
            raise TransformationInstructionError(
                "Unique source values cannot overwrite a primary key."
                " Check the helper arguments and source references."
            ) from None
        if (
            target in self._column_sources
            or self._batches[target]
            or target in self._crosswalks
            or len(self._tables[target])
        ):
            raise TransformationStateError(
                "Unique construction must run before other target construction."
                " Check the construction order; restart the affected table or create a new Builder when necessary."
            ) from None
        self._id_column(target)
        crosswalk: dict[tuple[Hashable, ...], int] = {}
        data_parts: list[pd.DataFrame] = []
        lineage_parts: list[pd.DataFrame] = []
        hash_parts: list[pd.Series] = []
        offset = 0
        start = self._next_ids.get(target, 1)
        for chunk in self.iterate_source_chunks(source):
            if chunk.start != offset:
                raise RowAlignmentError(
                    "Source chunks must have contiguous positional offsets."
                    " Rebuild the affected rows from an unchanged source with matching lineage."
                ) from None
            values = chunk.df[_source_column_name(chunk.df, key, source)]
            positions: list[int] = []
            ids: list[int] = []
            for position, value in enumerate(values):
                if pd.isna(value):
                    continue
                identity = (value,)
                if identity not in crosswalk:
                    identifier = start + len(crosswalk)
                    crosswalk[identity] = identifier
                    positions.append(position)
                    ids.append(identifier)
            rows = self._make_rowset(
                source,
                chunk,
                target,
                positions,
                _allocate_ids(start + len(crosswalk) - len(ids), len(ids)),
                ["entity"] * len(ids),
            )
            _copy_column(rows, key, column)
            data_parts.append(rows.data)
            lineage_parts.append(rows.lineage)
            hash_parts.append(
                pd.util.hash_pandas_object(chunk.df, index=False).reset_index(drop=True)
            )
            offset += len(chunk.df)
        data = (
            pd.concat(data_parts, ignore_index=True)
            if data_parts
            else self.schema.create_empty_table(target)
        )
        if data[column].duplicated().any():
            raise ColumnConversionError(
                "Distinct source values collide after target dtype conversion."
                " Check the target datatype, numeric range, date format and text length."
            ) from None
        lineage = (
            pd.concat(lineage_parts, ignore_index=True)
            if lineage_parts
            else pd.DataFrame(columns=list(LINEAGE_COLUMNS))
        )
        if not lineage_parts:
            lineage["source_row"] = pd.Series(dtype="int64")
            lineage["source_position"] = pd.Series(dtype="int64")
            lineage["target_id"] = pd.Series(dtype="Int64")
        hashes = (
            pd.concat(hash_parts, ignore_index=True)
            if hash_parts
            else pd.Series(dtype="uint64")
        )
        self._commit_column(
            source,
            target,
            (
                data,
                lineage,
                hashes,
                {
                    name: _ColumnWrite(
                        pd.RangeIndex(len(data)),
                        (
                            _LineageBlock(
                                source, pd.Index(lineage["source_row"], dtype="int64")
                            ),
                        ),
                    )
                    for name in (column, self._id_column(target))
                },
                {
                    name: _table_issues(data, self.schema.get_table(target), name)
                    for name in self[target].columns
                },
            ),
        )
        self._crosswalks[target] = crosswalk
        self._crosswalk_columns[target] = (key,)
        self._unique_keys[target] = (source, key)

    def _key_index(
        self,
        table: str,
        keys: pd.DataFrame,
        *,
        allow_schema_mismatch: bool = False,
    ) -> pd.MultiIndex:
        self._id_column(table)
        if (
            not len(keys.columns)
            or not keys.columns.is_unique
            or not all(isinstance(column, str) for column in keys.columns)
        ):
            raise DecodeError(
                "Crosswalk keys require unique, named source columns."
                " Use the parent decode's registered key names and order."
            ) from None
        if keys.isna().any().any():
            raise NullDecodeKeyError(
                f"Crosswalk keys for {table!r} must not contain nulls; "
                f"missing components at source rows "
                f"{keys.isna().any(axis=1).to_numpy().nonzero()[0].tolist()}. "
                "Repair required keys, or pass allow_nulls=True to "
                "decode_from() for optional links."
            ) from None
        columns = tuple(
            _column_reference(column)[1] if "." in column else column.strip()
            for column in keys.columns
        )
        normalised = tuple(column.casefold() for column in columns)
        if not all(normalised) or len(set(normalised)) != len(normalised):
            raise DecodeError(
                "Crosswalk key columns must be unique ignoring case."
                " Use the parent decode's registered key names and order."
            ) from None
        qualifiers = {
            _column_reference(column)[0] for column in keys.columns if "." in column
        }
        if len(qualifiers) > 1:
            raise DecodeError(
                "Crosswalk keys must belong to one source table."
                " Use the parent decode's registered key names and order."
            ) from None
        registered = self._crosswalk_columns.get(table)
        if (
            registered is not None
            and tuple(column.casefold() for column in registered) != normalised
            and not allow_schema_mismatch
        ):
            raise DecodeError(
                f"Crosswalk for {table!r} uses {registered}, "
                f"not {columns}. If these source columns are aliases for the "
                "registered keys, pass key_aliases={source_key: crosswalk_key} "
                "to decode_from(); key order and values must still correspond."
            ) from None
        named = keys.copy(deep=False)
        named.columns = (
            registered
            if registered is not None
            and tuple(column.casefold() for column in registered) == normalised
            else columns
        )
        return pd.MultiIndex.from_frame(named)

    def _crosswalk_entries(
        self, table: str
    ) -> list[tuple[tuple[str, ...], dict[tuple[Hashable, ...], int]]]:
        entries = []
        if table in self._crosswalks:
            entries.append((self._crosswalk_columns[table], self._crosswalks[table]))
        for schema, crosswalk in self._additional_crosswalks.get(table, {}).items():
            columns = self._additional_crosswalk_columns[table][schema]
            entries.append((columns, crosswalk))
        return entries

    def _id_table(self, reference: str) -> str:
        if "." not in reference:
            return self.schema.get_table(reference).name
        table, column = _column_reference(reference)
        name = self.schema.get_table(table).name
        definition = self.schema.get_column(name, column)
        if definition.name != self._id_column(name):
            raise DecodeError(
                "ID references must name the target's integer primary key."
                " Use the parent decode's registered key names and order."
            ) from None
        return name

    def _source_item(self, table: str) -> DatasetItem:
        matches = [
            item
            for item in self.dataset
            if item.name.strip().casefold() == table.strip().casefold()
        ]
        if len(matches) != 1:
            reason = "Unknown" if not matches else "Ambiguous"
            raise TransformationInstructionError(
                f"{reason} Connect-D source table {table!r}. "
                f"Available tables: {', '.join(item.name for item in self.dataset)}"
                " Check the helper arguments and source references."
            ) from None
        return matches[0]

    def _positions(
        self, chunk: FrameChunk, positions: Sequence[int] | None
    ) -> list[int]:
        if not isinstance(chunk.start, Integral) or chunk.start < 0:
            raise RowAlignmentError(
                "Source chunk start must be a non-negative row offset."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        result = list(range(len(chunk.df))) if positions is None else list(positions)
        if any(
            isinstance(position, bool)
            or not isinstance(position, Integral)
            or position < 0
            or position >= len(chunk.df)
            for position in result
        ):
            raise RowAlignmentError(
                "Source positions must be valid zero-based integer offsets."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        return [int(position) for position in result]

    def _make_rowset(
        self,
        source: str,
        chunk: FrameChunk,
        target: str,
        positions: list[int],
        ids: pd.Series,
        branches: list[str],
    ) -> Rowset:
        definition = self.schema.get_table(target)
        data = self.schema.create_empty_table(target).reindex(range(len(positions)))
        key = self._identity_column(target)
        if key is not None:
            data[key] = ids.array
        lineage = pd.DataFrame(
            {
                "source_table": source,
                "source_row": pd.Series(positions, dtype="int64") + chunk.start,
                "source_position": pd.Series(positions, dtype="int64"),
                "mapping_branch": pd.Series(branches, dtype="string"),
                "target_table": definition.name,
                "target_id": ids.reset_index(drop=True),
            }
        )
        rows = Rowset(
            source_table=source,
            target=definition,
            source=chunk.df.copy(deep=True),
            data=data,
            lineage=lineage,
            _owner=self._rowset_owner,
        )
        if key is not None:
            rows.table[key]._record_source(rows)
        return rows

    def _copy_column(
        self,
        source_column: str,
        target_column: str,
        *,
        transform: Callable[[pd.Series], pd.Series] | None = None,
        null_fallback: str | int | float | None = None,
    ) -> None:
        """Build a whole column with schema-driven conversion and optional transform."""
        source, column = _column_reference(source_column)
        target, destination = _column_reference(target_column)
        if self.schema.get_table(target).get_column(destination).primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the ID column's save_decode()."
                " Check the helper arguments and source references."
            ) from None

        def copy(rows: Rowset) -> None:
            _copy_column(
                rows,
                column,
                destination,
                null_fallback=null_fallback,
                transform=transform,
            )

        prepared = self._prepare_column(source, target, copy)
        self._commit_column(source, target, prepared)

    def _combine_columns(
        self,
        source_columns: Sequence[str],
        target_column: str,
        separator: str = "",
        *,
        null_policy: Literal["fail", "propagate", "skip"] = "fail",
        transforms: Mapping[str, Callable[[pd.Series], pd.Series]] | None = None,
    ) -> None:
        """Combine whole columns from one source, preserving established rows."""
        if not source_columns or isinstance(source_columns, str):
            raise TransformationInstructionError(
                "Provide a non-empty sequence of qualified source columns."
                " Check the helper arguments and source references."
            ) from None
        references = [_column_reference(column) for column in source_columns]
        if len(set(references)) != len(references):
            raise TransformationInstructionError(
                "Source column references must be unique."
                " Check the helper arguments and source references."
            ) from None
        source = references[0][0]
        if any(table != source for table, _ in references):
            raise TransformationInstructionError(
                "Combining different source tables requires an explicit join."
                " Check the helper arguments and source references."
            ) from None
        target, destination = _column_reference(target_column)
        if self.schema.get_table(target).get_column(destination).primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the ID column's save_decode()."
                " Check the helper arguments and source references."
            ) from None
        if null_policy not in {"fail", "propagate", "skip"}:
            raise TransformationInstructionError(
                f"Unknown combine null policy {null_policy!r}."
                " Check the helper arguments and source references."
            ) from None
        if not isinstance(separator, str):
            raise TransformationInstructionError(
                "separator must be a string."
                " Check the helper arguments and source references."
            ) from None
        conversions: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {}
        for reference, transform in (transforms or {}).items():
            normalised = _column_reference(reference)
            if normalised in conversions:
                raise TransformationInstructionError(
                    "Transform keys must be unique ignoring case."
                    " Check the helper arguments and source references."
                ) from None
            conversions[normalised] = transform
        if set(conversions) - set(references):
            raise TransformationInstructionError(
                "Transform keys must be listed source columns."
                " Check the helper arguments and source references."
            ) from None

        def combine(rows: Rowset) -> None:
            _combine_columns(
                rows,
                [column for _, column in references],
                destination,
                separator,
                null_policy=null_policy,
                transforms={
                    column: transform for (_, column), transform in conversions.items()
                },
            )

        prepared = self._prepare_column(source, target, combine)
        self._commit_column(source, target, prepared)
