from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd
from valediction.validation.issues import Issues

from connectd.exceptions import (
    DecodeError,
    OMOPSchemaError,
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
)
from connectd.omop.filtering import _source_tables, _where_positions
from connectd.omop.helpers import (
    PandasDtype,
    _aligned_source,
    _assign_column,
    _cdm_to_pandas_dtype,
    _column_name,
    _column_reference,
    _source_column_name,
)
from connectd.omop.issues import _copy_issues
from connectd.omop.logging import logged
from connectd.omop.rowset import COLUMN_LINEAGE_COLUMNS, _LineageBlock
from connectd.omop.terminology import VocabularyResolver
from connectd.omop.transformation import (
    _combine_columns,
    _copy_column,
    _dates_from_parts,
    _strip_time,
    _with_null_fallback,
)

if TYPE_CHECKING:
    from connectd.omop.builder import Builder
    from connectd.omop.rowset import Rowset
    from connectd.omop.schema import Column
    from connectd.omop.table import OMOPTable


class OMOPColumn:
    """A target column with checked assignments and aligned construction methods."""

    _null_count: int | None
    _started: bool
    _source_columns: set[str]

    def __init__(self, table: OMOPTable, definition: Column) -> None:
        if definition != table.definition.get_column(definition.name):
            raise OMOPSchemaError(
                "Column definition does not match its attached table."
                " Check the supported CDM version and table/column specification."
            ) from None
        self._table = table
        self._definition = definition
        self._resolution: pd.DataFrame | None = None
        self._lineage: tuple[_LineageBlock, ...] = ()
        self._lineage_written = False
        self._written_positions = pd.Index([], dtype="int64")
        self._issues = Issues()
        self._null_count: int | None = 0 if table._rowset is None else None
        self._started = False
        self._source_columns: set[str] = set()

    ### Magic ###

    def __repr__(self) -> str:
        definition = self.definition
        qualified_name = f"{self.table.name}.{self.name}"
        foreign_key = definition.foreign_key
        target = (
            f"{foreign_key.table}.{foreign_key.column}"
            if foreign_key is not None
            else None
        )
        return (
            f"OMOPColumn(name={qualified_name!r}, dtype={self.dtype!r}, "
            f"required={definition.required}, primary_key={definition.primary_key}, "
            f"foreign_key={target!r}, started={self._started}, "
            f"total_count={self.total_count}, null_count={self.null_count}, "
            f"non_null_count={self.non_null_count}, "
            f"source_columns={sorted(self._source_columns)!r})"
        )

    ### Properties ###

    @property
    def table(self) -> OMOPTable:
        return self._table

    @property
    def builder(self) -> Builder:
        return self.table.builder

    @property
    def definition(self) -> Column:
        return self._definition

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def dtype(self) -> PandasDtype:
        return _cdm_to_pandas_dtype(self.definition.cdm_type)

    @property
    def started(self) -> bool:
        return self._started

    @property
    def total_count(self) -> int:
        return self.table.row_count

    @property
    def null_count(self) -> int:
        return self.table._column_null_count(self)

    @property
    def non_null_count(self) -> int:
        return self.total_count - self.null_count

    @property
    def source_columns(self) -> tuple[str, ...]:
        return tuple(sorted(self._source_columns))

    @property
    def data(self) -> pd.Series:
        return self.table._frame()[self.name].copy(deep=True)

    @data.setter
    def data(self, values: pd.Series) -> None:
        self.table._assign(self, values)
        self._resolution = None

    @property
    def resolution(self) -> pd.DataFrame | None:
        return None if self._resolution is None else self._resolution.copy(deep=True)

    @property
    def issues(self) -> Issues:
        return _copy_issues(self._issues)

    @property
    def lineage(self) -> pd.DataFrame:
        """Return detached source-to-target row positions for this column."""
        self.builder._require_validated()
        if not self._lineage:
            return pd.DataFrame(
                {
                    "source_table": pd.Series(dtype="string"),
                    "source_row": pd.Series(dtype="int64"),
                    "target_row": pd.Series(dtype="int64"),
                },
                columns=COLUMN_LINEAGE_COLUMNS,
            )
        return pd.concat([block.frame() for block in self._lineage], ignore_index=True)

    ### Public ###

    @logged
    def save_decode(
        self,
        source_keys: str | Sequence[str] | None = None,
        *,
        source_table: str | None = None,
    ) -> pd.Series:
        """Establish or return target IDs and optionally register their source-key
        decode."""
        self.table._require_writable()
        if self.name != self.builder._id_column(self.table.name):
            raise TransformationInstructionError(
                "ID building requires the target's integer primary key."
                " Check the helper arguments and source references."
            ) from None
        if self.table._rowset is not None:
            if source_keys is not None or source_table is not None:
                raise TransformationStateError(
                    "Rowset identity is already established."
                    " Check the construction order; restart the affected table or create a new Builder when necessary."
                ) from None
            return self.data
        return self.builder._build_id_column(
            f"{self.table.name}.{self.name}", source_keys, source_table
        )

    @logged
    def decode_from(
        self,
        source_keys: str | Sequence[str],
        table: str,
        *,
        allow_nulls: bool = False,
        key_aliases: Mapping[str, str] | None = None,
        where_source_table: str | Sequence[str] | None = None,
        where_source: str | None = None,
        where_omop: str | None = None,
    ) -> None:
        """Populate rows from source keys, optionally aliasing registered key names."""
        self.table._require_writable()
        if type(allow_nulls) is not bool:
            raise TransformationInstructionError(
                "allow_nulls must be a bool."
                " Check the helper arguments and source references."
            ) from None
        if key_aliases is not None and (
            not isinstance(key_aliases, Mapping)
            or any(
                not isinstance(source_name, str)
                or not source_name.strip()
                or not isinstance(crosswalk_name, str)
                or not crosswalk_name.strip()
                for source_name, crosswalk_name in key_aliases.items()
            )
        ):
            raise TransformationInstructionError(
                "key_aliases must map non-empty source key names to non-empty crosswalk key names."
                " Check the helper arguments and source references."
            ) from None
        aliases: dict[str, str] = {}
        if key_aliases is not None:
            for source_name, crosswalk_name in key_aliases.items():
                source_key = source_name.strip().casefold()
                if source_key in aliases:
                    raise TransformationInstructionError(
                        "key_aliases source names must be unique ignoring case."
                        " Check the helper arguments and source references."
                    ) from None
                aliases[source_key] = crosswalk_name.strip()
        keys = [source_keys] if isinstance(source_keys, str) else list(source_keys)
        if not keys:
            raise DecodeError(
                "Provide a source key or a non-empty sequence."
                " Use the parent decode's registered key names and order."
            ) from None
        if self.table._rowset is None:
            references = [_column_reference(key) for key in keys]
            source = references[0][0]
            if any(name != source for name, _ in references):
                raise DecodeError(
                    "Decode source keys must belong to one source table."
                    " Use the parent decode's registered key names and order."
                ) from None

        def lookup(rows: Rowset) -> None:
            names = [
                _source_column_name(rows.source, key, rows.source_table) for key in keys
            ]
            if len(set(names)) != len(names):
                raise TransformationInstructionError(
                    "Decode source keys must be unique ignoring case."
                    " Check the helper arguments and source references."
                ) from None
            available_names = {name.casefold() for name in names}
            if not aliases.keys() <= available_names:
                raise TransformationInstructionError(
                    "key_aliases must name source keys passed to decode_from()."
                    " Use unqualified source column names."
                    " Check the helper arguments and source references."
                ) from None
            lookup_names = [aliases.get(name.casefold(), name) for name in names]
            if len({name.casefold() for name in lookup_names}) != len(lookup_names):
                raise TransformationInstructionError(
                    "key_aliases must map to unique crosswalk key names."
                    " Check the helper arguments and source references."
                ) from None
            aligned = pd.DataFrame(
                {
                    name: _aligned_source(rows, key)
                    for name, key in zip(names, keys, strict=True)
                }
            )
            aligned.columns = lookup_names
            if allow_nulls:
                complete = aligned.notna().all(axis=1)
                decoded = self.builder.lookup_ids(table, aligned.loc[complete])
                values = pd.Series(pd.NA, index=aligned.index, dtype="Int64")
                values.loc[complete] = decoded.array
            else:
                values = self.builder.lookup_ids(table, aligned)
            _assign_column(rows, values, self.name)
            rows.table[self.name]._record_source(rows)

        self._operate(
            source if self.table._rowset is None else self.table._rowset.source_table,
            lookup,
            where_source_table=where_source_table,
            where_source=where_source,
            where_omop=where_omop,
        )

    @logged
    def fill_with(
        self,
        value: str | int | float | None,
        *,
        where_source_table: str | Sequence[str] | None = None,
        where_source: str | None = None,
        where_omop: str | None = None,
    ) -> None:
        """Fill all established rows, or only rows matching the explicit filters."""
        self.table._require_writable()
        if (
            self.table._rowset is None
            and self.table.name not in self.builder._column_sources
        ):
            raise TransformationStateError(
                "Establish target rows before filling a column."
            ) from None
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (str, int, float))
        ):
            raise TransformationInstructionError(
                "Fill value must be a scalar string, number or None."
            ) from None
        positions = self._current_positions(
            where_source_table=where_source_table,
            where_source=where_source,
            where_omop=where_omop,
        )
        self.table._assign_selected(
            self, pd.Series([value] * len(positions), dtype=object), positions
        )

    @logged
    def construct_datetime_from(
        self,
        year_column: str,
        month_column: str | None = None,
        day_column: str | None = None,
        *,
        year_fallback: int | None = None,
        month_fallback: int | None = None,
        day_fallback: int | None = None,
        where_source_table: str | Sequence[str] | None = None,
        where_source: str | None = None,
        where_omop: str | None = None,
    ) -> None:
        """Construct valid dates, replacing only missing components with explicit
        fallbacks."""
        self.table._require_writable()
        if self.definition.cdm_type.casefold() not in {"date", "datetime"}:
            raise TransformationInstructionError(
                "Datetime parts require a date or datetime target column."
                " Check the helper arguments and source references."
            ) from None
        for name, fallback, maximum in (
            ("year", year_fallback, 9999),
            ("month", month_fallback, 12),
            ("day", day_fallback, 31),
        ):
            if fallback is not None and (
                type(fallback) is not int or not 1 <= fallback <= maximum
            ):
                raise TransformationInstructionError(
                    f"{name}_fallback must be an integer from 1 to {maximum}."
                    " Check the helper arguments and source references."
                ) from None
        references = [year_column] + [
            reference
            for reference in (month_column, day_column)
            if reference is not None
        ]
        if self.table._rowset is None:
            source, _ = _column_reference(year_column)
            if any(
                _column_reference(reference)[0] != source for reference in references
            ):
                raise TransformationInstructionError(
                    "Datetime parts must belong to one source table."
                    " Check the helper arguments and source references."
                ) from None

        def construct(rows: Rowset) -> None:
            parts: dict[str, pd.Series] = {}
            for name, reference, fallback in (
                ("year", year_column, year_fallback),
                ("month", month_column, month_fallback),
                ("day", day_column, day_fallback),
            ):
                values = (
                    _aligned_source(rows, reference)
                    if reference is not None
                    else pd.Series(pd.NA, index=range(len(rows.data)), dtype="Int64")
                )
                if fallback is not None:
                    values = values.astype(object).where(values.notna(), fallback)
                parts[name] = values
            dates = _dates_from_parts(pd.DataFrame(parts))
            _assign_column(rows, dates, self.name)
            rows.table[self.name]._record_source(rows)

        self._operate(
            source if self.table._rowset is None else self.table._rowset.source_table,
            construct,
            where_source_table=where_source_table,
            where_source=where_source,
            where_omop=where_omop,
        )

    @logged
    def copy_from(
        self,
        source_columns: str | Sequence[str],
        *,
        strip_time: bool = False,
        unique_only: bool = False,
        separator: str | None = None,
        null_fallback: str | int | float | None = None,
        null_policy: Literal["fail", "propagate", "skip"] = "fail",
        where_source_table: str | Sequence[str] | None = None,
        where_source: str | None = None,
        where_omop: str | None = None,
    ) -> None:
        """Copy one source, establish unique entities, extract dates or combine
        sources."""
        self.table._require_writable()
        if type(strip_time) is not bool or type(unique_only) is not bool:
            raise TransformationInstructionError(
                "strip_time and unique_only must be bools."
            ) from None
        single = isinstance(source_columns, str)
        if isinstance(source_columns, str):
            if not source_columns.strip():
                raise TransformationInstructionError(
                    "Provide a non-empty source column reference."
                ) from None
        elif (
            not isinstance(source_columns, Sequence)
            or not source_columns
            or any(
                not isinstance(value, str) or not value.strip()
                for value in source_columns
            )
        ):
            raise TransformationInstructionError(
                "Provide a source column string or a non-empty sequence of column strings."
            ) from None
        if single and (separator is not None or null_policy != "fail"):
            raise TransformationInstructionError(
                "separator and non-default null_policy require a sequence of source columns."
            ) from None
        if not single and (strip_time or unique_only or null_fallback is not None):
            raise TransformationInstructionError(
                "strip_time, unique_only and null_fallback require a single source column string."
            ) from None
        if strip_time and (unique_only or null_fallback is not None):
            raise TransformationInstructionError(
                "strip_time cannot be combined with unique_only or null_fallback."
            ) from None
        if unique_only:
            if null_fallback is not None or any(
                value is not None
                for value in (where_source_table, where_source, where_omop)
            ):
                raise TransformationInstructionError(
                    "unique_only cannot be combined with null_fallback or filters."
                ) from None
            if self.table._rowset is not None:
                raise TransformationInstructionError(
                    "Unique construction establishes table rows, not existing rowsets."
                    " Check the helper arguments and source references."
                ) from None
            if not isinstance(source_columns, str):
                raise TransformationInstructionError(
                    "unique_only requires a source column string."
                ) from None
            self.builder._build_unique_column(
                source_columns, f"{self.table.name}.{self.name}"
            )
            self._resolution = None
            return
        if strip_time and self.definition.cdm_type.casefold() != "date":
            raise TransformationInstructionError(
                "copy_from(strip_time=True) requires an OMOP date destination."
            ) from None
        if not isinstance(source_columns, str):
            if separator is not None and not isinstance(separator, str):
                raise TransformationInstructionError(
                    "separator must be a string or None."
                ) from None
            if null_policy not in ("fail", "propagate", "skip"):
                raise TransformationInstructionError(
                    f"Unknown combine null policy {null_policy!r}."
                ) from None
            source = (
                self.table._rowset.source_table
                if self.table._rowset is not None
                else _column_reference(source_columns[0])[0]
            )
            references = (
                [_column_reference(reference) for reference in source_columns]
                if self.table._rowset is None
                else []
            )
            if any(name != source for name, _ in references):
                raise TransformationInstructionError(
                    "Combining different source tables requires an explicit join."
                ) from None
            names = [_column_name(reference, source) for reference in source_columns]
            if len(set(names)) != len(names):
                raise TransformationInstructionError(
                    "Source column references must be unique."
                ) from None

            def combine(rows: Rowset) -> None:
                _combine_columns(
                    rows,
                    source_columns,
                    self.name,
                    separator or "",
                    null_policy=null_policy,
                )

            self._operate(
                source,
                combine,
                where_source_table=where_source_table,
                where_source=where_source,
                where_omop=where_omop,
            )
            return
        omop_source = self._omop_source(source_columns)
        if omop_source is not None:
            positions = self._current_positions(
                where_source_table=where_source_table,
                where_source=where_source,
                where_omop=where_omop,
            )
            values = omop_source.data.iloc[positions].reset_index(drop=True)
            if strip_time:
                values = _strip_time(values)
            self.table._assign_selected(
                self,
                _with_null_fallback(values, null_fallback),
                positions,
                omop_source._lineage,
            )
            return
        source = (
            self.table._rowset.source_table
            if self.table._rowset is not None
            else _column_reference(source_columns)[0]
        )

        def copy(rows: Rowset) -> None:
            _copy_column(
                rows,
                source_columns,
                self.name,
                null_fallback=null_fallback,
                transform=_strip_time if strip_time else None,
            )

        self._operate(
            source,
            copy,
            where_source_table=where_source_table,
            where_source=where_source,
            where_omop=where_omop,
        )

    @logged
    def map_from(
        self,
        source_column: str,
        *,
        vocabulary_maps: VocabularyResolver | str | Path | Sequence[str | Path],
        source_vocabularies: str | Sequence[str],
        target_vocabularies: str | Sequence[str],
        target_column: str = "concept_id",
        enforce_standard_vocabularies: bool | None = None,
        allow_many: bool = False,
        where_source_table: str | Sequence[str] | None = None,
        where_source: str | None = None,
        where_omop: str | None = None,
        where_mapping: str | None = None,
    ) -> pd.DataFrame:
        self.table._require_writable()
        if enforce_standard_vocabularies is None:
            enforce_standard_vocabularies = self.builder.enforce_standard_vocabularies
        elif type(enforce_standard_vocabularies) is not bool:
            raise TransformationInstructionError(
                "enforce_standard_vocabularies must be a bool or None."
            ) from None
        if target_column not in {"concept_id", "concept_code", "concept_name"}:
            raise TransformationInstructionError(
                "target_column must be concept_id, concept_code or concept_name."
            ) from None
        target = f"{self.table.name}.{self.name}"
        resolver = (
            vocabulary_maps
            if isinstance(vocabulary_maps, VocabularyResolver)
            else VocabularyResolver.from_csv(
                vocabulary_maps, target, domains=self.definition.concept_domains
            )
        )
        # Validate selection arguments and candidate filters even for an empty selection.
        empty = resolver.resolve(
            pd.Series(dtype="string"),
            target,
            source_vocabularies=source_vocabularies,
            target_vocabularies=target_vocabularies,
            enforce_standard_vocabularies=enforce_standard_vocabularies,
            allow_many=allow_many,
            where_mapping=where_mapping,
        )
        omop_source = self._omop_source(source_column)
        results: list[pd.DataFrame] = []

        def translate(rows: Rowset) -> None:
            values = (
                rows.table[omop_source.name].data
                if omop_source is not None
                else _aligned_source(rows, source_column)
            )
            resolved = resolver.resolve(
                values,
                target,
                source_vocabularies=source_vocabularies,
                target_vocabularies=target_vocabularies,
                enforce_standard_vocabularies=enforce_standard_vocabularies,
                allow_many=allow_many,
                where_mapping=where_mapping,
                _input_rows=rows._target_positions,
            )
            missing_field = (
                resolved["concept_id"].notna() & resolved[target_column].isna()
            )
            resolved.loc[missing_field, "outcome"] = "unmapped"
            resolved.loc[missing_field, "reason"] = (
                f"Selected concept has no {target_column}."
            )
            resolved["input_row"] = rows._target_positions.get_indexer(
                resolved["input_row"]
            )
            blocks = (
                rows.table[omop_source.name]._lineage
                if omop_source is not None
                else (rows._source_mapping(),)
            )
            results.append(
                rows.table._assign_translation(
                    rows.table[self.name], resolved, target_column, blocks
                )
            )

        source = (
            self.table._rowset.source_table
            if self.table._rowset is not None
            else (
                None if omop_source is not None else _column_reference(source_column)[0]
            )
        )
        self._operate(
            source,
            translate,
            where_source_table=where_source_table,
            where_source=where_source,
            where_omop=where_omop,
        )
        return pd.concat(results, ignore_index=True) if results else empty

    ### Support ###

    def _record_source(self, rows: Rowset) -> None:
        self._lineage = (rows._source_mapping(),)
        self._lineage_written = True
        self._written_positions = pd.RangeIndex(len(rows._data))

    def _omop_source(self, reference: str) -> OMOPColumn | None:
        parts = reference.split(".")
        if parts[0].strip().casefold() != "omop":
            return None
        if len(parts) != 3 or not all(part.strip() for part in parts):
            raise TransformationInstructionError(
                f"Expected 'omop.table.column', got {reference!r}."
                " Check the helper arguments and source references."
            ) from None
        if parts[1].strip().casefold() != self.table.name:
            raise TransformationInstructionError(
                "OMOP source columns must belong to the same target table; "
                "cross-table references require an explicit join."
                " Check the helper arguments and source references."
            ) from None
        return self.table[parts[2].strip()]

    def _tables(self, selector: str | Sequence[str] | None) -> tuple[str, ...]:
        return _source_tables(
            selector, tuple(item.name for item in self.builder.dataset)
        )

    def _operate(
        self,
        source: str | None,
        operation: Callable[[Rowset], None],
        *,
        where_source_table: str | Sequence[str] | None,
        where_source: str | None,
        where_omop: str | None,
    ) -> None:
        self.table._require_writable()
        if self.definition.primary_key:
            raise TransformationInstructionError(
                "Primary keys are managed by the Builder, not column helpers."
            ) from None
        selected_tables = self._tables(where_source_table)
        previously_written = self._lineage_written
        original_ids = pd.Index(self.table._row_ids())
        previously_written_positions = self._written_positions.copy()
        for predicate, label in (
            (where_source, "where_source"),
            (where_omop, "where_omop"),
        ):
            if predicate is not None and not isinstance(predicate, str):
                raise TransformationInstructionError(
                    f"{label} must be a string or None."
                ) from None

        def apply(rows: Rowset) -> None:
            source_positions = _where_positions(
                rows.source, where_source, context=f"source {rows.source_table}"
            )
            target_positions = _where_positions(
                rows._data, where_omop, context=f"OMOP {self.table.name}"
            )
            mask = rows.lineage["source_position"].isin(source_positions)
            mask &= pd.Series(pd.RangeIndex(len(rows._data)).isin(target_positions))
            if rows.source_table not in selected_tables:
                mask[:] = False
            child = rows._selected(pd.RangeIndex(len(mask))[mask])
            # Temporary rowsets must never reserve IDs until the whole operation succeeds.
            child._staged = True
            operation(child)
            child.validate_alignment()
            if rows._initial:
                rows._adopt(child)
            else:
                rows._merge(child)

        rowset = self.table._rowset
        if rowset is not None:
            staged = rowset._selected(pd.RangeIndex(len(rowset._data)))
            staged._target_positions = pd.RangeIndex(len(rowset._data))
            for column in staged.table.columns.values():
                column._lineage_written = False
                column._written_positions = pd.Index([], dtype="int64")
            apply(staged)
            changed = staged.table[self.name]._written_positions
            count = len(changed.intersection(previously_written_positions))
            rowset._merge(staged)
            rowset._target_positions = pd.RangeIndex(len(rowset._data))
            if not rowset._staged and len(rowset._data):
                self.builder._next_ids[self.table.name] = max(
                    self.builder._next_ids.get(self.table.name, 1),
                    int(rowset.lineage["target_id"].max()) + 1,
                )
            if previously_written:
                self.table._report_overwrite(self, count)
            return
        sources = (
            (self.builder._source_item(source).name.strip().casefold(),)
            if source is not None
            else tuple(sorted(self.builder._column_sources.get(self.table.name, set())))
        )
        sources = tuple(name for name in sources if name in selected_tables)
        for name in sources:
            if (
                where_omop
                and where_omop.strip()
                and name not in self.builder._column_sources.get(self.table.name, set())
            ):
                raise TransformationStateError(
                    "where_omop requires an established source contribution. Establish "
                    "its rows first. Use where_mapping for vocabulary-candidate filters."
                ) from None
        count = 0
        with self.builder._column_transaction(self.table.name):
            for name in sources:
                prepared = self.builder._prepare_column(
                    name,
                    self.table.name,
                    apply,
                    read_source=source is not None
                    or bool(where_source and where_source.strip()),
                )
                patch = prepared[3].get(self.name)
                if patch is not None:
                    target_positions = original_ids.get_indexer(
                        prepared[1].iloc[patch.positions]["target_id"]
                    )
                    count += int(
                        pd.Index(target_positions)
                        .isin(previously_written_positions)
                        .sum()
                    )
                self.builder._commit_column(name, self.table.name, prepared)
        if previously_written:
            self.table._report_overwrite(self, count)

    def _current_positions(
        self,
        *,
        where_source_table: str | Sequence[str] | None,
        where_source: str | None,
        where_omop: str | None,
    ) -> pd.Index:
        selected = self._tables(where_source_table)
        current = self.table._frame()
        positions = _where_positions(
            current, where_omop, context=f"OMOP {self.table.name}"
        )
        rows = self.table._rowset
        lineage = self.table._source_lineage if rows is None else rows.lineage
        if len(current) and len(lineage) != len(current):
            raise RowAlignmentError(
                "Scoped construction requires source-aware row provenance."
            ) from None
        mask = pd.Series(pd.RangeIndex(len(current)).isin(positions))
        mask &= lineage["source_table"].isin(selected).reset_index(drop=True)
        if where_source is not None and not isinstance(where_source, str):
            raise TransformationInstructionError(
                "where_source must be a string or None."
            ) from None
        if where_source and where_source.strip():
            if rows is not None:
                source_positions = _where_positions(
                    rows.source, where_source, context=f"source {rows.source_table}"
                )
                mask &= rows.lineage["source_position"].isin(source_positions)
            else:
                eligible: list[int] = []

                def collect(part: Rowset) -> None:
                    source_positions = _where_positions(
                        part.source, where_source, context=f"source {part.source_table}"
                    )
                    eligible.extend(
                        part._target_positions[
                            part.lineage["source_position"].isin(source_positions)
                        ].tolist()
                    )

                for name in selected:
                    if name in self.builder._column_sources.get(self.table.name, set()):
                        self.builder._prepare_column(name, self.table.name, collect)
                mask &= pd.Series(pd.RangeIndex(len(current)).isin(eligible))
        return pd.RangeIndex(len(current))[mask]
