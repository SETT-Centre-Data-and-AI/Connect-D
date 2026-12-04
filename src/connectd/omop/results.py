from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import pandas as pd
from valediction.validation.issues import Issues, IssueType

from connectd.exceptions import OMOPError
from connectd.omop.helpers import _cdm_to_pandas_dtype
from connectd.omop.issues import _table_issues
from connectd.omop.schema import Schema

_OUTPUT_ISSUE_DISPLAY_TYPES = MappingProxyType(
    {
        "required_table": "MissingRequiredTable",
        "columns": "ColumnSchemaMismatch",
        "dtype": "TypeMismatch",
        "required": "MissingRequiredValues",
        "range": "IntegerOutOfRange",
        "length": "TextTooLong",
        "date_only": "InconsistentDate",
        "foreign_key": "ForeignKeyMismatch",
        "primary_key": "PrimaryKeyCollision",
        "crosswalk": "CrosswalkMismatch",
        "lineage_duplicate": "LineageDuplicate",
        "lineage_target": "InvalidLineageTarget",
        "lineage_source_conflict": "LineageSourceConflict",
        "lineage_source": "InvalidLineageSource",
        "vocabulary": "VocabularyMismatch",
    }
)


@dataclass(frozen=True)
class OutputIssue:
    code: str
    table: str
    column: str | None
    rows: tuple[int, ...]
    message: str
    scope: Literal["table", "crosswalk", "lineage"] = "table"
    severity: Literal["error", "warning"] = "error"

    @property
    def display_type(self) -> str:
        try:
            return _OUTPUT_ISSUE_DISPLAY_TYPES[self.code]
        except KeyError:
            raise OMOPError(
                f"No display label is registered for output issue code "
                f"{self.code!r}; add a PascalCase label to the output issue mapping."
            ) from None


@dataclass(frozen=True)
class BuildReport:
    schema_version: str
    schema_provenance: Mapping[str, str]
    row_counts: Mapping[str, int]
    issues: tuple[OutputIssue, ...]
    output_mode: Literal["scaffold", "source_faithful", "standard"] = "scaffold"
    terminology_versions: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    mapping_versions: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    checks_performed: tuple[str, ...] = field(
        default=(
            "schema_and_dtypes",
            "required_tables",
            "required_values",
            "text_lengths",
            "date_only",
            "primary_keys",
            "non_vocabulary_foreign_keys",
            "crosswalks",
            "lineage",
        ),
    )
    checks_not_performed: tuple[str, ...] = field(
        default=(
            "clinical_recipes",
            "vocabulary_foreign_keys",
            "concept_validity",
            "concept_domains_and_standardness",
            "mapping_coverage",
            "database_specific_storage_limits",
        ),
    )
    requested_tables: tuple[str, ...] = ()
    completed_tables: tuple[str, ...] = ()
    semantic_departures: tuple[str, ...] = ()
    mapping_coverage: Mapping[str, Mapping[str, int]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    terminology_provenance: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    birth_datetime_rules: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )

    ### Properties ###

    @property
    def checks_passed(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def scope_complete(self) -> bool:
        return (
            bool(self.requested_tables)
            and set(self.requested_tables) <= set(self.completed_tables)
            and self.checks_passed
        )

    @property
    def complete(self) -> bool:
        return False

    @property
    def status(self) -> Literal["incomplete", "issues", "scoped_complete"]:
        if not self.checks_passed:
            return "issues"
        return "scoped_complete" if self.scope_complete else "incomplete"


@dataclass(frozen=True)
class BuildResult:
    tables: Mapping[str, pd.DataFrame]
    lineage: pd.DataFrame
    report: BuildReport
    crosswalks: Mapping[str, pd.Series] = field(
        default_factory=lambda: MappingProxyType({})
    )
    provenance: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: Issues = field(default_factory=Issues)


def _positions(mask: pd.Series) -> tuple[int, ...]:
    return tuple(position for position, invalid in enumerate(mask) if invalid)


def check_output(
    schema: Schema,
    tables: Mapping[str, pd.DataFrame],
    crosswalks: Mapping[str, pd.Series],
    lineage: pd.DataFrame,
) -> tuple[OutputIssue, ...]:
    issues: list[OutputIssue] = []
    for name, definition in schema.tables.items():
        frame = tables.get(name)
        if frame is None:
            if definition.required:
                issues.append(
                    OutputIssue(
                        "required_table",
                        name,
                        None,
                        (),
                        "Required table is missing.",
                    )
                )
            continue
        if definition.required and frame.empty:
            issues.append(
                OutputIssue(
                    "required_table",
                    name,
                    None,
                    (),
                    "Required table contains no rows.",
                )
            )
        if tuple(frame.columns) != definition.column_names:
            issues.append(
                OutputIssue(
                    "columns",
                    name,
                    None,
                    (),
                    f"Expected columns in specification order: {definition.column_names}.",
                )
            )
        for column in definition.columns:
            if column.name not in frame or not frame.columns.is_unique:
                continue
            values = frame[column.name]
            expected = _cdm_to_pandas_dtype(column.cdm_type)
            dtype_ok = pd.api.types.is_dtype_equal(values.dtype, expected)
            data_issues = _table_issues(frame, definition, column.name)
            if not dtype_ok and not any(
                issue.type in {IssueType.TYPE_MISMATCH, IssueType.INTEGER_OUT_OF_RANGE}
                for issue in data_issues
            ):
                issues.append(
                    OutputIssue(
                        "dtype",
                        name,
                        column.name,
                        (),
                        f"Expected {expected}, found {values.dtype}; convert explicitly.",
                    )
                )
            codes = {
                IssueType.REQUIRED_NULL: (
                    "required",
                    "Required field or primary-key component is null.",
                ),
                IssueType.PK_NULL: (
                    "required",
                    "Required field or primary-key component is null.",
                ),
                IssueType.TYPE_MISMATCH: (
                    "dtype",
                    f"Values cannot be represented as {expected}.",
                ),
                IssueType.INTEGER_OUT_OF_RANGE: (
                    "range",
                    "Integer exceeds the Int64 range.",
                ),
                IssueType.TEXT_TOO_LONG: (
                    "length",
                    f"Text exceeds the CDM length limit of {column.max_length}.",
                ),
                IssueType.INCONSISTENT_DATE: (
                    "date_only",
                    "Date field contains a non-midnight time component.",
                ),
            }
            for issue in data_issues:
                code, message = codes[issue.type]
                issues.append(
                    OutputIssue(
                        code,
                        name,
                        column.name,
                        tuple(
                            row
                            for span in issue.ranges
                            for row in range(span.start, span.end + 1)
                        ),
                        message,
                    )
                )
            target = column.foreign_key
            if target and schema.get_table(target.table).schema != "VOCAB":
                target_frame = tables[target.table]
                if target.column in target_frame and target_frame.columns.is_unique:
                    invalid = values.notna() & ~values.isin(target_frame[target.column])
                    if invalid.any():
                        issues.append(
                            OutputIssue(
                                "foreign_key",
                                name,
                                column.name,
                                _positions(invalid),
                                f"No matching {target.table}.{target.column}.",
                            )
                        )
        keys = [column.name for column in definition.columns if column.primary_key]
        if keys and set(keys).issubset(frame.columns) and frame.columns.is_unique:
            duplicate = frame.duplicated(keys, keep=False)
            if duplicate.any():
                issues.append(
                    OutputIssue(
                        "primary_key",
                        name,
                        ", ".join(keys),
                        _positions(duplicate),
                        "Primary key is not unique across assembled batches.",
                    )
                )

    for name, crosswalk in crosswalks.items():
        key = str(crosswalk.name)
        frame = tables[name]
        if key in frame and frame.columns.is_unique:
            missing = ~crosswalk.isin(frame[key])
            if missing.any():
                issues.append(
                    OutputIssue(
                        "crosswalk",
                        name,
                        key,
                        _positions(missing),
                        "Crosswalk entries refer to entities absent from the target table.",
                        scope="crosswalk",
                    )
                )
        else:
            issues.append(
                OutputIssue(
                    "crosswalk",
                    name,
                    key,
                    (),
                    "Target ID column is missing or ambiguous.",
                    scope="crosswalk",
                )
            )

    if not lineage.empty:
        duplicate = lineage.duplicated(
            [
                "source_table",
                "source_row",
                "target_row",
                "target_table",
            ],
            keep=False,
        )
        if duplicate.any():
            issues.append(
                OutputIssue(
                    "lineage_duplicate",
                    "lineage",
                    None,
                    _positions(duplicate),
                    "Source-to-target row link was recorded more than once.",
                    scope="lineage",
                )
            )
        for target_name, group in lineage.groupby("target_table", sort=False):
            name = str(target_name)
            if name not in tables:
                issues.append(
                    OutputIssue(
                        "lineage_target",
                        name,
                        None,
                        tuple(int(index) for index in group.index),
                        "Lineage refers to a missing target table.",
                        scope="lineage",
                    )
                )
                continue
            frame = tables[name]
            distinct = group.drop_duplicates(
                ["source_table", "source_row", "target_row"]
            )
            conflict = distinct["target_row"].duplicated(keep=False)
            if conflict.any():
                issues.append(
                    OutputIssue(
                        "lineage_source_conflict",
                        name,
                        None,
                        tuple(int(index) for index in distinct.index[conflict]),
                        "A target row cannot have more than one establishing source row.",
                        scope="lineage",
                    )
                )
            positions = group["target_row"]
            missing = (
                positions.isna() | ~positions.isin(range(len(frame)))
                if pd.api.types.is_integer_dtype(positions.dtype)
                else pd.Series(True, index=group.index)
            )
            if missing.any():
                issues.append(
                    OutputIssue(
                        "lineage_target",
                        name,
                        None,
                        tuple(int(index) for index in group.index[missing]),
                        "Lineage refers to a missing target row position.",
                        scope="lineage",
                    )
                )
            source_rows = group["source_row"]
            invalid_source = (
                source_rows.isna() | source_rows.lt(0)
                if pd.api.types.is_integer_dtype(source_rows.dtype)
                else pd.Series(True, index=group.index)
            )
            if invalid_source.any():
                issues.append(
                    OutputIssue(
                        "lineage_source",
                        name,
                        None,
                        tuple(int(index) for index in group.index[invalid_source]),
                        "Lineage contains an invalid source row position.",
                        scope="lineage",
                    )
                )
    return tuple(issues)
