from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar

import pandas as pd

from connectd.omop.terminology import VocabularyResolver

if TYPE_CHECKING:
    from connectd.omop.column import OMOPColumn

P = ParamSpec("P")
R = TypeVar("R")

LOG_DTYPES = {
    "attempt_id": "int64",
    "started_at": "datetime64[ns, UTC]",
    "stopped_at": "datetime64[ns, UTC]",
    "duration_seconds": "float64",
    **dict.fromkeys(
        (
            "target_table",
            "target_column",
            "source_table",
            "source_columns",
            "function",
            "variables",
            "status",
            "issue_counts_before",
            "issue_counts_after",
            "exception_type",
        ),
        "string",
    ),
}


def _safe(value: object, depth: int = 0) -> object:
    if depth >= 8:
        return {"type": type(value).__name__}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"type": "float", "value": str(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)) and type(value) in (list, tuple):
        return [_safe(item, depth + 1) for item in value]
    if isinstance(value, dict) and type(value) is dict:
        return {
            key: _safe(item, depth + 1)
            for key, item in value.items()
            if type(key) is str
        }
    if isinstance(value, VocabularyResolver):
        return {
            "type": "VocabularyResolver",
            "resources": [
                {"target": target, "path": str(spec.path)}
                for target, spec in value.mappings.items()
            ],
        }
    return {"type": type(value).__name__}


def _json(value: object) -> str:
    return json.dumps(_safe(value), sort_keys=True, ensure_ascii=True, allow_nan=False)


def _counts(column: OMOPColumn) -> dict[str, int]:
    result: dict[str, int] = {}
    for issue in column._issues:
        kind = str(issue.type.value)
        result[kind] = result.get(kind, 0) + sum(
            span.end - span.start + 1 for span in issue.ranges
        )
    return result


def _sources(
    column: OMOPColumn, arguments: dict[str, object]
) -> tuple[str | None, list[str]]:
    references: list[str] = []
    for key in (
        "source_column",
        "source_columns",
        "source_keys",
        "year_column",
        "month_column",
        "day_column",
    ):
        value = arguments.get(key)
        if isinstance(value, str):
            references.append(value)
        elif isinstance(value, (tuple, list)) and type(value) in (tuple, list):
            references.extend(item for item in value if isinstance(item, str))
    tables: set[str] = set()
    for reference in references:
        parts = [part.strip().casefold() for part in reference.split(".")]
        if len(parts) == 3 and parts[0] == "omop":
            tables.add(".".join(parts[:2]))
        elif len(parts) == 2:
            tables.add(parts[0])
        elif len(parts) == 1 and column.table._rowset is not None:
            tables.add(column.table._rowset.source_table)
    explicit = arguments.get("source_table")
    if not tables and isinstance(explicit, str):
        tables.add(explicit.strip().casefold())
    if (
        not tables
        and column.table._rowset is not None
        and arguments.get("_function") == "save_decode"
    ):
        tables.add(column.table._rowset.source_table)
    if not tables and arguments.get("_function") == "save_decode":
        tables.update(column.builder._column_sources.get(column.table.name, set()))
    return next(iter(tables)) if len(tables) == 1 else None, references


def _source_column_names(
    column: OMOPColumn,
    references: list[str],
    source_table: str | None,
    arguments: dict[str, object],
) -> set[str]:
    tables: set[str] = set()
    if source_table is not None:
        tables.add(source_table.removeprefix("omop."))
    if column.table._rowset is not None:
        tables.add(column.table._rowset.source_table)
    tables.update(_where_tables(column, arguments.get("where_source_table")))
    explicit = arguments.get("source_table")
    if isinstance(explicit, str):
        tables.add(explicit.strip().casefold().removeprefix("omop."))

    result: set[str] = set()
    for reference in references:
        parts = [part.strip().casefold() for part in reference.split(".")]
        if len(parts) == 3 and parts[0] == "omop":
            result.add(".".join(parts[1:]))
        elif len(parts) == 2:
            result.add(".".join(parts))
        elif len(parts) == 1:
            if tables:
                result.update(f"{table}.{parts[0]}" for table in tables)
            else:
                result.add(parts[0])
    return result


def _where_tables(column: OMOPColumn, selector: object) -> tuple[str, ...]:
    if isinstance(selector, str):
        return column._tables(selector)
    if isinstance(selector, (list, tuple)):
        names = tuple(item for item in selector if isinstance(item, str))
        return column._tables(names)
    return ()


def logged(
    function: Callable[Concatenate[OMOPColumn, P], R],
) -> Callable[Concatenate[OMOPColumn, P], R]:
    signature = inspect.signature(function)

    @wraps(function)
    def wrapper(column: OMOPColumn, *args: P.args, **kwargs: P.kwargs) -> R:
        builder = column.builder
        progress = builder._progress
        builder._transformation_attempt_id += 1
        attempt = builder._transformation_attempt_id
        started = datetime.now(timezone.utc)
        clock = perf_counter()
        before = _counts(column)
        arguments: dict[str, object] = {}
        exception_type = None
        if progress is not None:
            progress.begin_step(f"Building {column.name} ({function.__name__})")
        try:
            try:
                bound = signature.bind(column, *args, **kwargs)
            except TypeError:
                # Let Python raise the helper's original argument error unchanged.
                arguments = {"positional_arguments": args, "keyword_arguments": kwargs}
            else:
                bound.apply_defaults()
                arguments = {
                    key: value
                    for key, value in bound.arguments.items()
                    if key != "self"
                }
            return function(column, *args, **kwargs)
        except BaseException as error:
            exception_type = type(error).__name__
            if not arguments:
                arguments = {"positional_arguments": args, "keyword_arguments": kwargs}
            raise
        finally:
            stopped = datetime.now(timezone.utc)
            elapsed = perf_counter() - clock
            after = _counts(column)
            source_table, source_columns = _sources(
                column, {**arguments, "_function": function.__name__}
            )
            if exception_type is None:
                column._source_columns.update(
                    _source_column_names(
                        column, source_columns, source_table, arguments
                    )
                )
                if source_table is not None:
                    column.table._contributing_tables.add(
                        source_table.removeprefix("omop.")
                    )
                if column.table._rowset is not None:
                    column.table._contributing_tables.add(
                        column.table._rowset.source_table
                    )
                if arguments.get("where_source_table") is not None:
                    column.table._contributing_tables.update(
                        _where_tables(column, arguments.get("where_source_table"))
                    )
            builder._transformation_records.append(
                {
                    "attempt_id": attempt,
                    "started_at": started,
                    "stopped_at": stopped,
                    "duration_seconds": elapsed,
                    "target_table": column.table.name,
                    "target_column": column.name,
                    "source_table": source_table,
                    "source_columns": _json(source_columns),
                    "function": function.__name__,
                    "variables": _json(arguments),
                    "status": (
                        "exception"
                        if exception_type is not None
                        else "completed_with_issues" if after else "completed"
                    ),
                    "issue_counts_before": _json(before),
                    "issue_counts_after": _json(after),
                    "exception_type": exception_type,
                }
            )
            if progress is not None:
                progress.complete_step()

    return wrapper


def log_frame(records: list[dict[str, object]]) -> pd.DataFrame:
    return (
        pd.DataFrame(records, columns=list(LOG_DTYPES))
        .astype(LOG_DTYPES)
        .sort_values("attempt_id", kind="stable")
        .reset_index(drop=True)
    )
