from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
from pathlib import Path

import pandas as pd
from valediction.datasets.datasets import DatasetItem
from valediction.io.csv_readers import FrameChunk
from valediction.validation.helpers import mask_to_ranges
from valediction.validation.issues import Issues

from connectd.config import VOCABULARY_MAP
from connectd.issues import ConnectDIssueType
from connectd.vocabulary import VocabularyResource, read_vocabulary


def _get_version() -> str:
    try:
        return _distribution_version("connectd")
    except PackageNotFoundError:
        return "0+unknown"


def _prepare_enumeration_columns(item: DatasetItem) -> list[tuple[str, set[str]]]:
    table_dictionary = item.table_dictionary
    if table_dictionary is None:
        return []

    dictionary_columns = [column for column in table_dictionary if column.enumerations]
    if not dictionary_columns:
        return []

    headers = item.headers
    columns = []
    for column in dictionary_columns:
        data_column = next(
            (
                name
                for name in headers
                if str(name).strip().casefold() == column.name.casefold()
            ),
            None,
        )
        if data_column is not None:
            columns.append((data_column, {str(value) for value in column.enumerations}))
    return columns


def _prepare_vocabulary_columns(
    item: DatasetItem,
    vocabulary_cache: dict[Path, frozenset[str]] | None = None,
) -> list[tuple[str, set[str]]]:
    table_dictionary = item.table_dictionary
    if table_dictionary is None:
        return []

    vocabulary_columns = [
        column
        for column in table_dictionary
        if column.vocabulary and not column.enumerations
    ]
    if not vocabulary_columns:
        return []

    cache = vocabulary_cache if vocabulary_cache is not None else {}
    headers = item.headers
    columns = []
    for column in vocabulary_columns:
        vocabularies = column.vocabulary or []
        data_column = next(
            (
                name
                for name in headers
                if str(name).strip().casefold() == column.name.casefold()
            ),
            None,
        )
        if data_column is None:
            continue

        valid_values: set[str] = set()
        for vocabulary in dict.fromkeys(vocabularies):
            if vocabulary not in VOCABULARY_MAP:
                raise ValueError(
                    f"Unknown vocabulary {vocabulary!r} referenced by "
                    f"'{item.name}.{column.name}'"
                )

            resource = VOCABULARY_MAP[vocabulary]
            vocabulary_path = resource.path.expanduser().resolve()
            if not vocabulary_path.is_file():
                raise FileNotFoundError(
                    f"Vocabulary {vocabulary!r} referenced by "
                    f"'{item.name}.{column.name}' does not exist: {vocabulary_path}"
                )

            cache_key = vocabulary_path
            if cache_key not in cache:
                reference_codes = read_vocabulary(
                    VocabularyResource(vocabulary_path),
                    codes_only=True,
                )
                cache[cache_key] = frozenset(
                    code
                    for code in reference_codes["concept_code"].tolist()
                    if code != ""
                )
            valid_values.update(cache[cache_key])

        columns.append((data_column, valid_values))
    return columns


def _check_enumeration_chunk(
    item: DatasetItem,
    chunk: FrameChunk,
    frame: pd.DataFrame,
    columns: list[tuple[str, set[str]]],
    fail_fast: bool,
) -> Issues:
    issues = Issues()
    for data_column, valid_values in columns:
        values = frame[data_column].astype("string")
        invalid = values.notna() & ~values.isin(valid_values)
        ranges = mask_to_ranges(invalid, chunk.start)
        if ranges:
            issues.add(
                ConnectDIssueType.ENUMERATION_MISMATCH,
                item.name,
                data_column,
                ranges,
                parent=item,
            )
            if fail_fast:
                break
    return issues


def _check_vocabulary_chunk(
    item: DatasetItem,
    chunk: FrameChunk,
    frame: pd.DataFrame,
    columns: list[tuple[str, set[str]]],
    fail_fast: bool,
) -> Issues:
    issues = Issues()
    for data_column, valid_values in columns:
        values = frame[data_column].astype("string")
        invalid = values.notna() & ~values.isin(valid_values)
        ranges = mask_to_ranges(invalid, chunk.start)
        if ranges:
            issues.add(
                ConnectDIssueType.VOCABULARY_MISMATCH,
                item.name,
                data_column,
                ranges,
                parent=item,
            )
            if fail_fast:
                break
    return issues
