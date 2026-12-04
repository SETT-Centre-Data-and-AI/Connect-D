from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from connectd.exceptions import VocabularyIntegrityError

CONCEPT_FIELDS = (
    "concept_code",
    "concept_name",
    "concept_id",
    "vocabulary_id",
    "domain_id",
    "standard_concept",
    "valid_start_date",
    "valid_end_date",
    "invalid_reason",
)
AUXILIARY_FIELDS = (
    "concept_class_id",
    "code_level",
    "last_updated_month",
    "is_current",
    "retired_month",
)
REVIEW_FIELDS = ("mapping_status", "mapping_relationship", "mapping_reason")


@dataclass(frozen=True)
class VocabularyResource:
    path: Path


def _validate_mapping_columns(
    headers: Sequence[str],
    path: Path,
    prefixes: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if not headers or any(not name.strip() for name in headers):
        raise VocabularyIntegrityError(f"{path}: empty or blank mapping headers.")
    if len({name.casefold() for name in headers}) != len(headers):
        raise VocabularyIntegrityError(f"{path}: duplicate mapping headers.")
    groups = tuple(
        name.removesuffix("_concept_code")
        for name in headers
        if name.endswith("_concept_code")
    )
    if not groups or any(not group.strip() for group in groups):
        raise VocabularyIntegrityError(
            f"{path}: no non-empty vocabulary *_concept_code groups."
        )
    if len(groups) not in {1, 2}:
        raise VocabularyIntegrityError(
            f"{path}: mapping CSVs require one or two vocabulary groups."
        )
    if prefixes is not None and set(groups) != set(prefixes):
        raise VocabularyIntegrityError(
            f"{path}: configured groups {tuple(prefixes)!r} do not match {groups!r}."
        )
    allowed = {f"{prefix}_concept_code" for prefix in groups}
    unexpected = set(headers) - allowed - set(REVIEW_FIELDS)
    if unexpected:
        raise VocabularyIntegrityError(
            f"{path}: mappings may contain only prefixed concept_code columns "
            f"and review metadata; unexpected={sorted(unexpected)}."
        )
    return groups


def _validate_vocabulary_columns(headers: Sequence[str], path: Path) -> tuple[str, ...]:
    if not headers or any(not name.strip() for name in headers):
        raise VocabularyIntegrityError(f"{path}: empty or blank vocabulary headers.")
    if len({name.casefold() for name in headers}) != len(headers):
        raise VocabularyIntegrityError(f"{path}: duplicate vocabulary headers.")
    allowed = set(CONCEPT_FIELDS) | set(AUXILIARY_FIELDS)
    missing = {"concept_code"} - set(headers)
    unexpected = set(headers) - allowed
    if missing or unexpected:
        raise VocabularyIntegrityError(
            f"{path}: invalid vocabulary columns; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}. Vocabulary CSVs must contain "
            "unprefixed concept fields."
        )
    return tuple(headers)


def read_vocabulary(
    resource: VocabularyResource | str | Path, *, codes_only: bool = False
) -> pd.DataFrame:
    """Read one selected vocabulary as unprefixed string columns."""
    path = resource.path if isinstance(resource, VocabularyResource) else Path(resource)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            headers = next(reader, [])
            _validate_vocabulary_columns(headers, path)
            columns = ["concept_code"] if codes_only else headers
            positions = [headers.index(name) for name in columns]
            records = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(headers):
                    raise VocabularyIntegrityError(
                        f"{path}:{reader.line_num}: malformed CSV record."
                    )
                records.append([row[index] for index in positions])
        except (csv.Error, UnicodeError) as error:
            raise VocabularyIntegrityError(
                f"{path}: invalid vocabulary CSV."
            ) from error
    return pd.DataFrame(records, columns=columns, dtype="string")


def standardise_vocabulary(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve supplied concept fields and add no fabricated metadata."""
    if "concept_code" not in frame:
        raise ValueError("Vocabulary source must contain concept_code.")
    unknown = set(frame.columns) - set(CONCEPT_FIELDS) - set(AUXILIARY_FIELDS)
    if unknown:
        raise VocabularyIntegrityError(
            f"Unknown vocabulary metadata columns: {sorted(unknown)}."
        )
    columns = [
        *CONCEPT_FIELDS,
        *(name for name in AUXILIARY_FIELDS if name in frame),
    ]
    return frame.reindex(columns=columns, fill_value="")
