from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from datetime import date
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO
from zipfile import ZipFile

import pandas as pd
from pandas import DataFrame

from connectd.exceptions import AthenaImportError
from connectd.omop.filtering import _where_positions
from connectd.omop.terminology import _validity_date
from connectd.vocabulary import CONCEPT_FIELDS, standardise_vocabulary

_CONCEPT_COLUMNS = (*CONCEPT_FIELDS, "concept_class_id")

_RELATIONSHIP_COLUMNS = (
    "concept_id_1",
    "concept_id_2",
    "relationship_id",
    "valid_start_date",
    "valid_end_date",
    "invalid_reason",
)

_METADATA_COLUMNS = (
    "concept_id_1",
    "concept_id_2",
    "relationship_id",
    "relationship_predicate_id",
    "relationship_group",
    "mapping_source",
    "confidence",
    "mapping_tool",
    "mapper",
    "reviewer",
)

_TABLES = {
    "CONCEPT.csv": _CONCEPT_COLUMNS,
    "CONCEPT_RELATIONSHIP.csv": _RELATIONSHIP_COLUMNS,
    "VOCABULARY.csv": ("vocabulary_id", "vocabulary_version"),
    "CONCEPT_RELATIONSHIP_METADATA.csv": _METADATA_COLUMNS,
}


class _AthenaInput:
    def __init__(
        self, path: Path, stack: ExitStack, *, required_tables: set[str] | None = None
    ) -> None:
        self.path = path
        self.archive = None if path.is_dir() else stack.enter_context(ZipFile(path))
        self.members: dict[str, str] = {}
        names = (
            [entry.name for entry in path.iterdir() if entry.is_file()]
            if self.archive is None
            else [
                entry.filename
                for entry in self.archive.infolist()
                if not entry.is_dir()
            ]
        )
        for name in names:
            basename = name.replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if basename not in {table.casefold() for table in _TABLES}:
                continue
            if basename in self.members:
                raise AthenaImportError(
                    f"{path}: ambiguous Athena table {basename}."
                    " Check the Athena export tables and requested import options."
                ) from None
            self.members[basename] = name
        required = (
            set(_TABLES) - {"CONCEPT_RELATIONSHIP_METADATA.csv"}
            if required_tables is None
            else required_tables
        )
        missing = {name for name in required if not self.has(name)}
        if missing:
            raise AthenaImportError(
                f"{path}: missing Athena tables {sorted(missing)}."
                " Check the Athena export tables and requested import options."
            ) from None

    ### Public ###

    def has(self, name: str) -> bool:
        return name.casefold() in self.members

    @contextmanager
    def open(self, name: str) -> Iterator[TextIO]:
        member = self.members[name.casefold()]
        raw = (
            (self.path / member).open("rb")
            if self.archive is None
            else self.archive.open(member)
        )
        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            yield stream

    def records(self, name: str) -> Iterator[dict[str, str]]:
        with self.open(name) as stream:
            first = stream.readline()
            try:
                dialect = csv.Sniffer().sniff(first, delimiters=",\t")
                reader = csv.DictReader(
                    chain((first,), stream), dialect=dialect, strict=True
                )
                headers = reader.fieldnames or []
                if (
                    not headers
                    or any(not field.strip() for field in headers)
                    or len(set(headers)) != len(headers)
                    or not set(_TABLES[name]) <= set(headers)
                ):
                    raise AthenaImportError(
                        f"{self.path}:{name}: invalid Athena headers; required={_TABLES[name]}."
                        " Check the Athena export tables and requested import options."
                    ) from None
                for row in reader:
                    if None in row or any(value is None for value in row.values()):
                        raise AthenaImportError(
                            f"{self.path}:{name}:{reader.line_num}: malformed CSV record."
                            " Check the Athena export tables and requested import options."
                        ) from None
                    yield row
            except (csv.Error, UnicodeError) as error:
                raise AthenaImportError(
                    f"{self.path}:{name}: invalid CSV: {error}"
                    " Check the Athena export tables and requested import options."
                ) from error

    def checksums(self) -> dict[str, str]:
        result = {}
        for name in _TABLES:
            if not self.has(name):
                continue
            member = self.members[name.casefold()]
            raw = (
                (self.path / member).open("rb")
                if self.archive is None
                else self.archive.open(member)
            )
            with raw:
                digest = hashlib.sha256()
                while block := raw.read(1024 * 1024):
                    digest.update(block)
                result[name] = digest.hexdigest()
        return result


def _identifier(value: str, table: str) -> str:
    if not value.isdecimal() or not 0 < int(value) <= 2**31 - 1:
        raise AthenaImportError(
            f"{table}: invalid OMOP concept ID {value!r}."
            " Check the Athena export tables and requested import options."
        ) from None
    return str(int(value))


def _inventory_filename(value: str | Path | None, default: str, parameter: str) -> str:
    if value is None:
        return default
    if not isinstance(value, (str, Path)):
        raise AthenaImportError(
            f"{parameter} must be a vocabulary CSV filename."
            " Check the Athena export tables and requested import options."
        ) from None
    filename = str(value)
    if (
        not filename
        or Path(filename).name != filename
        or Path(filename).suffix.casefold() != ".csv"
    ):
        raise AthenaImportError(
            f"{parameter} must be a vocabulary CSV filename, not a path."
            " Check the Athena export tables and requested import options."
        ) from None
    return filename


def _active(row: dict[str, str], table: str, as_of: date) -> bool:
    try:
        start = _validity_date(row["valid_start_date"])
        end = _validity_date(row["valid_end_date"])
    except ValueError as error:
        raise AthenaImportError(
            f"{table}: invalid validity dates in {row!r}."
            " Check the Athena export tables and requested import options."
        ) from error
    if start > end or row["invalid_reason"] not in {"", "D", "U"}:
        raise AthenaImportError(
            f"{table}: invalid validity metadata in {row!r}."
            " Check the Athena export tables and requested import options."
        ) from None
    return not row["invalid_reason"] and start <= as_of <= end


def _source_concepts(
    source: _AthenaInput,
    vocabulary: str,
    as_of: date,
    filters: str | None,
    characters: tuple[str, ...],
    excluded: Counter[str],
) -> dict[str, dict[str, str]]:
    concepts: dict[str, dict[str, str]] = {}
    seen = set()
    for row in source.records("CONCEPT.csv"):
        if row["vocabulary_id"] != vocabulary:
            continue
        identifier = _identifier(row["concept_id"], "CONCEPT.csv")
        if identifier in seen:
            raise AthenaImportError(
                f"CONCEPT.csv: duplicate source concept {identifier}."
                " Check the Athena export tables and requested import options."
            ) from None
        seen.add(identifier)
        _active(row, "CONCEPT.csv", as_of)
        concepts[identifier] = row
    if filters and filters.strip() and concepts:
        frame = pd.DataFrame(concepts.values())
        positions = _where_positions(frame, filters, context="source-concept")
        selected = set(frame.iloc[positions]["concept_id"])
        excluded["source_filter"] += len(concepts) - len(selected)
        concepts = {
            key: row for key, row in concepts.items() if row["concept_id"] in selected
        }
    if not concepts:
        raise AthenaImportError(
            f"No {vocabulary!r} source concepts selected."
            " Check the Athena export tables and requested import options."
        ) from None
    translation = str.maketrans("", "", "".join(characters))
    codes: dict[str, str] = {}
    for row in concepts.values():
        code = row["concept_code"].translate(translation)
        if not code or (code in codes and codes[code] != row["concept_code"]):
            raise AthenaImportError(
                f"Source code reformatting or input creates an empty/colliding code {code!r}."
                " Check the Athena export tables and requested import options."
            ) from None
        codes[code] = row["concept_code"]
        row["concept_code"] = code
    return concepts


def _relationships(
    source: _AthenaInput,
    sources: Mapping[str, dict[str, str]],
    as_of: date,
    excluded: Counter[str],
) -> dict[tuple[str, str, str], dict[str, str]]:
    result = {}
    for row in source.records("CONCEPT_RELATIONSHIP.csv"):
        if row["concept_id_1"] not in sources or row["relationship_id"] not in {
            "Maps to",
            "Maps to value",
        }:
            continue
        if not _active(row, "CONCEPT_RELATIONSHIP.csv", as_of):
            excluded["inactive_relationship"] += 1
            continue
        target = _identifier(row["concept_id_2"], "CONCEPT_RELATIONSHIP.csv")
        key = (row["concept_id_1"], target, row["relationship_id"])
        if key in result:
            excluded["duplicate_relationship"] += 1
        else:
            result[key] = row
    return result


def _target_concepts(
    source: _AthenaInput,
    needed: set[str],
    vocabulary: str,
    as_of: date,
    filters: str | None,
    excluded: Counter[str],
) -> tuple[dict[str, dict[str, str]], dict[str, bool], dict[str, str]]:
    all_targets: dict[str, dict[str, str]] = {}
    active_targets: dict[str, bool] = {}
    unavailable = dict.fromkeys(needed, "missing_target")
    seen_targets: set[str] = set()
    seen_needed: set[str] = set()
    for row in source.records("CONCEPT.csv"):
        raw_identifier = row["concept_id"]
        if raw_identifier in needed:
            identifier = _identifier(raw_identifier, "CONCEPT.csv")
            if identifier in seen_needed:
                raise AthenaImportError(
                    f"CONCEPT.csv: duplicate target concept {identifier}."
                    " Check the Athena export tables and requested import options."
                ) from None
            seen_needed.add(identifier)
            if row["vocabulary_id"] != vocabulary:
                unavailable[identifier] = "other_target_vocabulary"
        if row["vocabulary_id"] != vocabulary:
            continue
        identifier = _identifier(raw_identifier, "CONCEPT.csv")
        if identifier in seen_targets:
            raise AthenaImportError(
                f"CONCEPT.csv: duplicate target concept {identifier}."
                " Check the Athena export tables and requested import options."
            ) from None
        seen_targets.add(identifier)
        active_targets[identifier] = _active(row, "CONCEPT.csv", as_of)
        all_targets[identifier] = row

    targets = all_targets
    if filters and filters.strip() and all_targets:
        frame = pd.DataFrame(all_targets.values())
        positions = _where_positions(frame, filters, context="target-concept")
        selected = {
            _identifier(value, "CONCEPT.csv")
            for value in frame.iloc[positions]["concept_id"]
        }
        targets = {
            identifier: row
            for identifier, row in all_targets.items()
            if identifier in selected
        }

    for identifier in needed:
        if identifier not in unavailable:
            continue
        if identifier in all_targets:
            if identifier not in targets:
                unavailable[identifier] = "target_filter"
            elif not active_targets[identifier]:
                unavailable[identifier] = "inactive_target"
            else:
                del unavailable[identifier]
    return targets, active_targets, unavailable


def _bnf_resource_month(resource_name: str, kind: str) -> tuple[int, int, int] | None:
    if kind == "current":
        match = re.search(r"_(\d{4})(\d{2})_VERSION_(\d+)$", resource_name)
        if match:
            year, month, version = map(int, match.groups())
            return year, month, version
    elif kind == "historic":
        match = re.search(r"_(\d{4})_VERSION_(\d+)$", resource_name)
        if match:
            year, version = map(int, match.groups())
            return year, 12, version
    else:
        match = re.search(r"_(\d{4})(\d{2})$", resource_name)
        if match:
            year, month = map(int, match.groups())
            return year, month, 0
    return None


def _bnf_csv_resources(metadata: dict) -> list[dict]:
    resources = metadata.get("result", {}).get("resources", [])
    return [
        resource
        for resource in resources
        if resource.get("state", "active") == "active"
        and (
            resource.get("format", "").upper() == "CSV"
            or resource.get("url", "").lower().endswith(".csv")
        )
        and resource.get("url")
    ]


def _save_vocabulary(frame: DataFrame, path: Path) -> DataFrame:
    output = standardise_vocabulary(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        output.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return output
