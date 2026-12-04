from __future__ import annotations

import csv
import json
import os
import re
import shutil
import warnings
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import TextIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import requests
from pandas import DataFrame
from pandasql import sqldf

from connectd.config import (
    BNF_API,
    BNF_LEVELS,
    BNF_PACKAGES,
    PATH_MAPPING_REGISTRY,
    PATH_MAPPINGS,
    PATH_PACKAGE,
    PATH_VOCABULARIES,
    PATH_VOCABULARY_LOG,
)
from connectd.exceptions import AthenaImportError, VocabularyIntegrityError
from connectd.housekeeping.housekeeping_support import (
    _CONCEPT_COLUMNS,
    _active,
    _AthenaInput,
    _bnf_csv_resources,
    _bnf_resource_month,
    _inventory_filename,
    _relationships,
    _save_vocabulary,
    _source_concepts,
    _target_concepts,
)
from connectd.vocabulary import AUXILIARY_FIELDS, CONCEPT_FIELDS


def _validate_vocabulary_log(vocabulary_log: object, source: str) -> dict:
    if not isinstance(vocabulary_log, dict):
        raise VocabularyIntegrityError(
            f"{source}: expected a JSON object in the vocabulary log."
        ) from None

    version_date = vocabulary_log.get("version_date")
    if not isinstance(version_date, str) or not re.fullmatch(r"\d{8}", version_date):
        raise VocabularyIntegrityError(
            f"{source}: expected 'version_date' in YYYYMMDD format."
        ) from None

    for section in ("vocabulary_files", "mapping_files"):
        entries = vocabulary_log.get(section)
        if not isinstance(entries, dict):
            raise VocabularyIntegrityError(
                f"{source}: expected a {section!r} object."
            ) from None
        for filename, manually_maintained in entries.items():
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
                or Path(filename).suffix.casefold() != ".csv"
                or not isinstance(manually_maintained, bool)
            ):
                raise VocabularyIntegrityError(
                    f"{source}: invalid {section} entry {filename!r}; "
                    "expected a CSV filename mapped to a boolean."
                ) from None
    if not isinstance(vocabulary_log.get("mappings"), dict):
        raise VocabularyIntegrityError(
            f"{source}: expected a 'mappings' object."
        ) from None
    return vocabulary_log


def _read_vocabulary_log(path: str | Path) -> dict:
    log_path = Path(path)
    try:
        vocabulary_log = json.loads(log_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise VocabularyIntegrityError(
            f"{log_path}: invalid vocabulary log JSON."
        ) from error
    return _validate_vocabulary_log(vocabulary_log, str(log_path))


def export_vocabularies_to_zip(
    output_path: str | Path,
    vocabulary_log: str | Path = PATH_VOCABULARY_LOG,
    mappings_dir: str | Path = PATH_MAPPINGS,
    vocabularies_dir: str | Path = PATH_VOCABULARIES,
) -> Path:
    """Export the logged vocabulary and mapping CSVs with their log to a ZIP file."""
    output_path = Path(output_path)
    log_path = Path(vocabulary_log)
    log = _read_vocabulary_log(log_path)
    if output_path.suffix.casefold() != ".zip":
        raise VocabularyIntegrityError(
            f"{output_path}: export destination must have a .zip extension."
        ) from None
    files = [
        (
            Path(vocabularies_dir) / name,
            f"vocabularies/{name}",
        )
        for name in log["vocabulary_files"]
    ] + [
        (Path(mappings_dir) / name, f"mappings/{name}") for name in log["mapping_files"]
    ]
    for source_path, _ in files:
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Logged vocabulary resource does not exist: {source_path}"
            )

    input_paths = {log_path.resolve(), *(source.resolve() for source, _ in files)}
    if output_path.resolve() in input_paths:
        raise VocabularyIntegrityError(
            f"{output_path}: archive destination must not replace a vocabulary resource."
        ) from None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(log_path, "vocabulary_log.json")
        for source_path, archive_path in files:
            archive.write(source_path, archive_path)
    return output_path


def rebuild_published_vocabularies(
    vocabulary_archive: str | Path = PATH_PACKAGE / "vocabularies" / "vocabularies.zip",
    mapping_archive: str | Path = PATH_PACKAGE / "mappings" / "mappings.zip",
    vocabulary_log: str | Path = PATH_VOCABULARY_LOG,
    mappings_dir: str | Path = PATH_MAPPINGS,
    vocabularies_dir: str | Path = PATH_VOCABULARIES,
) -> tuple[Path, Path]:
    """Rebuild separate ZIPs containing only resources marked publishable."""
    log_path = Path(vocabulary_log)
    log = _read_vocabulary_log(log_path)
    destinations = (Path(vocabulary_archive), Path(mapping_archive))
    sources = (
        (
            Path(vocabularies_dir),
            log["vocabulary_files"],
            destinations[0],
        ),
        (
            Path(mappings_dir),
            log["mapping_files"],
            destinations[1],
        ),
    )
    selected_files: list[list[tuple[Path, str]]] = []
    for source_dir, entries, destination in sources:
        files = [
            (source_dir / filename, filename)
            for filename, publishable in entries.items()
            if publishable
        ]
        for source_path, _ in files:
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Publishable resource does not exist: {source_path}"
                )
        if destination.resolve() in {
            log_path.resolve(),
            *(source.resolve() for source, _ in files),
        }:
            raise VocabularyIntegrityError(
                f"{destination}: archive destination must not replace a resource."
            ) from None
        selected_files.append(files)

    if destinations[0].resolve() == destinations[1].resolve():
        raise VocabularyIntegrityError(
            "Vocabulary and mapping archives must have different destinations."
        ) from None
    if any(path.suffix.casefold() != ".zip" for path in destinations):
        raise VocabularyIntegrityError(
            "Resource archive destinations must end in .zip."
        )

    written: list[Path] = []
    temporary_paths: list[Path] = []
    try:
        for destination, files in zip(destinations, selected_files, strict=True):
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="wb",
                delete=False,
                dir=destination.parent,
                prefix=f".{destination.name}.",
            ) as temporary:
                temporary_path = Path(temporary.name)
            temporary_paths.append(temporary_path)
            with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
                for source_path, filename in files:
                    archive.write(source_path, filename)
            written.append(destination)

        for temporary_path, destination in zip(
            temporary_paths, destinations, strict=True
        ):
            temporary_path.replace(destination)
        return tuple(written)
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def import_vocabularies_from_zip(
    archive_path: str | Path,
    vocabulary_log: str | Path = PATH_VOCABULARY_LOG,
    mappings_dir: str | Path = PATH_MAPPINGS,
    vocabularies_dir: str | Path = PATH_VOCABULARIES,
) -> tuple[Path, ...]:
    """Import a vocabulary archive, replacing its logged package files."""
    archive_path = Path(archive_path)
    log_path = Path(vocabulary_log)
    staged_files: list[tuple[Path, Path]] = []
    try:
        with ZipFile(archive_path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise VocabularyIntegrityError(
                    f"{archive_path}: duplicate archive member names are not allowed."
                ) from None
            if "vocabulary_log.json" not in names:
                raise VocabularyIntegrityError(
                    f"{archive_path}: missing vocabulary_log.json."
                ) from None
            try:
                incoming_log = json.loads(archive.read("vocabulary_log.json"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise VocabularyIntegrityError(
                    f"{archive_path}: invalid vocabulary log JSON."
                ) from error
            incoming_log = _validate_vocabulary_log(incoming_log, str(archive_path))

            members = [
                (
                    f"vocabularies/{name}",
                    Path(vocabularies_dir) / name,
                )
                for name in incoming_log["vocabulary_files"]
            ] + [
                (f"mappings/{name}", Path(mappings_dir) / name)
                for name in incoming_log["mapping_files"]
            ]
            expected_names = {"vocabulary_log.json", *(member for member, _ in members)}
            if set(names) != expected_names:
                missing = sorted(expected_names - set(names))
                unexpected = sorted(set(names) - expected_names)
                raise VocabularyIntegrityError(
                    f"{archive_path}: archive members do not match the vocabulary log; "
                    f"missing={missing}, unexpected={unexpected}."
                ) from None

            targets = [*members, ("vocabulary_log.json", log_path)]
            if archive_path.resolve() in {target.resolve() for _, target in targets}:
                raise VocabularyIntegrityError(
                    f"{archive_path}: import archive must not replace a package resource."
                ) from None
            for member, target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    archive.open(member) as source_file,
                    NamedTemporaryFile(
                        mode="wb",
                        delete=False,
                        dir=target.parent,
                        prefix=f".{target.name}.",
                    ) as temporary_file,
                ):
                    temporary_path = Path(temporary_file.name)
                    staged_files.append((temporary_path, target))
                    shutil.copyfileobj(source_file, temporary_file)

        for temporary_path, target_path in staged_files:
            temporary_path.replace(target_path)
        return tuple(target for _, target in staged_files)
    finally:
        for temporary_path, _ in staged_files:
            temporary_path.unlink(missing_ok=True)


def update_vocabulary(
    path: str | Path,
    vocabulary: str,
    target_column: str,
    keep: str | list[str] | None = None,
    filters: str | None = None,
    remove_characters: str | list[str] | None = None,
) -> DataFrame:
    """Write an unprefixed vocabulary CSV, retaining known metadata.

    Source code columns may be selected with ``target_column``; other retained
    columns must use the shared concept/auxiliary field names.
    """
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Vocabulary source file does not exist: {source_path}")

    if not vocabulary or Path(vocabulary).name != vocabulary:
        raise ValueError("vocabulary must be a non-empty filename stem") from None

    with source_path.open(encoding="utf-8-sig", newline="") as source_file:
        frame = _read_vocabulary_frame(source_file, str(source_path))

    return _update_vocabulary_frame(
        frame,
        vocabulary,
        target_column,
        keep,
        filters,
        remove_characters,
    )


def _read_vocabulary_frame(source_file: TextIO, source_label: str) -> DataFrame:
    sample = source_file.read(8192)
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",\t").delimiter
    except csv.Error as error:
        header = sample.splitlines()[0] if sample.splitlines() else ""
        if "," not in header and "\t" not in header:
            delimiter = ","
        else:
            raise ValueError(
                f"Could not detect comma or tab delimiter in {source_label}"
            ) from error
    source_file.seek(0)
    return pd.read_csv(
        source_file, sep=delimiter, dtype="string", keep_default_na=False
    )


def _update_vocabulary_frame(
    frame: DataFrame,
    vocabulary: str,
    target_column: str,
    keep: str | list[str] | None = None,
    filters: str | None = None,
    remove_characters: str | list[str] | None = None,
) -> DataFrame:
    if target_column not in frame.columns:
        raise ValueError(
            f"Target column {target_column!r} is missing from the source vocabulary"
        ) from None

    requested_columns = [keep] if isinstance(keep, str) else (keep or [])
    extra_columns = list(dict.fromkeys(requested_columns))
    if target_column in extra_columns:
        extra_columns.remove(target_column)
    missing_columns = [
        column for column in extra_columns if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Columns requested in keep are missing: {missing_columns}"
        ) from None
    if "concept_code" in extra_columns and target_column != "concept_code":
        raise ValueError(
            "keep cannot include 'concept_code' when target_column differs"
        ) from None

    if filters and filters.strip():
        try:
            frame = sqldf(
                f"SELECT * FROM source_data WHERE {filters}",
                {"source_data": frame},
            )
        except Exception as error:
            raise ValueError(
                f"Invalid vocabulary filter {filters!r}: {error}"
            ) from error

    if remove_characters:
        characters = (
            list(remove_characters)
            if isinstance(remove_characters, str)
            else remove_characters
        )
        if any(len(character) != 1 for character in characters):
            raise ValueError(
                "remove_characters must contain single-character strings"
            ) from None
        translation = str.maketrans("", "", "".join(characters))
        frame = frame.copy()
        frame[target_column] = (
            frame[target_column].astype("string").str.translate(translation)
        )

    retained = [
        name
        for name in (*CONCEPT_FIELDS, *AUXILIARY_FIELDS)
        if name in frame and name not in {target_column, "concept_code", *extra_columns}
    ]
    output = frame[[target_column, *extra_columns, *retained]].rename(
        columns={target_column: "concept_code"}
    )
    output_path = PATH_VOCABULARIES / f"{vocabulary}.csv"
    return _save_vocabulary(output, output_path)


def _read_athena_concepts(path: str | Path) -> DataFrame:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Athena source does not exist: {source_path}")

    required_vocabulary_ids = {
        "ICD10",
        "ICD10CM",
        "SNOMED",
        "dm+d",
        "LOINC",
        "RxNorm",
        "RxNorm Extension",
        "UCUM",
    }
    with ExitStack() as stack:
        source = _AthenaInput(
            source_path,
            stack,
            required_tables={
                "CONCEPT.csv",
                "CONCEPT_RELATIONSHIP.csv",
                "VOCABULARY.csv",
            },
        )
        versions: dict[str, str] = {}
        for row in source.records("VOCABULARY.csv"):
            vocabulary_id = row["vocabulary_id"]
            if vocabulary_id not in required_vocabulary_ids:
                continue
            if vocabulary_id in versions or not row["vocabulary_version"]:
                raise AthenaImportError(
                    f"{source_path}: missing/duplicate release for {vocabulary_id!r}."
                    " Check the Athena export tables and requested import options."
                ) from None
            versions[vocabulary_id] = row["vocabulary_version"]
        missing_vocabularies = required_vocabulary_ids.difference(versions)
        if missing_vocabularies:
            raise AthenaImportError(
                f"{source_path}: missing Athena vocabularies "
                f"{sorted(missing_vocabularies)}."
                " Check the Athena export tables and requested import options."
            ) from None

        with source.open("CONCEPT.csv") as concept_file:
            frame = _read_vocabulary_frame(concept_file, f"{source_path}:CONCEPT.csv")
    missing_columns = set(_CONCEPT_COLUMNS).difference(frame.columns)
    if missing_columns:
        raise AthenaImportError(
            f"{source_path}:CONCEPT.csv is missing columns {sorted(missing_columns)}."
            " Check the Athena export tables and requested import options."
        ) from None
    return frame


def update_athena_resources(path: str | Path) -> tuple[Path, ...]:
    """Replace Connect-D's Athena inventories and mappings from a ZIP or directory."""
    concepts = _read_athena_concepts(path)
    vocabulary_updates = (
        (
            "DIAGNOSIS_ICD10",
            ["concept_name", "vocabulary_id"],
            "vocabulary_id = 'ICD10' "
            "AND concept_class_id NOT IN ('ICD10 Chapter', 'ICD10 SubChapter') "
            "AND concept_name <> 'Invalid ICD10 Concept, do not use'",
            ".",
        ),
        (
            "DIAGNOSIS_ICD10CM",
            ["concept_name", "vocabulary_id"],
            "vocabulary_id = 'ICD10CM' "
            "AND concept_name <> 'Invalid ICD10 Concept, do not use'",
            ".",
        ),
        (
            "DIAGNOSIS_SNOMED",
            ["concept_name", "concept_class_id"],
            "vocabulary_id = 'SNOMED' " "AND domain_id IN ('Condition', 'Observation')",
            None,
        ),
        (
            "DMD",
            ["concept_name", "domain_id", "concept_class_id"],
            "vocabulary_id = 'dm+d' "
            "AND domain_id IN ('Device', 'Drug') "
            "AND concept_class_id <> 'Supplier'",
            None,
        ),
        (
            "LOINC",
            ["concept_name", "domain_id", "concept_class_id"],
            "vocabulary_id = 'LOINC' AND concept_class_id = 'Lab Test'",
            None,
        ),
        (
            "RXNORM",
            None,
            "vocabulary_id = 'RxNorm'",
            None,
        ),
        (
            "RXNORMX",
            None,
            "vocabulary_id = 'RxNorm Extension'",
            None,
        ),
        (
            "UCUM",
            ["concept_name"],
            "vocabulary_id = 'UCUM'",
            None,
        ),
    )
    for vocabulary, keep, filters, remove_characters in vocabulary_updates:
        _update_vocabulary_frame(
            concepts,
            vocabulary=vocabulary,
            target_column="concept_code",
            keep=keep,
            filters=filters,
            remove_characters=remove_characters,
        )

    mapping_definitions = (
        (
            "DIAGNOSIS_ICD10_SNOMED.csv",
            "ICD10",
            "SNOMED",
            "icd10",
            "snomed",
            "DIAGNOSIS_ICD10.csv",
            "DIAGNOSIS_SNOMED.csv",
            ".",
        ),
        (
            "DIAGNOSIS_ICD10CM_SNOMED.csv",
            "ICD10CM",
            "SNOMED",
            "icd10cm",
            "snomed",
            "DIAGNOSIS_ICD10CM.csv",
            "DIAGNOSIS_SNOMED.csv",
            ".",
        ),
        (
            "DMD_RXNORM.csv",
            "dm+d",
            "RxNorm",
            "dmd",
            "rxnorm",
            "DMD.csv",
            "RXNORM.csv",
            None,
        ),
        (
            "DMD_RXNORMX.csv",
            "dm+d",
            "RxNorm Extension",
            "dmd",
            "rxnormx",
            "DMD.csv",
            "RXNORMX.csv",
            None,
        ),
    )
    mapping_paths = []
    for (
        output_name,
        source_vocabulary,
        target_vocabulary,
        source_prefix,
        target_prefix,
        source_inventory,
        target_inventory,
        remove_characters,
    ) in mapping_definitions:
        report = load_athena_mapping(
            path,
            source_vocabulary=source_vocabulary,
            target_vocabulary=target_vocabulary,
            source_prefix=source_prefix,
            target_prefix=target_prefix,
            source_inventory=source_inventory,
            target_inventory=target_inventory,
            output_path=PATH_MAPPINGS / output_name,
            remove_characters=remove_characters,
            overwrite=True,
        )
        mapping_paths.append(report.output_path)

    vocabulary_paths = tuple(
        PATH_VOCABULARIES / f"{vocabulary}.csv" for vocabulary, *_ in vocabulary_updates
    )
    return (*vocabulary_paths, *mapping_paths)


def update_vocabulary_ICD10(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="ICD10",
        target_column="concept_code",
        keep=["concept_name", "vocabulary_id"],
        filters="""
            vocabulary_id       IN     ('ICD10')
        AND concept_class_id    NOT IN ('ICD10 Chapter', 'ICD10 SubChapter')
        AND concept_name        <>      'Invalid ICD10 Concept, do not use'
        """,
        remove_characters=".",
    )


def update_vocabulary_ICD10CM(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="ICD10CM",
        target_column="concept_code",
        keep=["concept_name", "vocabulary_id"],
        filters="""
            vocabulary_id       IN     ('ICD10CM')
        AND concept_name        <>      'Invalid ICD10 Concept, do not use'
        """,
        remove_characters=".",
    )


def update_vocabulary_SNOMED(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="SNOMED",
        target_column="concept_code",
        keep=["concept_name", "concept_class_id"],
        filters="""
            vocabulary_id       =  'SNOMED'
        AND domain_id           =  'Condition'
        """,
    )


def update_vocabulary_UCUM(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="UCUM",
        target_column="concept_code",
        keep=["concept_name"],
        filters="vocabulary_id = 'UCUM'",
    )


def update_vocabulary_DMD(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="DMD",
        target_column="concept_code",
        keep=["concept_name", "domain_id", "concept_class_id"],
        filters="""
            vocabulary_id       =  'dm+d'
        AND domain_id           IN ('Device', 'Drug')
        AND concept_class_id    <> 'Supplier'
        """,
    )


def update_vocabulary_LOINC(path: str | Path) -> DataFrame:
    return update_vocabulary(
        path=path,
        vocabulary="LOINC",
        target_column="concept_code",
        keep=["concept_name", "domain_id", "concept_class_id"],
        filters="""
            vocabulary_id       =  'LOINC'
        AND concept_class_id    = 'Lab Test'
        """,
    )


def update_vocabulary_BNF() -> DataFrame:
    """Build a historical BNF vocabulary from NHSBSA snapshots and changes."""
    packages: dict[str, list[dict]] = {}

    # Discover active CSV resources from the three NHSBSA CKAN packages
    for kind, dataset in BNF_PACKAGES.items():
        response = requests.get(
            BNF_API, params={"id": dataset}, timeout=60, verify=False
        )
        response.raise_for_status()
        metadata = response.json()
        if not metadata.get("success"):
            raise ValueError(
                f"NHSBSA dataset metadata unavailable: {dataset}"
            ) from None
        resources = _bnf_csv_resources(metadata)
        if not resources:
            raise ValueError(f"No active CSV resources found for {dataset}") from None
        packages[kind] = resources

    # Order snapshots by their published BNF period and avoid hash-confirmed duplicates
    historic_hashes = {item.get("hash") for item in packages["current"]}
    snapshots: list[tuple[tuple[int, int, int], dict]] = []
    for kind in ("historic", "current"):
        for resource in packages[kind]:
            rank = _bnf_resource_month(resource.get("name", ""), kind)
            if rank is None:
                continue
            if (
                kind == "historic"
                and resource.get("hash")
                and resource.get("hash") in historic_hashes
            ):
                continue
            snapshots.append((rank, resource))
    if not snapshots:
        raise ValueError("No dated BNF snapshot resources found") from None
    snapshots.sort(key=lambda item: item[0])

    latest_records: dict[tuple[str, str], tuple[tuple[int, int, int], str, str]] = {}
    current_keys: set[tuple[str, str]] = set()
    latest_current_rank: tuple[int, int, int] | None = None
    for rank, resource in snapshots:
        response = requests.get(resource["url"], timeout=120, verify=False)
        response.raise_for_status()
        frame = pd.read_csv(BytesIO(response.content), dtype="string")
        required = {column for code, name, _ in BNF_LEVELS for column in (code, name)}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"BNF snapshot {resource.get('name')} is missing columns: {sorted(missing)}"
            ) from None

        snapshot_keys: set[tuple[str, str]] = set()
        for code_column, name_column, level in BNF_LEVELS:
            for code, name in frame[[code_column, name_column]].itertuples(
                index=False, name=None
            ):
                if pd.isna(code) or not str(code).strip():
                    continue
                key = (level, str(code))
                snapshot_keys.add(key)
                latest_records[key] = (
                    rank,
                    "" if pd.isna(name) else str(name),
                    f"{rank[0]:04d}-{rank[1]:02d}",
                )
        if resource in packages["current"] and (
            latest_current_rank is None or rank >= latest_current_rank
        ):
            latest_current_rank = rank
            current_keys = snapshot_keys

    # Keep each year's latest latest resource
    changes_by_year: dict[int, tuple[tuple[int, int, int], dict]] = {}
    for resource in packages["changes"]:
        rank = _bnf_resource_month(resource.get("name", ""), "changes")
        if rank is not None and (
            rank[0] not in changes_by_year or rank > changes_by_year[rank[0]][0]
        ):
            changes_by_year[rank[0]] = (rank, resource)

    events: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for _, resource in sorted(changes_by_year.values(), key=lambda item: item[0]):
        response = requests.get(resource["url"], timeout=120, verify=False)
        response.raise_for_status()
        frame = pd.read_csv(BytesIO(response.content), dtype="string")
        required = {
            "YEAR_MONTH_APPLICABLE",
            "CHANGE_TYPE",
            *(column for code, name, _ in BNF_LEVELS for column in (code, name)),
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"BNF change file {resource.get('name')} is missing columns: {sorted(missing)}"
            ) from None
        for row in frame.itertuples(index=False):
            values = row._asdict()
            month = values["YEAR_MONTH_APPLICABLE"]
            change_type = str(values["CHANGE_TYPE"]).strip().upper()
            if pd.isna(month) or change_type not in {"ADD", "CHANGE", "REMOVE"}:
                continue
            for code_column, _, level in BNF_LEVELS:
                code = values[code_column]
                if pd.isna(code) or not str(code).strip():
                    continue
                key = (level, str(code))
                events.setdefault(key, set()).add((str(month), change_type))

    # Keep only the latest row per level/code and annotate evidenced removal status
    output_rows = []
    for key, (_, name, last_seen) in latest_records.items():
        is_current = key in current_keys
        retirement_month = ""
        if not is_current and key in events:
            latest_event_month = max(month for month, _ in events[key])
            latest_event_types = {
                event_type
                for month, event_type in events[key]
                if month == latest_event_month
            }
            if latest_event_types == {"REMOVE"}:
                retirement_month = latest_event_month
        output_rows.append(
            {
                "concept_code": key[1],
                "concept_name": name,
                "code_level": key[0],
                "last_updated_month": last_seen,
                "is_current": is_current,
                "retired_month": retirement_month,
            }
        )

    output = pd.DataFrame(
        output_rows,
        columns=[
            "concept_code",
            "concept_name",
            "code_level",
            "last_updated_month",
            "is_current",
            "retired_month",
        ],
    ).sort_values(["code_level", "concept_code"], ignore_index=True)

    # Save the harmonised vocabulary
    output_path = PATH_VOCABULARIES / "BNF.csv"
    return _save_vocabulary(output, output_path)


@dataclass(frozen=True)
class MappingImportReport:
    output_path: Path
    as_of: date
    source_vocabulary: str
    target_vocabulary: str | None
    source_concepts: int
    inactive_sources: int
    mapped_sources: int
    mapped_rows: int
    unmapped_sources: int
    many_sources: int
    output_rows: int
    maps_to_value: int
    metadata_edges: int
    relationship_metadata_present: bool
    vocabulary_versions: Mapping[str, str]
    input_sha256: Mapping[str, str]
    excluded: Mapping[str, int]
    target_domains: Mapping[str, int]
    filters: str | None
    remove_characters: tuple[str, ...]
    target_concepts: int = 0
    unmapped_targets: int = 0
    source_filters: str | None = None
    target_filters: str | None = None


def load_athena_mapping(
    path: str | Path,
    *,
    source_vocabulary: str,
    target_vocabulary: str | None = None,
    output_path: str | Path,
    source_prefix: str | None = None,
    target_prefix: str | None = None,
    source_inventory: str | Path | None = None,
    target_inventory: str | Path | None = None,
    filters: str | None = None,
    remove_characters: str | list[str] | None = None,
    as_of: date | None = None,
    overwrite: bool = False,
    source_filters: str | None = None,
    target_filters: str | None = None,
) -> MappingImportReport:
    """Export one concept set or a two-vocabulary Maps to crosswalk."""
    if source_prefix is not None and (
        not isinstance(source_prefix, str)
        or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", source_prefix)
    ):
        raise AthenaImportError(
            "source_prefix must be a non-empty vocabulary group identifier."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_vocabulary is not None and source_prefix is None:
        raise AthenaImportError(
            "source_prefix is required for a code-to-code mapping."
            " Check the Athena export tables and requested import options."
        ) from None
    if source_prefix is None:
        source_prefix = "source"
    if not isinstance(source_vocabulary, str) or not source_vocabulary:
        raise AthenaImportError(
            "source_vocabulary must be a non-empty Athena vocabulary ID."
            " Check the Athena export tables and requested import options."
        ) from None
    if (target_vocabulary is None) != (target_prefix is None):
        raise AthenaImportError(
            "target_vocabulary and target_prefix must be supplied together."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_vocabulary is not None and (
        not isinstance(target_vocabulary, str) or not target_vocabulary
    ):
        raise AthenaImportError(
            "target_vocabulary must be a non-empty Athena vocabulary ID."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_vocabulary is None and (
        source_inventory is not None or target_inventory is not None
    ):
        raise AthenaImportError(
            "source_inventory and target_inventory are only used for mapping exports."
            " Check the Athena export tables and requested import options."
        ) from None
    source_inventory_name = target_inventory_name = None
    if target_vocabulary is not None:
        source_inventory_name = _inventory_filename(
            source_inventory, f"{source_vocabulary}.csv", "source_inventory"
        )
        target_inventory_name = _inventory_filename(
            target_inventory, f"{target_vocabulary}.csv", "target_inventory"
        )
        if source_inventory_name.casefold() == target_inventory_name.casefold():
            raise AthenaImportError(
                "Mapping endpoint inventory filenames must be distinct."
                " Check the Athena export tables and requested import options."
            ) from None
    if target_prefix is not None and (
        not isinstance(target_prefix, str)
        or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", target_prefix)
    ):
        raise AthenaImportError(
            "target_prefix must be a non-empty vocabulary group identifier."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_prefix is not None and source_prefix == target_prefix:
        raise AthenaImportError(
            "Source and target prefixes must be distinct."
            " Check the Athena export tables and requested import options."
        ) from None
    if (
        (source_inventory is not None or target_inventory is not None)
        and source_inventory_name is not None
        and target_inventory_name is not None
    ):
        for inventory in (source_inventory_name, target_inventory_name):
            inventory_path = PATH_VOCABULARIES / inventory
            if not inventory_path.is_file():
                raise FileNotFoundError(
                    f"Mapping inventory does not exist: {inventory_path}"
                )
    if type(overwrite) is not bool:
        raise AthenaImportError(
            "overwrite must be a bool."
            " Check the Athena export tables and requested import options."
        ) from None
    if as_of is not None and type(as_of) is not date:
        raise AthenaImportError(
            "as_of must be a date or None."
            " Check the Athena export tables and requested import options."
        ) from None
    effective_date = date.today() if as_of is None else as_of
    if filters is not None and not isinstance(filters, str):
        raise AthenaImportError(
            "filters must be a SQL expression string or None."
            " Check the Athena export tables and requested import options."
        ) from None
    if source_filters is not None and not isinstance(source_filters, str):
        raise AthenaImportError(
            "source_filters must be a SQL expression string or None."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_filters is not None and not isinstance(target_filters, str):
        raise AthenaImportError(
            "target_filters must be a SQL expression string or None."
            " Check the Athena export tables and requested import options."
        ) from None
    if filters is not None and source_filters is not None:
        raise AthenaImportError(
            "Use either filters or source_filters, not both."
            " Check the Athena export tables and requested import options."
        ) from None
    if target_vocabulary is None and target_filters is not None:
        raise AthenaImportError(
            "target_filters requires target_vocabulary and target_prefix."
            " Check the Athena export tables and requested import options."
        ) from None
    effective_source_filters = filters if source_filters is None else source_filters
    if remove_characters is not None and not isinstance(remove_characters, (str, list)):
        raise AthenaImportError(
            "remove_characters must be a string, list or None."
            " Check the Athena export tables and requested import options."
        ) from None
    characters = tuple(remove_characters) if remove_characters is not None else ()
    if any(
        not isinstance(character, str) or len(character) != 1
        for character in characters
    ):
        raise AthenaImportError(
            "remove_characters must contain single-character strings."
            " Check the Athena export tables and requested import options."
        ) from None
    source_path, output = Path(path), Path(output_path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Athena source does not exist: {source_path}"
        ) from None
    if output.suffix.casefold() != ".csv":
        raise AthenaImportError(
            "output_path must have a .csv suffix."
            " Check the Athena export tables and requested import options."
        ) from None
    if output.resolve() == source_path.resolve():
        raise AthenaImportError(
            "Vocabulary output must not replace an Athena input."
            " Check the Athena export tables and requested import options."
        ) from None
    if (
        target_vocabulary is not None
        and output.resolve().parent != PATH_MAPPINGS.resolve()
    ):
        raise AthenaImportError(
            f"Mapping output must be written under {PATH_MAPPINGS}."
            " Mapping paths are registered centrally."
        ) from None
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Vocabulary/mapping output already exists: {output}"
        ) from None
    excluded: Counter[str] = Counter()
    with ExitStack() as stack:
        requested_vocabularies = {source_vocabulary}
        required_tables = {"CONCEPT.csv", "VOCABULARY.csv"}
        if target_vocabulary is not None:
            requested_vocabularies.add(target_vocabulary)
            required_tables.add("CONCEPT_RELATIONSHIP.csv")
        source = _AthenaInput(source_path, stack, required_tables=required_tables)
        if source.archive is None and output.resolve() in {
            (source_path / member).resolve() for member in source.members.values()
        }:
            raise AthenaImportError(
                "Mapping output must not replace an Athena input table."
                " Check the Athena export tables and requested import options."
            ) from None
        versions = {}
        for row in source.records("VOCABULARY.csv"):
            vocabulary = row["vocabulary_id"]
            if vocabulary not in requested_vocabularies:
                continue
            if vocabulary in versions or not row["vocabulary_version"]:
                raise AthenaImportError(
                    f"VOCABULARY.csv: missing/duplicate release for {vocabulary!r}."
                    " Check the Athena export tables and requested import options."
                ) from None
            versions[vocabulary] = row["vocabulary_version"]
        if set(versions) != requested_vocabularies:
            raise AthenaImportError(
                "A requested vocabulary is absent from VOCABULARY.csv."
                " Check the Athena export tables and requested import options."
            ) from None
        checksums = source.checksums()
        sources = _source_concepts(
            source,
            source_vocabulary,
            effective_date,
            effective_source_filters,
            characters,
            excluded,
        )
        active_sources = {
            key: row
            for key, row in sources.items()
            if _active(row, "CONCEPT.csv", effective_date)
        }
        relationships = (
            _relationships(source, active_sources, effective_date, excluded)
            if target_vocabulary is not None
            else {}
        )
        targets: dict[str, dict[str, str]] = {}
        active_targets: dict[str, bool] = {}
        unavailable: dict[str, str] = {}
        if target_vocabulary is not None:
            targets, active_targets, unavailable = _target_concepts(
                source,
                {key[1] for key in relationships},
                target_vocabulary,
                effective_date,
                target_filters,
                excluded,
            )
        edges: dict[str, list[str]] = {}
        seen_edges: set[tuple[str, str]] = set()
        maps_to_value = 0
        for source_id, target_id, relationship in relationships:
            if target_id in unavailable:
                excluded[unavailable[target_id]] += 1
            elif relationship == "Maps to value":
                maps_to_value += 1
            else:
                edge = (source_id, target_id)
                if edge not in seen_edges:
                    edges.setdefault(source_id, []).append(target_id)
                    seen_edges.add(edge)
        metadata_present = target_vocabulary is not None and source.has(
            "CONCEPT_RELATIONSHIP_METADATA.csv"
        )
        metadata: set[tuple[str, str]] = set()
        mapped_edges = {
            (identifier, target)
            for identifier, links in edges.items()
            for target in links
        }
        if metadata_present:
            for row in source.records("CONCEPT_RELATIONSHIP_METADATA.csv"):
                key = (row["concept_id_1"], row["concept_id_2"])
                if row["relationship_id"] == "Maps to" and key in mapped_edges:
                    metadata.add(key)
    domains: Counter[str] = Counter()
    if target_prefix is None:
        columns = list(_CONCEPT_COLUMNS)
    else:
        if target_prefix is None or target_vocabulary is None:
            raise AthenaImportError(
                "target_prefix is required with target_vocabulary."
            ) from None
        columns = [
            f"{source_prefix}_concept_code",
            f"{target_prefix}_concept_code",
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=output.parent,
        prefix=f".{output.stem}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
    registry_temporary: Path | None = None
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            if target_prefix is None:
                for concept in sources.values():
                    writer.writerow(
                        {field: concept[field] for field in _CONCEPT_COLUMNS}
                    )
            else:
                for source_id, target_ids in edges.items():
                    for target_id in target_ids:
                        writer.writerow(
                            {
                                f"{source_prefix}_concept_code": sources[source_id][
                                    "concept_code"
                                ],
                                f"{target_prefix}_concept_code": targets[target_id][
                                    "concept_code"
                                ],
                            }
                        )
                        domains[targets[target_id]["domain_id"]] += 1
        if target_prefix is not None:
            try:
                registry = json.loads(PATH_MAPPING_REGISTRY.read_text(encoding="utf-8"))
            except FileNotFoundError:
                registry = {
                    "version_date": date.today().strftime("%Y%m%d"),
                    "vocabulary_files": {},
                    "mapping_files": {},
                    "mappings": {},
                }
            except json.JSONDecodeError as error:
                raise AthenaImportError(
                    f"{PATH_MAPPING_REGISTRY}: invalid JSON mapping registry."
                ) from error
            registry.setdefault("version_date", date.today().strftime("%Y%m%d"))
            registry.setdefault("vocabulary_files", {})
            mapping_entries = registry.get("mappings")
            if not isinstance(mapping_entries, dict):
                raise AthenaImportError(
                    f"{PATH_MAPPING_REGISTRY}: expected a 'mappings' object."
                ) from None
            vocabulary_files = registry["vocabulary_files"]
            if not isinstance(vocabulary_files, dict):
                raise AthenaImportError(
                    f"{PATH_MAPPING_REGISTRY}: expected a 'vocabulary_files' object."
                ) from None
            mapping_files = registry.setdefault("mapping_files", {})
            if not isinstance(mapping_files, dict):
                raise AthenaImportError(
                    f"{PATH_MAPPING_REGISTRY}: expected a 'mapping_files' object."
                ) from None
            registry_key = output.name
            registry_entry = {
                "vocabularies": [
                    {
                        "vocabulary": source_inventory_name,
                        "prefix": source_prefix,
                    },
                    {
                        "vocabulary": target_inventory_name,
                        "prefix": target_prefix,
                    },
                ]
            }
            if (
                registry_key in mapping_entries
                and mapping_entries[registry_key] != registry_entry
                and not overwrite
            ):
                raise AthenaImportError(
                    f"{PATH_MAPPING_REGISTRY}: conflicting existing entry "
                    f"for {registry_key!r}; use overwrite=True to replace it."
                    " Check the Athena export tables and requested import options."
                ) from None
            mapping_entries[registry_key] = registry_entry
            mapping_files.setdefault(registry_key, False)
            PATH_MAPPING_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=PATH_MAPPING_REGISTRY.parent,
                prefix=f".{PATH_MAPPING_REGISTRY.stem}.",
                suffix=".tmp",
                delete=False,
            ) as registry_stream:
                registry_temporary = Path(registry_stream.name)
                json.dump(registry, registry_stream, indent=2)
                registry_stream.write("\n")
        if maps_to_value:
            warnings.warn(
                f"{maps_to_value} active Maps to value links are not represented in "
                "this concept-code mapping; clinical value mapping requires separate handling.",
                UserWarning,
                stacklevel=2,
            )
        if overwrite:
            temporary.replace(output)
        else:
            # Hard-link publication is atomic and never replaces an existing path.
            os.link(temporary, output)
        if registry_temporary is not None:
            registry_temporary.replace(PATH_MAPPING_REGISTRY)
    finally:
        temporary.unlink(missing_ok=True)
        if registry_temporary is not None:
            registry_temporary.unlink(missing_ok=True)
    mapped_rows = len(mapped_edges)
    unmapped = len(sources) - len(edges)
    linked_targets = {target_id for _, target_id in mapped_edges}
    return MappingImportReport(
        output_path=output,
        as_of=effective_date,
        source_vocabulary=source_vocabulary,
        target_vocabulary=target_vocabulary,
        source_concepts=len(sources),
        inactive_sources=len(sources) - len(active_sources),
        mapped_sources=len(edges),
        mapped_rows=mapped_rows,
        unmapped_sources=unmapped,
        many_sources=sum(len(links) > 1 for links in edges.values()),
        output_rows=mapped_rows if target_vocabulary is not None else len(sources),
        maps_to_value=maps_to_value,
        metadata_edges=len(metadata),
        relationship_metadata_present=metadata_present,
        vocabulary_versions=MappingProxyType(versions),
        input_sha256=MappingProxyType(checksums),
        excluded=MappingProxyType(dict(excluded)),
        target_domains=MappingProxyType(dict(domains)),
        filters=filters,
        remove_characters=characters,
        target_concepts=len(targets),
        unmapped_targets=len(targets) - len(linked_targets),
        source_filters=effective_source_filters,
        target_filters=target_filters,
    )
