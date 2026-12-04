"""Derive the bundled schema from checksum-verified OHDSI CDM 5.5.0 CSVs."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict

CDM_VERSION = "5.5"
RELEASE = "v5.5.0"
COMMIT = "ba3dc1b651cc243279052bca3d051485c3ec1136"
SOURCE_ROOT = (
    f"https://raw.githubusercontent.com/OHDSI/CommonDataModel/{COMMIT}/inst/csv"
)
SOURCE_HASHES = {
    "Table": "42553b33bd7ec7085b0bc8df029fc6fd83aaa12650686bb259c4d492a10eb95d",
    "Field": "7089ca523c13a29ec42ae55d4ef857a67bde0718a777c221858fad029b939994",
}


class ForeignKey(TypedDict):
    table: str
    column: str


class Column(TypedDict):
    name: str
    cdm_type: str
    max_length: int | None
    required: bool
    primary_key: bool
    foreign_key: ForeignKey | None
    concept_domains: list[str]
    concept_classes: list[str]


class Table(TypedDict):
    schema: str
    required: bool
    columns: list[Column]


class Snapshot(TypedDict):
    cdm_version: str
    provenance: dict[str, str]
    tables: dict[str, Table]


def read_source(path: Path, kind: str) -> list[dict[str, str]]:
    expected = SOURCE_HASHES[kind]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path} does not match the pinned {RELEASE} {kind} specification: "
            f"expected SHA256 {expected}, got {actual}"
        )
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _boolean(value: str) -> bool:
    normalised = value.strip().casefold()
    if normalised not in {"true", "false"}:
        raise ValueError(f"Invalid specification Boolean: {value!r}")
    return normalised == "true"


def _restrictions(value: str) -> list[str]:
    return [] if value == "NA" else [part.strip() for part in value.split(",")]


def create_snapshot(
    table_rows: list[dict[str, str]],
    field_rows: list[dict[str, str]],
) -> Snapshot:
    tables: dict[str, Table] = {}
    for row in table_rows:
        name = row["cdmTableName"].lower()
        if name in tables:
            raise ValueError(f"Duplicate table in specification: {name}")
        tables[name] = {
            "schema": row["schema"],
            "required": _boolean(row["isRequired"]),
            "columns": [],
        }

    seen_fields: set[tuple[str, str]] = set()
    for row in field_rows:
        table_name = row["cdmTableName"].lower()
        column_name = row["cdmFieldName"].lower()
        if table_name not in tables:
            raise ValueError(f"Unknown table in field specification: {table_name}")
        signature = (table_name, column_name)
        if signature in seen_fields:
            raise ValueError(f"Duplicate field in specification: {signature}")
        seen_fields.add(signature)

        cdm_type = row["cdmDatatype"]
        length = re.fullmatch(r"varchar\((\d+)\)", cdm_type, flags=re.IGNORECASE)
        foreign_key: ForeignKey | None = None
        if _boolean(row["isForeignKey"]):
            foreign_key = {
                "table": row["fkTableName"].lower(),
                "column": row["fkFieldName"].lower(),
            }
        tables[table_name]["columns"].append(
            {
                "name": column_name,
                "cdm_type": cdm_type,
                "max_length": int(length.group(1)) if length else None,
                "required": _boolean(row["isRequired"]),
                "primary_key": _boolean(row["isPrimaryKey"]),
                "foreign_key": foreign_key,
                "concept_domains": _restrictions(row["fkDomain"]),
                "concept_classes": _restrictions(row["fkClass"]),
            }
        )

    for table_name, table in tables.items():
        if not table["columns"]:
            raise ValueError(f"No fields in specification for table: {table_name}")
        for column in table["columns"]:
            target = column["foreign_key"]
            if target and (target["table"], target["column"]) not in seen_fields:
                raise ValueError(
                    f"Unresolved foreign key on {table_name}.{column['name']}: {target}"
                )

    return {
        "cdm_version": CDM_VERSION,
        "provenance": {
            "repository": "https://github.com/OHDSI/CommonDataModel",
            "release": RELEASE,
            "commit": COMMIT,
            "table_specification": f"{SOURCE_ROOT}/OMOP_CDMv5.5_Table_Level.csv",
            "table_sha256": SOURCE_HASHES["Table"],
            "field_specification": f"{SOURCE_ROOT}/OMOP_CDMv5.5_Field_Level.csv",
            "field_sha256": SOURCE_HASHES["Field"],
        },
        "tables": tables,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, help="Pinned table-level CSV")
    parser.add_argument("fields", type=Path, help="Pinned field-level CSV")
    parser.add_argument("output", type=Path, help="Destination JSON snapshot")
    args = parser.parse_args()
    if args.output.resolve() in {args.tables.resolve(), args.fields.resolve()}:
        parser.error("output must not overwrite either source specification")

    snapshot = create_snapshot(
        read_source(args.tables, "Table"),
        read_source(args.fields, "Field"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    table_count = len(snapshot["tables"])
    field_count = sum(len(table["columns"]) for table in snapshot["tables"].values())
    print(f"Wrote CDM {CDM_VERSION}: {table_count} tables, {field_count} fields")


if __name__ == "__main__":
    main()
