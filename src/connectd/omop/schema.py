import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType
from typing import TypeVar

import pandas as pd

from connectd.exceptions import OMOPSchemaError
from connectd.omop.helpers import _cdm_to_pandas_dtype, _column_name, _column_reference

SUPPORTED_VERSIONS = ("5.5",)
T = TypeVar("T")


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str


@dataclass(frozen=True)
class Column:
    name: str
    cdm_type: str
    max_length: int | None
    required: bool
    primary_key: bool
    foreign_key: ForeignKey | None
    concept_domains: tuple[str, ...]
    concept_classes: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    schema: str
    required: bool
    columns: tuple[Column, ...]

    ### Properties ###

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    ### Public ###

    def get_column(self, name: str) -> Column:
        normalised = _column_name(name, self.name)
        for column in self.columns:
            if column.name == normalised:
                return column
        raise OMOPSchemaError(
            f"Unknown OMOP column {name!r} in table {self.name!r}. "
            f"Available columns: {', '.join(self.column_names)}"
            " Check the supported CDM version and table/column specification."
        ) from None


def _expect(value: object, expected: type[T], context: str) -> T:
    if not isinstance(value, expected) or type(value) is not expected:
        raise OMOPSchemaError(
            f"Invalid bundled OMOP schema value at {context}: "
            f"expected {expected.__name__}, got {type(value).__name__}"
            " Check the supported CDM version and table/column specification."
        ) from None
    return value


def _restrictions(value: object, context: str) -> tuple[str, ...]:
    return tuple(_expect(item, str, context) for item in _expect(value, list, context))


def _load_column(value: object) -> Column:
    data = _expect(value, dict, "column")
    name = _expect(data["name"], str, "column.name")
    max_length = data["max_length"]
    if max_length is not None:
        max_length = _expect(max_length, int, f"{name}.max_length")
        if max_length <= 0:
            raise OMOPSchemaError(
                f"Invalid bundled OMOP schema length on {name!r}"
                " Check the supported CDM version and table/column specification."
            ) from None
    foreign_key = None
    if data["foreign_key"] is not None:
        target = _expect(data["foreign_key"], dict, f"{name}.foreign_key")
        foreign_key = ForeignKey(
            table=_expect(target["table"], str, f"{name}.foreign_key.table"),
            column=_expect(target["column"], str, f"{name}.foreign_key.column"),
        )
    return Column(
        name=name,
        cdm_type=_expect(data["cdm_type"], str, f"{name}.cdm_type"),
        max_length=max_length,
        required=_expect(data["required"], bool, f"{name}.required"),
        primary_key=_expect(data["primary_key"], bool, f"{name}.primary_key"),
        foreign_key=foreign_key,
        concept_domains=_restrictions(
            data["concept_domains"], f"{name}.concept_domains"
        ),
        concept_classes=_restrictions(
            data["concept_classes"], f"{name}.concept_classes"
        ),
    )


def _load_table(name: str, value: object) -> Table:
    data = _expect(value, dict, name)
    columns = tuple(
        _load_column(column)
        for column in _expect(data["columns"], list, f"{name}.columns")
    )
    if not columns or len({column.name for column in columns}) != len(columns):
        raise OMOPSchemaError(
            f"Empty or duplicate column definitions in OMOP table {name!r}"
            " Check the supported CDM version and table/column specification."
        ) from None
    return Table(
        name=name,
        schema=_expect(data["schema"], str, f"{name}.schema"),
        required=_expect(data["required"], bool, f"{name}.required"),
        columns=columns,
    )


class Schema:
    """Read-only CDM definitions and factories for unfinished target tables."""

    def __init__(self, version: str = "5.5") -> None:
        if version not in SUPPORTED_VERSIONS:
            raise OMOPSchemaError(
                f"Unsupported OMOP CDM version {version!r}. "
                f"Supported versions: {', '.join(SUPPORTED_VERSIONS)}"
                " Check the supported CDM version and table/column specification."
            ) from None
        resource = files("connectd.omop").joinpath("schemas", f"{version}.json")
        try:
            data = _expect(
                json.loads(resource.read_text(encoding="utf-8")), dict, "root"
            )
            if data["cdm_version"] != version:
                raise OMOPSchemaError(
                    f"Bundled OMOP schema version {data['cdm_version']!r} "
                    f"does not match requested version {version!r}"
                    " Check the supported CDM version and table/column specification."
                ) from None
            tables = {
                _expect(name, str, "table.name"): _load_table(name, table)
                for name, table in _expect(data["tables"], dict, "tables").items()
            }
            if not tables:
                raise OMOPSchemaError(
                    "Bundled OMOP schema contains no tables"
                    " Check the supported CDM version and table/column specification."
                ) from None
            provenance = {
                _expect(key, str, "provenance.key"): _expect(
                    value, str, "provenance.value"
                )
                for key, value in _expect(
                    data["provenance"], dict, "provenance"
                ).items()
            }
        except (json.JSONDecodeError, KeyError) as error:
            raise OMOPSchemaError(
                f"Invalid bundled OMOP schema for CDM {version}: {error}"
                " Check the supported CDM version and table/column specification."
            ) from error

        self._version = version
        self._tables = MappingProxyType(tables)
        self._provenance = MappingProxyType(provenance)

    ### Properties ###

    @property
    def version(self) -> str:
        return self._version

    @property
    def tables(self) -> Mapping[str, Table]:
        return self._tables

    @property
    def provenance(self) -> Mapping[str, str]:
        return self._provenance

    ### Public ###

    def get_table(self, name: str) -> Table:
        try:
            return self._tables[name.strip().casefold()]
        except KeyError as error:
            raise OMOPSchemaError(
                f"Unknown OMOP table {name!r} for CDM {self.version}. "
                f"Available tables: {', '.join(self._tables)}"
                " Check the supported CDM version and table/column specification."
            ) from error

    def get_column(self, table: str, column: str | None = None) -> Column:
        if column is None:
            table, column = _column_reference(table)
        return self.get_table(table).get_column(column)

    def create_empty_table(self, table: str) -> pd.DataFrame:
        definition = self.get_table(table)
        return pd.DataFrame(
            {
                column.name: pd.Series(dtype=_cdm_to_pandas_dtype(column.cdm_type))
                for column in definition.columns
            }
        )

    def create_empty_tables(self) -> dict[str, pd.DataFrame]:
        return {name: self.create_empty_table(name) for name in self._tables}
