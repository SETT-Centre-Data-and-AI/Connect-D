import hashlib
import json
import re
from dataclasses import FrozenInstanceError
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest

from connectd.config import PATH_SYNTHETIC
from connectd.dataset import ConnectDDatasetItem, Dataset
from connectd.exceptions import (
    DatasetNotValidatedError,
    OMOPSchemaError,
    TransformationInstructionError,
    TransformationStateError,
)
from connectd.omop import Builder, Schema
from connectd.omop import builder as builder_module
from connectd.omop import schema as schema_module
from connectd.omop.helpers import _cdm_to_pandas_dtype
from tools.generate_omop_schema import (
    COMMIT,
    SOURCE_HASHES,
    _boolean,
    create_snapshot,
    read_source,
)

PATH_SCHEMA = (
    Path(__file__).parents[1] / "src" / "connectd" / "omop" / "schemas" / "5.5.json"
)


def test_schema_snapshot_matches_verified_derivation() -> None:
    assert hashlib.sha256(PATH_SCHEMA.read_bytes()).hexdigest() == (
        "52a23ca595dc944b4718b5b781104fb6d87fd25a1e2f0a44259e4e572d27d3e7"
    )


def test_schema_snapshot_provenance_and_coverage() -> None:
    snapshot = json.loads(PATH_SCHEMA.read_text(encoding="utf-8"))

    assert snapshot["cdm_version"] == "5.5"
    assert snapshot["provenance"]["release"] == "v5.5.0"
    assert snapshot["provenance"]["commit"] == COMMIT
    assert snapshot["provenance"]["table_sha256"] == SOURCE_HASHES["Table"]
    assert snapshot["provenance"]["field_sha256"] == SOURCE_HASHES["Field"]
    for kind in ("table", "field"):
        assert f"/{COMMIT}/" in snapshot["provenance"][f"{kind}_specification"]
    assert len(snapshot["tables"]) == 42
    assert sum(len(table["columns"]) for table in snapshot["tables"].values()) == 456
    assert {table["schema"] for table in snapshot["tables"].values()} == {
        "CDM",
        "VOCAB",
        "RESULTS",
    }


def test_schema_snapshot_constraints_and_foreign_keys() -> None:
    snapshot = json.loads(PATH_SCHEMA.read_text(encoding="utf-8"))
    tables = snapshot["tables"]
    names = {
        (name, column["name"])
        for name, table in tables.items()
        for column in table["columns"]
    }

    for name, table in tables.items():
        assert isinstance(table["required"], bool)
        assert table["columns"]
        assert len({column["name"] for column in table["columns"]}) == len(
            table["columns"]
        )
        for column in table["columns"]:
            assert isinstance(column["required"], bool)
            assert isinstance(column["primary_key"], bool)
            length = re.fullmatch(
                r"varchar\((\d+)\)", column["cdm_type"], flags=re.IGNORECASE
            )
            assert column["max_length"] == (int(length.group(1)) if length else None)
            assert all(isinstance(value, str) for value in column["concept_domains"])
            assert all(isinstance(value, str) for value in column["concept_classes"])
            if column["foreign_key"] is not None:
                target = column["foreign_key"]
                assert (target["table"], target["column"]) in names, name

    person_columns = {column["name"]: column for column in tables["person"]["columns"]}
    assert person_columns["person_id"]["required"]
    assert person_columns["person_id"]["primary_key"]
    assert person_columns["person_source_value"]["max_length"] == 50
    assert person_columns["gender_concept_id"]["concept_domains"] == ["Gender"]
    assert person_columns["gender_concept_id"]["foreign_key"] == {
        "table": "concept",
        "column": "concept_id",
    }


@pytest.mark.parametrize(
    ("table", "field", "cdm_type"),
    [
        ("specimen", "visit_occurrence_id", "integer"),
        ("specimen", "visit_detail_id", "integer"),
        ("observation", "value_as_date", "date"),
        ("observation", "unit_source_concept_id", "integer"),
        ("observation", "value_as_source_concept_id", "integer"),
        ("measurement", "value_as_source_concept_id", "integer"),
        ("cdm_source", "cdm_release_identifier", "varchar(255)"),
        ("pack_content", "pack_concept_id", "integer"),
        ("concept_metadata", "concept_category", "varchar(20)"),
        ("concept_relationship_metadata", "mapping_source", "varchar(50)"),
    ],
)
def test_schema_snapshot_contains_cdm_55_additions(
    table: str, field: str, cdm_type: str
) -> None:
    snapshot = json.loads(PATH_SCHEMA.read_text(encoding="utf-8"))
    columns = {
        column["name"]: column for column in snapshot["tables"][table]["columns"]
    }

    assert columns[field]["cdm_type"] == cdm_type


def test_schema_generation_preserves_order_and_source_metadata() -> None:
    table_rows = [
        {"cdmTableName": "example", "schema": "CDM", "isRequired": "TRUE"},
    ]
    field_rows = [
        {
            "cdmTableName": "example",
            "cdmFieldName": name,
            "cdmDatatype": cdm_type,
            "isRequired": "false",
            "isPrimaryKey": "true",
            "isForeignKey": "true",
            "fkTableName": "EXAMPLE",
            "fkFieldName": "ID",
            "fkDomain": "Procedure, Regimen",
            "fkClass": "NA",
        }
        for name, cdm_type in (("id", "Integer"), ("source_value", "varchar(MAX)"))
    ]

    snapshot = create_snapshot(table_rows, field_rows)
    columns = snapshot["tables"]["example"]["columns"]

    assert snapshot == create_snapshot(table_rows, field_rows)
    assert [column["name"] for column in columns] == ["id", "source_value"]
    assert columns[0]["cdm_type"] == "Integer"
    assert columns[0]["required"] is False
    assert columns[0]["primary_key"] is True
    assert columns[0]["concept_domains"] == ["Procedure", "Regimen"]
    assert columns[0]["concept_classes"] == []
    assert columns[1]["cdm_type"] == "varchar(MAX)"
    assert columns[1]["max_length"] is None


def test_schema_generation_rejects_unpinned_source(tmp_path: Path) -> None:
    source = tmp_path / "tables.csv"
    source.write_text("cdmTableName\nexample\n", encoding="utf-8")
    actual = hashlib.sha256(source.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match=f"got {actual}"):
        read_source(source, "Table")


def test_schema_generation_rejects_invalid_boolean() -> None:
    with pytest.raises(ValueError, match="Invalid specification Boolean"):
        _boolean("unknown")


def test_schema_lookups_preserve_all_snapshot_metadata() -> None:
    snapshot = json.loads(PATH_SCHEMA.read_text(encoding="utf-8"))
    schema = Schema("5.5")

    assert schema.version == "5.5"
    assert dict(schema.provenance) == snapshot["provenance"]
    assert list(schema.tables) == list(snapshot["tables"])
    for name, source in snapshot["tables"].items():
        table = schema.get_table(name)
        assert table.name == name
        assert table.schema == source["schema"]
        assert table.required == source["required"]
        assert table.column_names == tuple(
            column["name"] for column in source["columns"]
        )
        for expected in source["columns"]:
            column = schema.get_column(name, expected["name"])
            assert column.cdm_type == expected["cdm_type"]
            assert column.max_length == expected["max_length"]
            assert column.required == expected["required"]
            assert column.primary_key == expected["primary_key"]
            assert column.concept_domains == tuple(expected["concept_domains"])
            assert column.concept_classes == tuple(expected["concept_classes"])
            target = expected["foreign_key"]
            if target is None:
                assert column.foreign_key is None
            else:
                assert column.foreign_key is not None
                assert column.foreign_key.table == target["table"]
                assert column.foreign_key.column == target["column"]


def test_schema_lookups_accept_uppercase_and_surrounding_whitespace() -> None:
    schema = Schema()

    assert schema.get_table(" PERSON ") is schema.get_table("person")
    assert schema.get_column("PERSON", " PERSON_ID ") is schema.get_column(
        "person", "person_id"
    )


@pytest.mark.parametrize("version", ["5.4", "v5.5.0", "", "6.0"])
def test_schema_rejects_unsupported_versions(version: str) -> None:
    with pytest.raises(OMOPSchemaError, match="Supported versions: 5.5"):
        Schema(version)


def test_schema_reports_unknown_tables_and_columns() -> None:
    schema = Schema()

    with pytest.raises(
        OMOPSchemaError, match="Unknown OMOP table.*Available tables: person"
    ):
        schema.get_table("unknown")
    with pytest.raises(
        OMOPSchemaError, match="Unknown OMOP column.*Available columns: person_id"
    ):
        schema.get_column("person", "unknown")
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP table"):
        schema.create_empty_table("unknown")


def test_schema_metadata_is_read_only() -> None:
    schema = Schema()
    person = schema.get_table("person")

    with pytest.raises(FrozenInstanceError):
        person.name = "changed"
    with pytest.raises(FrozenInstanceError):
        person.get_column("person_id").required = False
    with pytest.raises(TypeError):
        dict.update(schema.tables, {"changed": person})
    with pytest.raises(TypeError):
        dict.update(schema.provenance, {"release": "changed"})


@pytest.mark.parametrize(
    ("cdm_type", "expected"),
    [
        ("integer", "Int64"),
        (" Integer ", "Int64"),
        ("float", "Float64"),
        ("date", "datetime64[ns]"),
        ("datetime", "datetime64[ns]"),
        ("varchar(1)", "string"),
        ("varchar(50)", "string"),
        ("varchar(MAX)", "string"),
    ],
)
def test_cdm_to_pandas_dtype(cdm_type: str, expected: str) -> None:
    assert _cdm_to_pandas_dtype(cdm_type) == expected


@pytest.mark.parametrize("cdm_type", ["boolean", "varchar", "varchar(0)", "text", ""])
def test_cdm_to_pandas_dtype_rejects_unsupported_types(cdm_type: str) -> None:
    with pytest.raises(OMOPSchemaError, match="Unsupported OMOP CDM datatype"):
        _cdm_to_pandas_dtype(cdm_type)


def test_schema_creates_every_empty_table_with_ordered_dtypes() -> None:
    schema = Schema()
    tables = schema.create_empty_tables()

    assert list(tables) == list(schema.tables)
    for name, frame in tables.items():
        definition = schema.get_table(name)
        assert frame.shape == (0, len(definition.columns))
        assert tuple(frame.columns) == definition.column_names
        assert [str(dtype) for dtype in frame.dtypes] == [
            _cdm_to_pandas_dtype(column.cdm_type) for column in definition.columns
        ]


def test_empty_tables_support_missing_values_without_relaxing_required_fields() -> None:
    schema = Schema()
    person = schema.create_empty_table("person")
    measurement = schema.create_empty_table("measurement")

    person.loc[0, "person_id"] = pd.NA
    person.loc[0, "person_source_value"] = pd.NA
    person.loc[0, "birth_datetime"] = pd.NaT
    measurement.loc[0, "value_as_number"] = pd.NA

    assert str(person["person_id"].dtype) == "Int64"
    assert str(person["person_source_value"].dtype) == "string"
    assert str(person["birth_datetime"].dtype) == "datetime64[ns]"
    assert str(measurement["value_as_number"].dtype) == "Float64"
    assert person["person_id"].isna().all()
    assert schema.get_column("person", "person_id").required


def test_empty_table_factories_return_independent_dataframes() -> None:
    schema = Schema()
    first = schema.create_empty_tables()
    second = schema.create_empty_tables()
    single = schema.create_empty_table("person")

    first["person"].loc[0, "person_id"] = 1

    assert second["person"].empty
    assert single.empty
    assert first["observation"].empty
    assert second["person"] is not first["person"]
    assert schema.get_table("person").column_names == tuple(single.columns)


def test_schema_loads_resources_outside_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    schema = Schema()

    assert len(schema.tables) == 42
    assert schema.get_column("person", "person_source_value").max_length == 50


def test_schema_reports_missing_resource(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(schema_module, "files", lambda package: PATH_SCHEMA.parent)

    with pytest.raises(FileNotFoundError):
        Schema()


@pytest.mark.parametrize(
    "problem", ["version", "missing_field", "invalid_type", "json"]
)
def test_schema_reports_invalid_bundled_metadata(
    problem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = json.loads(PATH_SCHEMA.read_text(encoding="utf-8"))
    if problem == "version":
        snapshot["cdm_version"] = "5.4"
    elif problem == "missing_field":
        del snapshot["tables"]["person"]["columns"][0]["required"]
    elif problem == "invalid_type":
        snapshot["tables"]["person"]["columns"][0]["required"] = "true"
    target = tmp_path / "schemas"
    target.mkdir()
    (target / "5.5.json").write_text(
        "not JSON" if problem == "json" else json.dumps(snapshot), encoding="utf-8"
    )
    monkeypatch.setattr(schema_module, "files", lambda package: tmp_path)

    with pytest.raises(OMOPSchemaError, match="(?i)bundled OMOP schema"):
        Schema()


def test_omop_package_resource_matches_verified_snapshot() -> None:
    resource = files("connectd.omop").joinpath("schemas", "5.5.json")

    assert resource.read_bytes() == PATH_SCHEMA.read_bytes()


@pytest.fixture(scope="module", params=[True, False], ids=["dataframe", "path"])
def validated_source(request: pytest.FixtureRequest) -> Dataset:
    dataset = Dataset.create_from(PATH_SYNTHETIC, import_data=request.param)
    assert dataset.validate(feedback=False)
    return dataset


def _person_batch(schema: Schema, identifiers: list[int]) -> pd.DataFrame:
    frame = schema.create_empty_table("person").reindex(range(len(identifiers)))
    frame["person_id"] = pd.Series(identifiers, dtype="Int64")
    return frame


def test_builder_requires_whole_dataset_validation() -> None:
    dataset = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    for item in dataset:
        item.validated = True

    with pytest.raises(DatasetNotValidatedError, match="whole-dataset validation"):
        Builder(dataset)


def test_builder_rejects_non_connectd_dataset() -> None:
    with pytest.raises(TransformationInstructionError, match="Connect-D Dataset"):
        Builder(pd.DataFrame())


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5, None])
def test_builder_rejects_invalid_chunk_size(chunk_size: object) -> None:
    with pytest.raises(TransformationInstructionError, match="positive integer"):
        Builder(Dataset(), chunk_size=chunk_size)


def test_builder_construction_keeps_sources_lazy(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_iteration(*args: object, **kwargs: object) -> None:
        pytest.fail("Builder construction must not iterate or import source data")

    monkeypatch.setattr(
        ConnectDDatasetItem, "iterate_data_chunks", unexpected_iteration
    )
    monkeypatch.setattr(ConnectDDatasetItem, "import_data", unexpected_iteration)
    schema = Schema()
    builder = Builder(validated_source, schema)

    assert builder.dataset is validated_source
    assert builder.schema is schema
    assert len(builder.tables) == 42
    assert all(table.data.empty for table in builder.tables.values())


def test_builder_instances_have_independent_batches_and_targets(
    validated_source: Dataset,
) -> None:
    schema = Schema()
    first, second = Builder(validated_source, schema), Builder(validated_source, schema)
    first.add_batch("PERSON", _person_batch(schema, [1]))
    second.add_batch("person", _person_batch(schema, [2]))

    assert len(first.person.data) == 1
    assert len(second.person.data) == 1
    assert first.assemble_tables()["person"]["person_id"].tolist() == [1]
    assert second.assemble_tables()["person"]["person_id"].tolist() == [2]
    snapshot = first.person.data
    snapshot.loc[0, "person_id"] = 10
    assert first.person.person_id.data.tolist() == [1]
    assert second.person.person_id.data.tolist() == [2]


def test_builder_source_iteration_preserves_chunks_and_source_state(
    validated_source: Dataset,
) -> None:
    builder = Builder(validated_source, chunk_size=7)
    item = validated_source["demographics"]
    original_data = item.data
    original = (
        original_data.copy(deep=True)
        if isinstance(original_data, pd.DataFrame)
        else original_data.read_bytes()
    )
    state = (item.validated, item._dtypes_applied, validated_source.validated)
    expected = list(item.iterate_data_chunks(chunk_size=7, apply_dtypes=False))
    actual = list(builder.iterate_source_chunks(" DEMOGRAPHICS "))

    assert len(actual) == len(expected)
    for chunk, source_chunk in zip(actual, expected, strict=True):
        assert chunk[1:] == source_chunk[1:]
        pd.testing.assert_frame_equal(chunk.df, source_chunk.df)
        assert chunk.df is not source_chunk.df
        chunk.df.iloc[0, 0] = "changed"
    assert item.data is original_data
    if isinstance(original, pd.DataFrame):
        pd.testing.assert_frame_equal(item.data, original)
    else:
        assert item.data.read_bytes() == original
    assert (item.validated, item._dtypes_applied, validated_source.validated) == state


def test_builder_source_iteration_does_not_apply_deferred_dtypes(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = validated_source["demographics"]
    monkeypatch.setattr(item, "_dtypes_applied", False)

    def unexpected_dtype_application(*args: object, **kwargs: object) -> None:
        pytest.fail("Builder iteration must not change source dtypes")

    monkeypatch.setattr(
        ConnectDDatasetItem, "apply_dictionary", unexpected_dtype_application
    )
    builder = Builder(validated_source)
    assert (
        sum(len(chunk.df) for chunk in builder.iterate_source_chunks("demographics"))
        == 20
    )
    assert item._dtypes_applied is False


def test_builder_reports_unknown_source_table(validated_source: Dataset) -> None:
    builder = Builder(validated_source)
    with pytest.raises(
        TransformationInstructionError,
        match="Unknown Connect-D source table.*Available tables",
    ):
        list(builder.iterate_source_chunks("unknown"))


def test_builder_rechecks_validation_before_work(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(validated_source)
    batch = _person_batch(builder.schema, [1])
    builder.add_batch("person", batch)
    monkeypatch.setattr(validated_source, "_connectd_validation_complete", False)

    with pytest.raises(DatasetNotValidatedError):
        list(builder.iterate_source_chunks("demographics"))
    with pytest.raises(DatasetNotValidatedError):
        builder.add_batch("person", batch)
    with pytest.raises(DatasetNotValidatedError):
        builder.assemble_tables()
    with pytest.raises(DatasetNotValidatedError):
        builder.build()
    with pytest.raises(DatasetNotValidatedError):
        _ = builder.person.data


def test_builder_rechecks_validation_between_source_chunks(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(validated_source, chunk_size=1)
    chunks = builder.iterate_source_chunks("demographics")
    next(chunks)
    monkeypatch.setattr(validated_source, "_connectd_validation_complete", False)

    with pytest.raises(DatasetNotValidatedError):
        next(chunks)


def test_builder_concatenates_once_per_table_and_preserves_input_order(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(validated_source)
    batch = _person_batch(builder.schema, [3, 1])
    builder.add_batch("person", batch)
    builder.add_batch("person", _person_batch(builder.schema, [2]))
    location = builder.schema.create_empty_table("location").reindex([0])
    location["location_id"] = pd.Series([1], dtype="Int64")
    builder.add_batch("location", location)
    batch.loc[0, "person_id"] = 999
    concatenated: list[int] = []
    original_concat = pd.concat

    def record_concat(frames: list[pd.DataFrame], **kwargs: object) -> pd.DataFrame:
        concatenated.append(len(frames))
        return original_concat(frames, **kwargs)

    monkeypatch.setattr(builder_module.pd, "concat", record_concat)
    assembled = builder.assemble_tables()

    assert concatenated == [2, 1]
    assert assembled["person"]["person_id"].tolist() == [3, 1, 2]
    assert assembled["person"].index.tolist() == [0, 1, 2]
    assert list(assembled["person"].dtypes) == list(
        builder.schema.create_empty_table("person").dtypes
    )
    assert assembled["observation"].empty
    pd.testing.assert_frame_equal(
        builder.assemble_tables()["person"], assembled["person"]
    )
    assert concatenated == [2, 1]
    with pytest.raises(TransformationStateError, match="already been assembled"):
        builder.add_batch("person", batch)


def test_builder_empty_assembly_does_not_concatenate(
    validated_source: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(validated_source)
    builder.add_batch("person", builder.schema.create_empty_table("person"))

    def unexpected_concat(*args: object, **kwargs: object) -> None:
        pytest.fail("Empty assembly must not concatenate")

    monkeypatch.setattr(builder_module.pd, "concat", unexpected_concat)
    assert all(frame.empty for frame in builder.assemble_tables().values())
    with pytest.raises(NotImplementedError, match="recipes are not implemented"):
        builder.build()


@pytest.mark.parametrize("problem", ["missing", "extra", "reordered", "dtype"])
def test_builder_rejects_malformed_batches(
    validated_source: Dataset, problem: str
) -> None:
    builder = Builder(validated_source)
    batch = _person_batch(builder.schema, [1])
    if problem == "missing":
        batch = batch.drop(columns=["person_id"])
    elif problem == "extra":
        batch["extra"] = 1
    elif problem == "reordered":
        batch = batch[batch.columns[::-1]]
    else:
        batch["person_id"] = pd.Series([1.5], dtype="float64")

    if problem == "dtype":
        builder.add_batch("person", batch)
        assert builder.person.person_id.data.tolist() == [1.5]
        assert builder.person.person_id.issues
    else:
        with pytest.raises(TransformationInstructionError, match="schema columns"):
            builder.add_batch("person", batch)
        assert builder.assemble_tables()["person"].empty


def test_builder_reports_unknown_target_table(validated_source: Dataset) -> None:
    builder = Builder(validated_source)
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP table"):
        builder.add_batch("unknown", pd.DataFrame())
