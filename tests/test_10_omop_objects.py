from dataclasses import replace

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

from connectd import config
from connectd.config import PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import (
    OMOPSchemaError,
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
)
from connectd.omop import Builder, OMOPColumn, OMOPTable
from connectd.omop.rowset import Rowset
from connectd.omop.terminology import VocabularyResolver


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    for item in source:
        item.validated = True
    source._connectd_validation_complete = True
    assert source.validated
    return source


@pytest.fixture
def resolver(tmp_path, monkeypatch) -> VocabularyResolver:
    vocabulary_dir = tmp_path / "vocabularies"
    mapping_dir = vocabulary_dir / "mappings"
    mapping_dir.mkdir(parents=True)
    registry = vocabulary_dir / "mappings.json"
    registry.write_text(
        """{
  "mappings": {
    "NHS_RACE.csv": {
      "source": {"vocabulary": "NHS.csv", "prefix": "nhs"},
      "target": {"vocabulary": "Race.csv", "prefix": "race"}
    }
  }
}""",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "concept_code": ["L", "G"],
            "concept_name": ["Native L", "Native G"],
            "concept_id": [700365, 700391],
            "vocabulary_id": ["NHS", "NHS"],
            "domain_id": ["Race", "Race"],
            "standard_concept": ["", ""],
            "valid_start_date": ["", ""],
            "valid_end_date": ["", ""],
            "invalid_reason": ["", ""],
        }
    ).to_csv(vocabulary_dir / "NHS.csv", index=False)
    pd.DataFrame(
        {
            "concept_code": ["X", "Y"],
            "concept_name": ["Race X", "Race Y"],
            "concept_id": [8515, 1546847],
            "vocabulary_id": ["Race", "Race"],
            "domain_id": ["Race", "Race"],
            "standard_concept": ["S", "S"],
            "valid_start_date": ["20000101", "20000101"],
            "valid_end_date": ["20991231", "20991231"],
            "invalid_reason": ["", ""],
        }
    ).to_csv(vocabulary_dir / "Race.csv", index=False)
    mapping_path = mapping_dir / "NHS_RACE.csv"
    pd.DataFrame(
        {
            "nhs_concept_code": ["L", "G"],
            "race_concept_code": ["X", "Y"],
            "mapping_status": ["provisional", "provisional"],
        }
    ).to_csv(mapping_path, index=False)
    monkeypatch.setattr(config, "PATH_VOCABULARIES", vocabulary_dir)
    monkeypatch.setattr(config, "PATH_MAPPINGS", mapping_dir)
    monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", registry)
    return VocabularyResolver.from_csv(mapping_path, "person.race_concept_id")


def _rows(
    builder: Builder, values: list[object] | None = None, target: str = "person"
) -> Rowset:
    source = pd.DataFrame({"value": [1980, 1990] if values is None else values})
    chunk = FrameChunk(source, 0, len(source) - 1, None, None, None, 1, None, 1)
    return builder.create_rowset("demographics", chunk, target)


def test_stable_objects_metadata_and_bidirectional_ownership(dataset: Dataset) -> None:
    builder = Builder(dataset)
    assert isinstance(builder.person, OMOPTable)
    assert isinstance(builder.person.year_of_birth, OMOPColumn)
    assert builder.person is builder["PERSON"] is builder.tables["person"]
    column = builder.person.year_of_birth
    assert column is builder["person"]["PERSON.YEAR_OF_BIRTH"]
    assert column is builder.person.columns["year_of_birth"]
    assert column.builder is builder
    assert column.table is builder.person
    assert column.dtype == "Int64"
    assert column.definition is builder.schema.get_column("person.year_of_birth")
    assert builder.person.definition is builder.schema.get_table("person")
    assert not builder._assembled
    assert builder._next_ids == {}
    with pytest.raises(TypeError):
        builder.tables["new"] = builder.person
    with pytest.raises(TypeError):
        builder.person.columns["new"] = column
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP table"):
        builder["unknown"]
    with pytest.raises(AttributeError, match="Unknown OMOP table"):
        _ = builder.unknown
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP column"):
        builder.person["unknown"]
    with pytest.raises(AttributeError, match="Unknown OMOP column"):
        _ = builder.person.unknown
    with pytest.raises(AttributeError):
        _ = builder.person._unknown
    assert callable(builder.person.columns.__getitem__)
    assert builder.schema is not builder["cdm_source"]
    with pytest.raises(OMOPSchemaError, match="attached Builder schema"):
        OMOPTable(builder, replace(builder.person.definition, required=False))
    with pytest.raises(OMOPSchemaError, match="attached table"):
        OMOPColumn(builder.person, replace(column.definition, cdm_type="float"))
    rows = _rows(builder)
    with pytest.raises(RowAlignmentError, match="attached Builder"):
        OMOPTable(Builder(dataset), rows.target, rowset=rows)


def test_object_reprs_use_schema_metadata_without_reading_data(
    dataset: Dataset, monkeypatch
) -> None:
    builder = Builder(dataset, chunk_size=7)

    def reject_data_access(self) -> pd.DataFrame:
        pytest.fail("repr must not read table data")

    monkeypatch.setattr(OMOPTable, "_frame", reject_data_access)

    column = builder.person.year_of_birth
    column_repr = repr(column)
    assert column_repr.startswith(
        "OMOPColumn(name='person.year_of_birth', dtype='Int64', "
        "required=True, primary_key=False, foreign_key="
    )
    assert "dtype='Int64', required=True, primary_key=True," in repr(
        builder.person.person_id
    )
    assert "started=False" in column_repr
    assert "total_count=0, null_count=0, non_null_count=0" in column_repr
    assert "source_columns=[]" in column_repr
    fk_column = builder.visit_occurrence.person_id
    foreign_key = fk_column.definition.foreign_key
    assert foreign_key is not None
    foreign_key_target = f"{foreign_key.table}.{foreign_key.column}"
    assert f"foreign_key={foreign_key_target!r}" in repr(fk_column)

    table_repr = repr(builder.person).splitlines()
    assert table_repr[0] == (
        f"OMOPTable(name='person', schema={builder.person.definition.schema!r}, "
        f"required={builder.person.definition.required}, rows=0, "
        f"columns={len(builder.person.columns)}, started=False, "
        "contributing_tables=[])"
    )
    assert table_repr[1:] == [
        f" - {name}: required={column.definition.required}, started=False"
        for name, column in builder.person.columns.items()
    ]

    builder_repr = repr(builder).splitlines()
    assert builder_repr[0] == (
        f"Builder(schema_version={builder.schema.version!r}, "
        f"chunk_size=7, table_count={len(builder.tables)})"
    )
    assert (
        f" - person: required={builder.person.definition.required}, "
        "started=False, rows=0"
    ) in builder_repr
    assert all(not line.startswith("   - ") for line in builder_repr)


def test_batch_progress_counts_are_incremental_and_survive_assembly(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset, chunk_size=2)

    def batch(ids: list[int], years: list[object]) -> pd.DataFrame:
        values = builder.schema.create_empty_table("person").reindex(range(len(ids)))
        values["person_id"] = pd.Series(ids, dtype="Int64")
        values["year_of_birth"] = pd.Series(years, dtype=object)
        return values

    builder.add_batch("person", batch([1, 2], [1980, pd.NA]))
    builder.add_batch("person", batch([3, 4], [pd.NA, 2000]))

    year = builder.person.year_of_birth
    assert builder.person.row_count == 4
    assert year.total_count == 4
    assert year.null_count == 2
    assert year.non_null_count == 2
    assert year.started
    assert builder.person.started
    assert not builder.person.contributing_tables
    assert "rows=4" in repr(builder.person)

    builder.assemble_tables()
    assert builder.person.row_count == 4
    assert year.null_count == 2


def test_rowset_progress_tracks_overwrites_sources_and_restart(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    rows = _rows(builder, [1980, pd.NA])
    year = rows.table.year_of_birth
    year.copy_from("value")
    assert year.source_columns == ("demographics.value",)
    assert year.null_count == 1

    year.data = pd.Series([2000, 1990], dtype=object)
    assert year.null_count == 0
    year.data = pd.Series([pd.NA, 1990], dtype=object)
    assert year.null_count == 1

    builder.add_rowset(rows)
    target = builder.person.year_of_birth
    assert target.total_count == 2
    assert target.null_count == 1
    assert target.source_columns == ("demographics.value",)
    assert builder.person.contributing_tables == ("demographics",)

    repeat = _rows(builder, [pd.NA, 2010])
    repeat.table.year_of_birth.data = pd.Series([pd.NA, 2010], dtype=object)
    builder.add_rowset(repeat)
    assert target.total_count == 2
    assert target.null_count == 1
    assert target.non_null_count == 1

    builder.person.restart()
    assert builder.person.row_count == 0
    assert not builder.person.started
    assert target.null_count == 0
    assert not target.started
    assert not target.source_columns
    assert not builder.person.contributing_tables


def test_rowset_binding_and_detached_reads(dataset: Dataset) -> None:
    builder = Builder(dataset)
    rows = _rows(builder)
    year = rows.table.year_of_birth
    assert year.builder is builder
    assert rows.table is not builder.person
    assert year is rows.table["year_of_birth"]
    year.copy_from("value")
    values = year.data
    values.iloc[0] = 2000
    assert year.data.tolist() == [1980, 1990]
    year.data = values
    assert year.data.tolist() == [2000, 1990]
    frame = rows.data
    frame["year_of_birth"] = 0
    assert year.data.tolist() == [2000, 1990]
    rows.data = frame
    assert year.data.tolist() == [0, 0]
    assert rows.table.person_id.save_decode().tolist() == [1, 2]
    builder.add_rowset(rows)
    snapshot = builder.person.data
    snapshot["year_of_birth"] = 3000
    assert builder.person.year_of_birth.data.tolist() == [0, 0]
    with pytest.raises(TransformationStateError, match="Submitted"):
        year.data = values
    result = builder.to_result()
    result.tables["person"].loc[0, "year_of_birth"] = 1000
    assert builder.person.year_of_birth.data.tolist() == [0, 0]
    with pytest.raises(TransformationStateError, match="assembled"):
        builder.person.year_of_birth.data = values


@pytest.mark.parametrize(
    "values",
    [
        ["1980", "1990.0"],
        [1980.0, 1990],
        ["1.98e3", "1990"],
        [1980, pd.NA],
        [str(-(2**63)), str(2**63 - 1)],
    ],
)
def test_safe_integer_assignment(dataset: Dataset, values: list[object]) -> None:
    rows = _rows(Builder(dataset))
    rows.table.year_of_birth.data = pd.Series(values, index=[77, 77])
    assert str(rows.table.year_of_birth.data.dtype) == "Int64"
    assert rows.table.year_of_birth.data.index.tolist() == [0, 1]


@pytest.mark.parametrize(
    "value",
    [
        True,
        1980.5,
        "1980.0000000000001",
        "1e-100",
        "inf",
        "nan",
        str(2**63),
        str(-(2**63) - 1),
        {"bad": 1},
    ],
)
def test_invalid_integer_assignment_retains_data(
    dataset: Dataset, value: object
) -> None:
    rows = _rows(Builder(dataset))
    year = rows.table.year_of_birth
    year.data = pd.Series([1980, 1990])
    year.data = pd.Series([2000, value])
    assert year.data.tolist() == [2000, value]
    assert year.issues


def test_table_assignment_and_batch_ingestion_retain_data_errors(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    rows = _rows(builder)
    candidate = rows.data
    candidate["year_of_birth"] = ["1980", "1990"]
    candidate["person_source_value"] = ["ok", "x" * 51]
    rows.table.data = candidate
    assert rows.table.person_source_value.data.iloc[1] == "x" * 51
    assert rows.table.person_source_value.issues
    builder.add_batch("person", candidate)
    assert builder.person.person_source_value.issues
    candidate["person_source_value"] = ["ok", "fine"]
    rows.table.data = candidate
    assert rows.table.year_of_birth.data.tolist() == [1980, 1990]
    assert str(rows.table.year_of_birth.data.dtype) == "Int64"
    with pytest.raises(RowAlignmentError, match="row count"):
        rows.table.year_of_birth.data = pd.Series([1980])
    with pytest.raises(RowAlignmentError, match="row count"):
        rows.table.data = candidate.iloc[:1]
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.person_id.data = pd.Series([8, 9])
    candidate["person_id"] = [8, 9]
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.data = candidate
    assert rows.table.person_id.data.tolist() == [1, 2]
    with pytest.raises(TransformationInstructionError, match="Series"):
        rows.table.year_of_birth.data = [1, 2]
    with pytest.raises(TransformationInstructionError, match="DataFrame"):
        rows.table.data = [1, 2]


@pytest.mark.parametrize("enforce", [False, True])
def test_column_translation_preserves_resolution_and_is_atomic(
    dataset: Dataset, resolver: VocabularyResolver, enforce: bool
) -> None:
    builder = Builder(dataset)
    rows = _rows(builder, ["L", "G"])
    column = rows.table.race_concept_id
    resolved = column.map_from(
        "value",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies=["race"] if enforce else ["nhs", "race"],
    )
    assert column.data.tolist() == ([8515, 1546847] if enforce else [700365, 700391])
    assert resolved["source_concept_id"].tolist() == [700365, 700391]
    assert resolved["provisional"].tolist() == [enforce, enforce]
    assert resolved["source_validity_unverified"].tolist() == [True, True]
    pd.testing.assert_frame_equal(column.resolution, resolved)
    resolved.loc[0, "concept_id"] = 123
    assert column.resolution.loc[0, "concept_id"] != 123
    before = column.data
    metadata = column.resolution
    with pytest.raises(TransformationInstructionError):
        column.map_from(
            "missing",
            vocabulary_maps=resolver,
            source_vocabularies=("nhs", "race"),
            target_vocabularies=("nhs", "race"),
        )
    pd.testing.assert_series_equal(column.data, before)
    pd.testing.assert_frame_equal(column.resolution, metadata)
    column.data = pd.Series([1.5, 2])
    assert column.issues
    assert column.resolution is None
    column.data = pd.Series([0, 0])
    assert column.resolution is None


def test_builder_standard_enforcement_is_inherited_and_overridable(
    dataset: Dataset, resolver: VocabularyResolver
) -> None:
    builder = Builder(dataset, enforce_standard_vocabularies=True)
    rows = _rows(builder, ["L", "G"])
    result = rows.table.race_concept_id.map_from(
        "value",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies=("nhs", "race"),
    )
    assert rows.table.race_concept_id.data.tolist() == [8515, 1546847]
    assert result["provisional"].tolist() == [True, True]

    override_builder = Builder(dataset, enforce_standard_vocabularies=True)
    override_rows = _rows(override_builder, ["L", "G"])
    override_rows.table.race_concept_id.map_from(
        "value",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies=("nhs", "race"),
        enforce_standard_vocabularies=False,
    )
    assert override_rows.table.race_concept_id.data.tolist() == [700365, 700391]


@pytest.mark.parametrize("enforce", [False, True])
def test_whole_column_translation_and_failure_do_not_advance_ids(
    dataset: Dataset, resolver: VocabularyResolver, enforce: bool
) -> None:
    builder = Builder(dataset, chunk_size=1)
    column = builder.person.race_concept_id
    with pytest.raises(TransformationInstructionError):
        column.map_from(
            "demographics.missing",
            vocabulary_maps=resolver,
            source_vocabularies=("nhs", "race"),
            target_vocabularies=("nhs", "race"),
        )
    assert builder._next_ids == {}
    assert builder.person.data.empty
    resolved = column.map_from(
        "demographics.ethnicity",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies=["race"] if enforce else ["nhs", "race"],
    )
    assert len(column.data) == len(resolved) == 20
    assert column.data.tolist() == resolved["concept_id"].tolist()
    assert builder.person.person_id.data.tolist() == list(range(1, 21))
    before = builder.person.data
    metadata = column.resolution
    counters = dict(builder._next_ids)
    with pytest.raises(TransformationInstructionError):
        column.map_from(
            "demographics.missing",
            vocabulary_maps=resolver,
            source_vocabularies=("nhs", "race"),
            target_vocabularies=("nhs", "race"),
        )
    pd.testing.assert_frame_equal(builder.person.data, before)
    pd.testing.assert_frame_equal(column.resolution, metadata)
    assert builder._next_ids == counters


def test_valediction_integer_validation_uses_zero_tolerance(
    dataset: Dataset, monkeypatch
) -> None:
    from connectd.omop import helpers

    original = helpers.invalid_mask_integer
    tolerances = []

    def capture(values, *, tolerance):
        tolerances.append(tolerance)
        return original(values, tolerance=tolerance)

    monkeypatch.setattr(helpers, "invalid_mask_integer", capture)
    rows = _rows(Builder(dataset))
    rows.table.year_of_birth.data = pd.Series(["1980", "1990"])
    rows.table.year_of_birth.data = pd.Series(["1980.0000000000001", "1990"])
    assert rows.table.year_of_birth.issues
    assert tolerances and set(tolerances) == {0}


def test_empty_translation_and_primary_key_guard(
    dataset: Dataset, resolver: VocabularyResolver
) -> None:
    rows = _rows(Builder(dataset), [])
    assert rows.table.race_concept_id.map_from(
        "value",
        vocabulary_maps=resolver,
        source_vocabularies=("nhs", "race"),
        target_vocabularies=("nhs", "race"),
    ).empty
    assert rows.table.race_concept_id.resolution.empty
    with pytest.raises(TransformationInstructionError, match="primary key"):
        rows.table.year_of_birth.save_decode()


@pytest.mark.parametrize(
    ("target", "column", "valid", "invalid", "dtype"),
    [
        ("observation", "value_as_number", ["1.5", None], ["1e-9999", 1], "Float64"),
        ("observation", "value_as_number", [1, 2], [2**53 + 1, 1], "Float64"),
        ("person", "person_source_value", [1980, None], [object(), "ok"], "string"),
        (
            "observation_period",
            "observation_period_start_date",
            ["2020-01-01", None],
            ["2020-01-01 12:00", None],
            "datetime64[ns]",
        ),
        (
            "person",
            "birth_datetime",
            ["2020-01-01T12:00:00", None],
            ["01/02/2020", None],
            "datetime64[ns]",
        ),
        (
            "person",
            "birth_datetime",
            ["2020-01-01", None],
            ["2020-01-01T12:00:00Z", None],
            "datetime64[ns]",
        ),
    ],
)
def test_direct_assignments_convert_valid_values_and_retain_invalid_values(
    dataset: Dataset,
    target: str,
    column: str,
    valid: list[object],
    invalid: list[object],
    dtype: str,
) -> None:
    rows = _rows(Builder(dataset), target=target)
    destination = rows.table[column]
    destination.data = pd.Series(valid)
    assert str(destination.data.dtype) == dtype
    destination.data = pd.Series(invalid)
    assert destination.issues
    assert destination.data.notna().tolist() == pd.Series(invalid).notna().tolist()


def test_rowset_copies_use_expanded_alignment_and_leave_source_unchanged(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"value": [1980, 1990]})
    chunk = FrameChunk(source, 0, 1, None, None, None, 1, None, 1)
    rows = builder.create_rowset(
        "demographics",
        chunk,
        "person",
        positions=[1, 0, 1],
    )
    rows.table.year_of_birth.copy_from(
        "value",
    )
    assert rows.table.year_of_birth.data.tolist() == [1990, 1980, 1990]
    rows.table.person_source_value.copy_from(
        ["value"],
    )
    assert rows.table.person_source_value.data.tolist() == ["1990", "1980", "1990"]
    pd.testing.assert_frame_equal(rows.source, source)
    before = rows.data
    with pytest.raises(TransformationInstructionError, match="single source"):
        rows.table.person_source_value.copy_from(
            ["value"],
            strip_time=True,
        )
    pd.testing.assert_frame_equal(rows.data, before)
