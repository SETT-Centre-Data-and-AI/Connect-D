import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

from connectd.config import PATH_MAPPINGS, PATH_SYNTHETIC, PATH_VOCABULARIES
from connectd.dataset import Dataset
from connectd.exceptions import (
    ColumnConversionError,
    DecodeError,
    NullDecodeKeyError,
    OMOPSchemaError,
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
    UnresolvedDecodeKeyError,
    VocabularyDomainError,
    VocabularySelectionError,
    VocabularyStandardError,
)
from connectd.omop import Builder, OMOPColumn
from connectd.omop.results import check_output
from connectd.omop.terminology import VocabularyResolver
from connectd.vocabulary import CONCEPT_FIELDS


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    assert source.validate(feedback=False)
    return source


def _rowset(builder: Builder, source: pd.DataFrame, *, positions=None):
    chunk = FrameChunk(source, 0, len(source) - 1, None, None, None, 1, None, 1)
    return builder.create_rowset("demographics", chunk, "person", positions=positions)


def _chunks(builder: Builder, frame: pd.DataFrame, size: int, monkeypatch) -> None:
    def iterate(table):
        assert table == "demographics"
        for start in range(0, len(frame), size):
            batch = frame.iloc[start : start + size].copy()
            yield FrameChunk(
                batch, start, start + len(batch) - 1, None, None, None, 1, None, 1
            )

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)


@pytest.mark.parametrize("size", [1, 2, 20])
def test_unique_entities_decode_and_subsequent_alignment(dataset, monkeypatch, size):
    builder = Builder(dataset)
    frame = pd.DataFrame(
        {
            "LSOA": ["E1", None, "E2", "E1", "E3", "E2"],
            "SITE": ["A", "B", "C", "D", "E", "F"],
        },
        index=[9] * 6,
    )
    before = frame.copy(deep=True)
    _chunks(builder, frame, size, monkeypatch)
    column = builder.location.location_source_value
    column.copy_from("demographics.lsoa", unique_only=True)
    assert column.data.tolist() == ["E1", "E2", "E3"]
    assert builder.location.location_id.save_decode().tolist() == [1, 2, 3]
    assert builder.location.location_id.save_decode(
        source_keys=["DEMOGRAPHICS.LSOA"]
    ).tolist() == [1, 2, 3]
    assert builder.get_decode("location").tolist() == [1, 2, 3]
    assert builder.lookup_ids(
        "location", pd.DataFrame({"LSOA": ["E3", "E1", "E2", "E1"]})
    ).tolist() == [3, 1, 2, 1]
    builder.location.city.copy_from("demographics.site")
    assert builder.location.city.data.tolist() == ["A", "C", "E"]
    builder.location.country_concept_id.fill_with(0)
    assert builder.location.country_concept_id.data.tolist() == [0, 0, 0]
    assert builder.allocate_ids("location").tolist() == [4]
    result = builder.to_result()
    source_lineage = result.lineage.loc[result.lineage["target_table"].eq("location")]
    assert source_lineage["source_row"].tolist() == [0, 2, 4]
    assert source_lineage["target_row"].tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("size", [1, 7, 100])
def test_unique_real_file_sources(dataset, size):
    builder = Builder(dataset, chunk_size=size)
    source = pd.concat(
        [chunk.df for chunk in builder.iterate_source_chunks("demographics")],
        ignore_index=True,
    )
    builder.location.location_source_value.copy_from(
        "demographics.lsoa", unique_only=True
    )
    assert (
        builder.location.location_source_value.data.tolist()
        == source["LSOA"].dropna().drop_duplicates().tolist()
    )
    assert builder.location.location_id.save_decode().tolist() == list(
        range(1, source["LSOA"].nunique() + 1)
    )
    location_ids = builder.lookup_ids("location", source[["LSOA"]])
    assert location_ids.notna().all()
    assert source["LSOA"].nunique() < len(source)
    builder.person.person_id.save_decode(
        source_keys=["demographics.sde", "demographics.patient_id"]
    )
    builder.person.location_id.data = location_ids
    assert len(builder.person.data) == len(source)
    assert builder.person.location_id.data.nunique() == source["LSOA"].nunique()
    locations = builder.location.location_source_value.data
    resolved_lsoas = locations.iloc[location_ids.to_numpy(dtype="int64") - 1]
    assert resolved_lsoas.tolist() == source["LSOA"].tolist()
    assert not dataset["demographics"].is_dataframe


@pytest.mark.parametrize("values", [[None, None], []])
def test_unique_empty_and_missing_values(dataset, monkeypatch, values):
    builder = Builder(dataset)
    _chunks(builder, pd.DataFrame({"LSOA": values}), 1, monkeypatch)
    builder.location.location_source_value.copy_from(
        "demographics.lsoa", unique_only=True
    )
    assert builder.location.location_id.save_decode().empty
    assert builder.get_decode("location").empty
    builder.location.country_concept_id.fill_with(0)
    assert builder.location.data.empty


def test_unique_data_issues_and_late_deduplication_guard(dataset, monkeypatch):
    builder = Builder(dataset)
    frame = pd.DataFrame({"LSOA": ["E1", "X" * 51]})
    _chunks(builder, frame, 1, monkeypatch)
    builder.location.location_source_value.copy_from(
        "demographics.lsoa", unique_only=True
    )
    assert builder.location.location_source_value.data.tolist() == ["E1", "X" * 51]
    assert builder.location.location_source_value.issues
    builder.location.restart()
    frame.loc[1, "LSOA"] = "E2"
    builder.location.location_source_value.copy_from(
        "demographics.lsoa", unique_only=True
    )
    assert builder.location.location_id.data.tolist() == [1, 2]
    with pytest.raises(TransformationStateError, match="before other"):
        builder.location.location_source_value.copy_from(
            "demographics.lsoa", unique_only=True
        )
    with pytest.raises(DecodeError, match="established key"):
        builder.location.location_id.save_decode(source_keys=["demographics.other"])
    frame.loc[0, "LSOA"] = "changed"
    with pytest.raises(RowAlignmentError, match="Source rows changed"):
        builder.location.city.copy_from("demographics.lsoa")
    assert builder.location.city.data.isna().all()


def test_unique_conversion_collision_and_rowset_rejection(dataset, monkeypatch):
    builder = Builder(dataset)
    _chunks(builder, pd.DataFrame({"LSOA": [1, "1"]}), 1, monkeypatch)
    with pytest.raises(ColumnConversionError, match="collide"):
        builder.location.location_source_value.copy_from(
            "demographics.lsoa", unique_only=True
        )
    assert not builder._crosswalks
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": [1]}))
    with pytest.raises(TransformationInstructionError, match="not existing rowsets"):
        rows.table.person_source_value.copy_from("value", unique_only=True)


def test_decode_is_clean_rename_and_registers_keys(dataset):
    assert not hasattr(OMOPColumn, "build_id")
    builder = Builder(dataset)
    builder.person.person_id.save_decode(
        source_keys=["demographics.sde", "demographics.patient_id"]
    )
    assert builder.get_decode("person").tolist() == list(range(1, 21))
    assert builder.lookup_ids(
        "person", source_keys=["demographics.sde", "demographics.patient_id"]
    ).tolist() == list(range(1, 21))


def test_fill_uses_checked_assignment_and_requires_rows(dataset):
    builder = Builder(dataset)
    with pytest.raises(TransformationStateError, match="Establish"):
        builder.person.race_concept_id.fill_with(0)
    rows = _rowset(builder, pd.DataFrame({"value": [1, 2]}))
    rows.table.race_concept_id.fill_with(0)
    assert rows.table.race_concept_id.data.tolist() == [0, 0]
    rows.table.race_concept_id.fill_with(1.5)
    assert rows.table.race_concept_id.issues
    rows.table.person_source_value.fill_with("x" * 51)
    assert rows.table.person_source_value.issues
    with pytest.raises(TransformationInstructionError, match="scalar"):
        rows.table.race_concept_id.fill_with([0])
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.person_id.fill_with(1)
    rows.table.race_concept_id.fill_with(None)
    assert rows.table.race_concept_id.data.isna().all()
    builder.add_rowset(rows)
    with pytest.raises(TransformationStateError, match="Submitted"):
        rows.table.race_concept_id.fill_with(0)


def test_datetime_parts_required_year_and_explicit_fallbacks(dataset):
    rows = _rowset(
        Builder(dataset),
        pd.DataFrame({"year": [2000, 2001], "month": [2, None], "day": [29, None]}),
        positions=[1, 0, 1],
    )
    column = rows.table.birth_datetime
    column.construct_datetime_from(
        "year",
        "month",
        "day",
        month_fallback=6,
        day_fallback=15,
    )
    assert column.data.tolist() == [
        pd.Timestamp("2001-06-15"),
        pd.Timestamp("2000-02-29"),
        pd.Timestamp("2001-06-15"),
    ]
    assert str(column.data.dtype) == "datetime64[ns]"
    column.construct_datetime_from("year", month_fallback=1, day_fallback=1)
    assert column.data.dt.month.tolist() == [1, 1, 1]
    column.construct_datetime_from("year")
    assert column.issues
    with pytest.raises(TransformationInstructionError, match="date or datetime"):
        rows.table.year_of_birth.construct_datetime_from("year")


@pytest.mark.parametrize(
    ("year", "month", "day"),
    [
        (None, 1, 1),
        (2001, 2, 29),
        (2000, 13, 1),
        (2000, 0, 1),
        (2000, 2, 30),
        (2000.5, 1, 1),
        (True, 1, 1),
    ],
)
def test_invalid_datetime_parts_retain_components(dataset, year, month, day):
    rows = _rowset(
        Builder(dataset), pd.DataFrame({"y": [year], "m": [month], "d": [day]})
    )
    rows.table.birth_datetime.data = pd.Series(pd.to_datetime(["2000-01-01"]))
    rows.table.birth_datetime.construct_datetime_from("y", "m", "d")
    assert rows.table.birth_datetime.data.iloc[0] == (year, month, day)
    assert rows.table.birth_datetime.issues


@pytest.mark.parametrize("fallback", [0, 13, True, 1.5])
def test_invalid_month_fallback(dataset, fallback):
    rows = _rowset(Builder(dataset), pd.DataFrame({"year": [2000]}))
    with pytest.raises(TransformationInstructionError, match="month_fallback"):
        rows.table.birth_datetime.construct_datetime_from(
            "year", month_fallback=fallback, day_fallback=1
        )


@pytest.mark.parametrize("size", [1, 7])
def test_whole_column_datetime_parts(dataset, size):
    builder = Builder(dataset, chunk_size=size)
    builder.person.birth_datetime.construct_datetime_from(
        "demographics.year_of_birth",
        "demographics.month_of_birth",
        "demographics.day_of_birth",
        month_fallback=6,
        day_fallback=15,
    )
    assert len(builder.person.birth_datetime.data) == 20
    assert builder.person.birth_datetime.data.notna().all()
    with pytest.raises(TransformationInstructionError, match="one source"):
        builder.person.birth_datetime.construct_datetime_from(
            "demographics.year_of_birth", "appointments.month"
        )


def _csv(path: Path, registry, mutate=None) -> Path:
    with (PATH_MAPPINGS / "GENDER.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        edges = list(csv.DictReader(stream))
    inventories = {}
    for prefix, filename in (
        ("nhs", "GENDER_NHS.csv"),
        ("gender", "GENDER_OMOP.csv"),
    ):
        with (PATH_VOCABULARIES / filename).open(
            newline="", encoding="utf-8-sig"
        ) as stream:
            inventories[prefix] = {
                row["concept_code"]: row for row in csv.DictReader(stream)
            }
    fields = [
        f"{prefix}_{field}" for prefix in ("nhs", "gender") for field in CONCEPT_FIELDS
    ]
    rows = []
    for edge in edges:
        row = dict.fromkeys(fields, "")
        for prefix, code in (
            ("nhs", edge["nhs_concept_code"]),
            ("gender", edge["gender_concept_code"]),
        ):
            row[f"{prefix}_concept_code"] = code
            if prefix == "gender" and code == "0":
                row[f"{prefix}_concept_id"] = "0"
                row[f"{prefix}_vocabulary_id"] = "Gender"
                continue
            row.update(
                {
                    f"{prefix}_{field}": value
                    for field, value in inventories[prefix][code].items()
                }
            )
        rows.append(row)
    if mutate:
        mutate(rows)
    return registry.register(path, "nhs", "gender", rows)


def _many_csv(path: Path, registry, *, non_standard=False) -> Path:
    def multiple(rows):
        extra = rows[0].copy()
        for field in list(extra):
            if field.startswith("gender_"):
                extra[field] = rows[1][field]
        if non_standard:
            extra["gender_concept_id"] = "9999"
            extra["gender_concept_code"] = "OTHER"
            extra["gender_concept_name"] = "OTHER"
            rows[1]["gender_standard_concept"] = ""
        rows.insert(1, extra)

    return _csv(path, registry, multiple)


def test_none_standard_flag_inherits_builder_setting(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    result = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies="nhs",
        target_vocabularies="gender",
        enforce_standard_vocabularies=None,
    )
    assert result["concept_id"].tolist() == [8507]


@pytest.mark.parametrize("allow_many", [False, True])
def test_resolver_first_or_all_mappings_preserve_input_positions(
    tmp_path, allow_many, local_mapping_registry
):
    resolver = VocabularyResolver.from_csv(
        _many_csv(tmp_path / "many.csv", local_mapping_registry), "gender"
    )
    result = resolver.resolve(
        pd.Series(["1", "2", "missing", None, "1"], index=[7] * 5),
        "gender",
        source_vocabularies="nhs",
        target_vocabularies="gender",
        allow_many=allow_many,
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].fillna(-1).tolist() == (
        [8507, 8532, 8532, -1, -1, 8507, 8532]
        if allow_many
        else [8507, 8532, -1, -1, 8507]
    )
    assert result["input_row"].tolist() == (
        [0, 0, 1, 2, 3, 4, 4] if allow_many else [0, 1, 2, 3, 4]
    )


@pytest.mark.parametrize("flag", ["", "C"])
@pytest.mark.parametrize("field", ["concept_id", "concept_code", "concept_name"])
def test_standard_enforcement_checks_selected_concept(
    dataset, tmp_path, flag, field, local_mapping_registry
):
    def non_standard(rows):
        rows[0]["gender_standard_concept"] = flag

    path = _csv(tmp_path / "nonstandard.csv", local_mapping_registry, non_standard)
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    column = (
        rows.table.gender_concept_id
        if field == "concept_id"
        else rows.table.gender_source_value
    )
    result = column.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="nhs",
        target_vocabularies="gender",
        target_column=field,
    )
    assert result["concept_id"].tolist() == [8507]
    assert result["outcome"].tolist() == ["permitted_non_standard"]
    before = rows.data
    lineage = column.lineage
    with pytest.raises(VocabularyStandardError, match="not standard"):
        column.map_from(
            "value",
            vocabulary_maps=path,
            source_vocabularies="nhs",
            target_vocabularies="gender",
            target_column=field,
            enforce_standard_vocabularies=True,
        )
    pd.testing.assert_frame_equal(rows.data, before)
    pd.testing.assert_frame_equal(column.lineage, lineage)
    pd.testing.assert_frame_equal(column.resolution, result)


def test_standard_enforcement_allows_unknown_and_translates_nonstandard_native():
    resolver = VocabularyResolver.from_csv(
        PATH_MAPPINGS / "ETHNICITY.csv", "race", domains=("Race",)
    )
    result = resolver.resolve(
        pd.Series(["Z", None, "missing"]),
        "race",
        source_vocabularies="nhs",
        target_vocabularies="race",
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].iloc[0] == 0
    assert result["concept_id"].iloc[1:].isna().all()
    assert result["outcome"].tolist() == ["mapped_to_zero", "missing", "unmapped"]
    assert resolver.resolve(
        pd.Series(["L"]),
        "race",
        source_vocabularies="nhs",
        target_vocabularies=("nhs", "race"),
        enforce_standard_vocabularies=True,
    )["concept_id"].tolist() == [8515]


@pytest.mark.parametrize("option", ["enforce_standard_vocabularies", "allow_many"])
@pytest.mark.parametrize("value", [0, 1, "true"])
def test_translation_flags_require_bool(dataset, option, value):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    before = rows.data
    with pytest.raises(
        TransformationInstructionError, match=f"{option} must be a bool"
    ):
        rows.table.gender_concept_id.map_from(
            "value",
            vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
            source_vocabularies="nhs",
            target_vocabularies="gender",
            **{option: value},
        )
    pd.testing.assert_frame_equal(rows.data, before)


def test_many_rowset_expands_values_metadata_and_branches(
    dataset, tmp_path, local_mapping_registry
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["1", "2"]}), positions=[1, 0])
    path = _many_csv(tmp_path / "many.csv", local_mapping_registry)
    person = rows.table
    person.person_source_value.copy_from("value")
    person.year_of_birth.fill_with(1980)
    old_resolution = person.gender_source_value.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="nhs",
        target_vocabularies="gender",
        target_column="concept_code",
    )
    result = person.gender_concept_id.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="nhs",
        target_vocabularies="gender",
        allow_many=True,
    )
    assert result["input_row"].tolist() == [0, 1, 1]
    assert result["concept_id"].tolist() == [8532, 8507, 8532]
    assert person.person_id.data.tolist() == [1, 2, 3]
    assert person.person_source_value.data.tolist() == ["2", "1", "1"]
    assert person.year_of_birth.data.tolist() == [1980] * 3
    assert person.year_of_birth.lineage.empty
    assert person.person_source_value.lineage["source_row"].tolist() == [1, 0, 0]
    assert person.person_id.lineage["target_row"].tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(
        person.gender_source_value.resolution,
        old_resolution.iloc[[0, 1, 1]].reset_index(drop=True),
    )
    assert person.gender_source_value.data.tolist() == ["F", "M", "M"]
    rows.validate_alignment()
    person.month_of_birth.copy_from("value")
    assert person.month_of_birth.data.tolist() == [2, 1, 1]
    builder.add_rowset(rows)
    assert builder.allocate_ids("person").tolist() == [4]
    builder.assemble_tables()
    assert not builder._alignment_issues
    assert builder.person.lineage["source_row"].tolist() == [1, 0, 0]


@pytest.mark.parametrize("size", [1, 2, 20])
@pytest.mark.parametrize("established", [False, True])
def test_many_whole_column_alignment_ids_and_decode(
    dataset, tmp_path, monkeypatch, size, established, local_mapping_registry
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": ["1", "2", "1", None], "key": ["a", "b", "c", "d"]})
    _chunks(builder, frame, size, monkeypatch)
    if established:
        builder.person.person_source_value.copy_from("demographics.key")
        builder.person.person_id.save_decode("demographics.key")
    result = builder.person.gender_concept_id.map_from(
        "demographics.value",
        vocabulary_maps=_many_csv(tmp_path / "many.csv", local_mapping_registry),
        source_vocabularies="nhs",
        target_vocabularies="gender",
        allow_many=True,
    )
    assert result["input_row"].tolist() == [0, 0, 1, 2, 2, 3]
    assert result["concept_id"].fillna(-1).tolist() == [
        8507,
        8532,
        8532,
        8507,
        8532,
        -1,
    ]
    expected_ids = [1, 2, 3, 4, 5, 6] if established else [1, 5, 2, 3, 6, 4]
    assert builder.person.person_id.data.tolist() == expected_ids
    expected_rows = (
        [0, 1, 2, 3, 0, 2]
        if established
        else [
            0,
            0,
            1,
            2,
            2,
            3,
        ]
    )
    assert (
        builder.person.gender_concept_id.lineage["source_row"].tolist() == expected_rows
    )
    if established:
        assert builder.lookup_ids(
            "person", pd.DataFrame({"key": ["a", "b", "c", "d"]})
        ).tolist() == [1, 2, 3, 4]
    builder.person.person_source_value.copy_from("demographics.key")
    assert builder.person.person_source_value.data.tolist() == [
        frame.iloc[row]["key"] for row in expected_rows
    ]
    assert len(builder.person.gender_concept_id.resolution) == 6
    assert builder.allocate_ids("person").tolist() == [7]
    pd.testing.assert_frame_equal(
        frame,
        pd.DataFrame({"value": ["1", "2", "1", None], "key": ["a", "b", "c", "d"]}),
    )


@pytest.mark.parametrize("whole", [False, True])
def test_many_omop_source_keeps_empty_source_lineage(
    dataset, tmp_path, monkeypatch, whole, local_mapping_registry
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": ["1", "2"]})
    if whole:
        _chunks(builder, frame, 1, monkeypatch)
        builder.person.person_source_value.copy_from("demographics.value")
        person = builder.person
    else:
        person = _rowset(builder, frame).table
    person.gender_source_value.data = pd.Series(["1", "2"])
    result = person.gender_concept_id.map_from(
        "omop.person.gender_source_value",
        vocabulary_maps=_many_csv(tmp_path / "many.csv", local_mapping_registry),
        source_vocabularies="nhs",
        target_vocabularies="gender",
        allow_many=True,
    )
    assert result["concept_id"].tolist() == [8507, 8532, 8532]
    assert person.person_id.data.tolist() == [1, 2, 3]
    assert person.gender_source_value.data.tolist() == ["1", "2", "1"]
    assert person.gender_source_value.lineage.empty
    assert person.gender_concept_id.lineage.empty
    if whole:
        person.month_of_birth.copy_from("demographics.value")
        assert person.month_of_birth.data.tolist() == [1, 2, 1]


@pytest.mark.parametrize("whole", [False, True])
def test_many_late_standard_failure_is_atomic(
    dataset, tmp_path, monkeypatch, whole, local_mapping_registry
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": ["1", "2"]})
    if whole:
        _chunks(builder, frame, 1, monkeypatch)
        builder.person.person_source_value.copy_from("demographics.value")
        person = builder.person
        source = "demographics.value"
    else:
        person = _rowset(builder, frame).table
        source = "value"
    path = _many_csv(
        tmp_path / "nonstandard-many.csv", local_mapping_registry, non_standard=True
    )
    result = person.gender_concept_id.map_from(
        source,
        vocabulary_maps=path,
        source_vocabularies="nhs",
        target_vocabularies="gender",
        enforce_standard_vocabularies=False,
    )
    before, lineage, counters = person.data, person.lineage, builder._next_ids.copy()
    with pytest.raises(VocabularyStandardError, match="not standard"):
        person.gender_concept_id.map_from(
            source,
            vocabulary_maps=path,
            source_vocabularies="nhs",
            target_vocabularies="gender",
            enforce_standard_vocabularies=True,
            allow_many=True,
        )
    pd.testing.assert_frame_equal(person.data, before)
    pd.testing.assert_frame_equal(person.lineage, lineage)
    pd.testing.assert_frame_equal(person.gender_concept_id.resolution, result)
    assert builder._next_ids == counters


def test_many_existing_branches_and_repeated_expansion(
    dataset, tmp_path, local_mapping_registry
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["1", "2"]}), positions=[0, 0, 1])
    path = _many_csv(tmp_path / "many.csv", local_mapping_registry)
    for expected_size in (5, 5):
        rows.table.gender_concept_id.map_from(
            "value",
            vocabulary_maps=path,
            source_vocabularies="nhs",
            target_vocabularies="gender",
            allow_many=True,
        )
        assert len(rows.data) == expected_size
        assert rows.table.person_id.data.is_unique
        assert not rows.lineage.duplicated(["source_row", "mapping_branch"]).any()
        rows.validate_alignment()
    builder.add_rowset(rows)
    builder.assemble_tables()
    assert not builder._alignment_issues
    assert builder.person.lineage["source_row"].tolist() == [0, 0, 1, 0, 0]


def test_many_staged_expansion_id_overflow_does_not_change_state(
    dataset, tmp_path, local_mapping_registry
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["1", "1"]}))
    rows.table.person_source_value.copy_from("value")
    before = rows.data
    lineage = rows.lineage.copy(deep=True)
    column_lineage = rows.table.lineage
    builder._next_ids["person"] = 2**63 - 1
    counters = builder._next_ids.copy()
    with pytest.raises(ColumnConversionError):
        rows.table.gender_concept_id.map_from(
            "value",
            vocabulary_maps=_many_csv(tmp_path / "many.csv", local_mapping_registry),
            source_vocabularies="nhs",
            target_vocabularies="gender",
            allow_many=True,
            target_column="concept_id",
        )
    pd.testing.assert_frame_equal(rows.data, before)
    pd.testing.assert_frame_equal(rows.lineage, lineage)
    pd.testing.assert_frame_equal(rows.table.lineage, column_lineage)
    assert rows.table.gender_concept_id.resolution is None
    assert builder._next_ids == counters


def test_many_unique_alignment_preserves_first_occurrences(
    dataset, tmp_path, monkeypatch, local_mapping_registry
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": ["1", "2", "1"], "key": ["a", "b", "c"]})
    _chunks(builder, frame, 1, monkeypatch)
    builder.person.person_source_value.copy_from("demographics.value", unique_only=True)
    builder.person.gender_concept_id.map_from(
        "demographics.value",
        vocabulary_maps=_many_csv(tmp_path / "many.csv", local_mapping_registry),
        source_vocabularies="nhs",
        target_vocabularies="gender",
        allow_many=True,
    )
    assert builder.person.person_id.data.tolist() == [1, 2, 3]
    assert builder.person.person_source_value.data.tolist() == ["1", "2", "1"]
    builder.person.gender_source_value.copy_from("demographics.key")
    assert builder.person.gender_source_value.data.tolist() == ["a", "b", "a"]
    assert builder.lookup_ids(
        "person", pd.DataFrame({"value": ["1", "2"]})
    ).tolist() == [1, 2]
    assert builder.person.gender_concept_id.lineage["source_row"].tolist() == [0, 1, 0]


def test_many_empty_translation_does_not_allocate_ids(
    dataset, tmp_path, local_mapping_registry
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": pd.Series(dtype="string")}))
    counters = builder._next_ids.copy()
    result = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=_many_csv(tmp_path / "many.csv", local_mapping_registry),
        source_vocabularies="nhs",
        target_vocabularies="gender",
        enforce_standard_vocabularies=True,
        allow_many=True,
    )
    assert result.empty
    assert str(result["input_row"].dtype) == "int64"
    assert rows.data.empty
    rows.validate_alignment()
    assert builder._next_ids == counters


def test_csv_explicit_groups_match_code_columns_and_preserve_input(dataset):
    rows = _rowset(
        Builder(dataset), pd.DataFrame({"value": ["1", "F", "9", None, "missing"]})
    )
    result = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert result["concept_id"].fillna(-1).tolist() == [8507, 8532, 0, -1, -1]
    assert result["source_value"].tolist()[:3] == ["1", "F", "9"]
    assert result["source_concept_id"].fillna(-1).tolist() == [-1, 8532, -1, -1, -1]
    assert result["outcome"].tolist() == [
        "standard",
        "standard",
        "mapped_to_zero",
        "missing",
        "unmapped",
    ]
    pd.testing.assert_frame_equal(rows.table.gender_concept_id.resolution, result)


@pytest.mark.parametrize("source_vocabularies", ["nhs", ["nhs"]])
def test_csv_source_priority_and_explicit_target(dataset, source_vocabularies):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["L", "2"]}))
    column = rows.table.race_source_concept_id
    result = column.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies=source_vocabularies,
        target_vocabularies="nhs",
    )
    assert result["concept_id"].fillna(-1).tolist() == [700365, -1]
    assert result["source_validity_unverified"].tolist() == [True, False]


def test_real_csv_native_retention_is_explicit(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["5"]}))
    column = rows.table.race_concept_id
    result = column.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies=("nhs", "race"),
        target_vocabularies=("nhs", "race"),
    )
    assert result["concept_id"].tolist() == [8527]
    pd.testing.assert_frame_equal(column.resolution, result)


def test_csv_source_priority_is_explicit(dataset, tmp_path, local_mapping_registry):
    def add_standard(rows):
        for row in rows[:2]:
            for field in (
                "concept_code",
                "concept_name",
                "concept_id",
                "vocabulary_id",
                "domain_id",
                "standard_concept",
                "valid_start_date",
                "valid_end_date",
                "invalid_reason",
            ):
                row[f"nhs_{field}"] = row[f"gender_{field}"]
            row["nhs_concept_id"] = str(int(row["gender_concept_id"]) + 10)
            row["nhs_concept_code"] = "source-" + row["gender_concept_code"]
            row["nhs_vocabulary_id"] = "TEST"

    path = _csv(tmp_path / "ambiguous.csv", local_mapping_registry, add_standard)
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["source-M"]}))
    default = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert default["concept_id"].tolist() == [8517]
    result = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=path,
        target_vocabularies="gender",
        source_vocabularies=("nhs", "gender"),
    )
    assert result["concept_id"].tolist() == [8507]


def test_ethnicity_mapping_keeps_zero_targets_distinct_from_unmapped_codes(dataset):
    rows = _rowset(
        Builder(dataset), pd.DataFrame({"value": ["D", "G", "S", "Z", "99"]})
    )
    result = rows.table.race_concept_id.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        target_vocabularies="race",
        source_vocabularies=("nhs", "race"),
    )
    assert result["concept_id"].tolist() == [1546847, 1546847, 0, 0, 0]
    assert result["source_concept_id"].fillna(-1).tolist() == [
        700388,
        700391,
        0,
        0,
        0,
    ]
    assert result["provisional"].tolist() == [False, False, False, False, False]
    assert "registered mapping CSV" in result["reason"].iloc[0]


def test_source_prefix_order_fallback_and_no_row_retry(
    tmp_path, local_mapping_registry
):
    def conflicting_codes(rows):
        rows[0]["gender_concept_code"] = "2"

    path = _csv(
        tmp_path / "source-order.csv", local_mapping_registry, conflicting_codes
    )
    resolver = VocabularyResolver.from_csv(path, "gender", domains=("Gender",))
    values = pd.Series(["2", "F", "1"])
    result = resolver.resolve(
        values,
        "gender",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies="gender",
    )
    assert result["concept_id"].tolist() == [8532, 8532, 8507]
    reverse = resolver.resolve(
        values,
        "gender",
        source_vocabularies=["gender", "nhs"],
        target_vocabularies="gender",
    )
    assert reverse["concept_id"].tolist() == [8507, 8532, 8507]

    def missing_winning_target(rows):
        conflicting_codes(rows)
        for field in list(rows[1]):
            if field.startswith("gender_"):
                rows[1][field] = ""

    path = _csv(
        tmp_path / "no-retry.csv", local_mapping_registry, missing_winning_target
    )
    resolver = VocabularyResolver.from_csv(path, "gender", domains=("Gender",))
    result = resolver.resolve(
        pd.Series(["2"]),
        "gender",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies="gender",
    )
    assert len(result) == 1
    assert result["concept_id"].isna().all()


def test_ambiguity_only_matters_in_winning_source_prefix(
    tmp_path, local_mapping_registry
):
    def duplicate_targets(rows):
        for field in list(rows[0]):
            if field.startswith("gender_"):
                rows[1][field] = rows[0][field]

    path = _csv(
        tmp_path / "later-ambiguity.csv", local_mapping_registry, duplicate_targets
    )
    resolver = VocabularyResolver.from_csv(path, "gender", domains=("Gender",))
    result = resolver.resolve(
        pd.Series(["1"]),
        "gender",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert result["concept_id"].tolist() == [8507]
    result = resolver.resolve(
        pd.Series(["M"]),
        "gender",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert result["concept_id"].tolist() == [8507]


def test_registered_crosswalks_preserve_only_supported_codes():
    resolver = VocabularyResolver.from_csv(
        PATH_MAPPINGS / "ETHNICITY.csv", "race", domains=("Race",)
    )
    values = pd.Series(["L", "S", None])
    assert resolver.resolve(
        values,
        "race",
        source_vocabularies=("nhs", "race"),
        target_vocabularies=("nhs", "race"),
    )["concept_id"].fillna(-1).tolist() == [700365, 0, -1]
    assert resolver.resolve(
        values, "race", source_vocabularies="nhs", target_vocabularies=("race", "nhs")
    )["concept_id"].fillna(-1).tolist() == [700365, 0, -1]
    gender = VocabularyResolver.from_csv(PATH_MAPPINGS / "GENDER.csv", "gender")
    assert gender.resolve(
        pd.Series(["1", "9"]),
        "gender",
        target_vocabularies="gender",
        source_vocabularies="nhs",
    )["concept_id"].fillna(-1).tolist() == [8507, 0]


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("concept_code", ["001", "F", "001", None, None]),
        ("concept_name", ["MALE", "FEMALE", "MALE", None, None]),
    ],
)
def test_translation_string_outputs_preserve_expanded_alignment(
    dataset, tmp_path, field, expected, local_mapping_registry
):
    def leading_zero(rows):
        rows[0]["gender_concept_code"] = "001"

    path = _csv(tmp_path / "strings.csv", local_mapping_registry, leading_zero)
    rows = _rowset(
        Builder(dataset),
        pd.DataFrame({"value": ["2", "1", "9", None]}),
        positions=[1, 0, 1, 2, 3],
    )
    column = rows.table.gender_source_value
    result = column.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="nhs",
        target_vocabularies="gender",
        target_column=field,
    )
    pd.testing.assert_series_equal(
        column.data.reset_index(drop=True),
        pd.Series(expected, dtype="string", name=column.name),
    )
    assert result["concept_id"].fillna(-1).tolist() == [8507, 8532, 8507, 0, -1]
    pd.testing.assert_frame_equal(column.resolution, result)


def test_translation_string_dtype_issue_retains_resolution(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    column = rows.table.gender_concept_id
    result = column.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    lineage = column.lineage
    column.map_from(
        "value",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        target_column="concept_name",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert column.data.tolist() == result["concept_name"].tolist()
    assert column.issues
    pd.testing.assert_frame_equal(column.resolution, result)
    pd.testing.assert_frame_equal(column.lineage, lineage)


def test_invalid_populated_target_does_not_fall_through(
    dataset, tmp_path, local_mapping_registry
):
    def wrong_domain(rows):
        for field in list(rows[0]):
            if field.startswith("gender_"):
                rows[0][field.replace("gender_", "nhs_", 1)] = rows[0][field]
        rows[0].update(
            nhs_concept_id="123456",
            nhs_concept_code="1",
            nhs_vocabulary_id="TEST",
            nhs_domain_id="Race",
        )

    path = _csv(tmp_path / "wrong-domain.csv", local_mapping_registry, wrong_domain)
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    column = rows.table.gender_concept_id
    with pytest.raises(VocabularyDomainError, match="expected domain"):
        column.map_from(
            "value",
            vocabulary_maps=path,
            target_vocabularies=("nhs", "gender"),
            source_vocabularies=("nhs", "gender"),
        )
    assert column.data.isna().all()
    assert column.resolution is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"source_vocabularies": None}, "source_vocabularies"),
        ({"source_vocabularies": []}, "source_vocabularies"),
        ({"source_vocabularies": ["absent"]}, "source_vocabularies"),
        ({"source_vocabularies": ["nhs"] * 2}, "source_vocabularies"),
        ({"target_vocabularies": None}, "target_vocabularies"),
        ({"target_vocabularies": []}, "target_vocabularies"),
        ({"target_vocabularies": ["absent"]}, "target_vocabularies"),
        ({"target_vocabularies": ["race"] * 2}, "target_vocabularies"),
        ({"target_column": "gender_concept_name"}, "target_column"),
    ],
)
def test_csv_option_errors(dataset, options, message):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["L"]}))
    options = {
        "source_vocabularies": "nhs",
        "target_vocabularies": "race",
        **options,
    }
    with pytest.raises(
        (TransformationInstructionError, VocabularySelectionError), match=message
    ):
        rows.table.race_concept_id.map_from(
            "value",
            vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
            **options,
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"source_vocabularies": "nhs"},
        {"target_vocabularies": "gender"},
    ],
)
def test_translation_requires_explicit_vocabularies(dataset, options):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["1"]}))
    column = rows.table.gender_concept_id
    before = column.data
    with pytest.raises(TypeError, match="required keyword-only"):
        column.map_from(
            "value",
            vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
            **options,
        )
    pd.testing.assert_series_equal(column.data, before)
    assert column.resolution is None
    assert column.lineage.empty
    resolver = VocabularyResolver.from_csv(PATH_MAPPINGS / "GENDER.csv", "gender")
    with pytest.raises(TypeError, match="required keyword-only"):
        resolver.resolve(pd.Series(["1"]), "gender", **options)


def test_csv_domain_rejection_and_leading_zero_codes(
    dataset, tmp_path, local_mapping_registry
):
    def codes(rows):
        rows[0]["nhs_concept_code"] = "01"

    path = _csv(tmp_path / "leading.csv", local_mapping_registry, codes)
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["01", "1"]}))
    result = rows.table.gender_concept_id.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert result["concept_id"].fillna(-1).tolist() == [8507, -1]
    with pytest.raises(VocabularyDomainError, match="expected domain"):
        rows.table.race_concept_id.map_from(
            "value",
            vocabulary_maps=path,
            target_vocabularies="gender",
            source_vocabularies=("nhs", "gender"),
        )
    resolver = VocabularyResolver.from_csv(
        path, "person.gender_concept_id", domains=("Gender",)
    )
    assert "sha256" in resolver.mapping_versions["person.gender_concept_id"]


def test_real_csv_whole_column_translation(dataset):
    builder = Builder(dataset, chunk_size=1)
    resolved = builder.person.gender_concept_id.map_from(
        "demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert len(resolved) == 20
    assert set(resolved["concept_id"].dropna()) <= {0, 8507, 8532}
    assert (
        builder.person.gender_concept_id.data.tolist()
        == resolved["concept_id"].tolist()
    )


def test_notebook_executes_in_order_without_changing_sources():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "test_builder.ipynb"
    if not path.is_file():
        pytest.skip("The local development notebook is not included in this checkout.")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    scope = {}
    before = None
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(path), "exec"), scope)
            if before is None:
                before = {
                    item.name: item.data.copy(deep=True) for item in scope["dataset"]
                }
    builder = scope["builder"]
    assert len(builder.get_decode("person")) == 20
    assert builder.person.birth_datetime.data.notna().all()
    assert builder.person.location_id.data.notna().all()
    assert builder.location.zip.data.is_unique
    assert len(builder.location.data) == 15
    assert len(builder.care_site.data) == 1
    assert builder.person.care_site_id.data.notna().all()
    assert builder.person.care_site_id.data.eq(1).all()
    assert builder.person.location_id.data.iloc[10:15].tolist() == (
        builder.person.location_id.data.iloc[:5].tolist()
    )
    assert builder.person.gender_concept_id.data.isin([0, 8507, 8532]).all()
    assert builder.person.race_concept_id.data.ne(0).all()
    assert builder.person.ethnicity_concept_id.data.eq(0).all()
    assert builder.to_result().report.checks_passed
    for item in scope["dataset"]:
        pd.testing.assert_frame_equal(item.data, before[item.name])


@pytest.mark.parametrize("size", [1, 2, 20])
def test_column_lineage_is_shared_positional_and_available_during_build(
    dataset, monkeypatch, size
):
    builder = Builder(dataset)
    source = pd.DataFrame(
        {
            "YEAR": [1980, 1981, 1982],
            "MONTH": [1, None, 3],
            "DAY": [2, 3, None],
            "GENDER": ["1", "2", "1"],
            "SITE": ["A", "B", "C"],
        },
        index=[99, 99, 99],
    )
    _chunks(builder, source, size, monkeypatch)
    builder.allocate_ids("person", 20)
    person = builder.person
    person.year_of_birth.copy_from("demographics.year")
    person.person_source_value.copy_from(
        ["demographics.site", "demographics.year"], separator="-"
    )
    person.birth_datetime.construct_datetime_from(
        "demographics.year",
        "demographics.month",
        "demographics.day",
        month_fallback=6,
        day_fallback=15,
    )
    person.gender_concept_id.map_from(
        "demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    person.ethnicity_concept_id.fill_with(0)
    person.race_concept_id.data = pd.Series([0, 0, 0])
    expected = pd.DataFrame(
        {
            "source_table": pd.Series(["demographics"] * 3, dtype="string"),
            "source_row": [0, 1, 2],
            "target_row": [0, 1, 2],
        }
    )
    columns = [
        person.person_id,
        person.year_of_birth,
        person.person_source_value,
        person.birth_datetime,
        person.gender_concept_id,
    ]
    for column in columns:
        pd.testing.assert_frame_equal(column.lineage, expected)
        assert column._lineage[0] is person.year_of_birth._lineage[0]
    assert person.person_id.data.tolist() == [21, 22, 23]
    assert person.ethnicity_concept_id.lineage.empty
    assert person.race_concept_id.lineage.empty
    assert person.location_id.lineage.empty
    block = person.year_of_birth._lineage[0]
    original_frame = type(block).frame
    calls = []

    def frame(mapping):
        calls.append(id(mapping))
        return original_frame(mapping)

    monkeypatch.setattr(type(block), "frame", frame)
    pd.testing.assert_frame_equal(person.lineage, expected)
    assert calls == [id(block)]
    pd.testing.assert_frame_equal(
        builder.lineage,
        person.lineage.assign(
            target_table=pd.Series("person", index=range(3), dtype="string")
        ),
    )
    detached = person.year_of_birth.lineage
    detached.loc[0, "source_row"] = 100
    pd.testing.assert_frame_equal(person.year_of_birth.lineage, expected)
    before = builder.lineage
    result = builder.to_result()
    pd.testing.assert_frame_equal(result.lineage, before)
    pd.testing.assert_frame_equal(builder.lineage, before)
    result.lineage.loc[0, "source_row"] = 100
    pd.testing.assert_frame_equal(builder.lineage, before)
    assert not hasattr(builder, "_column_lineage")
    assert not hasattr(builder, "_lineage")


def test_direct_writes_clear_only_their_column_lineage_after_validation(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    source = pd.DataFrame({"YEAR": [1980, 1981]})
    _chunks(builder, source, 1, monkeypatch)
    person = builder.person
    person.year_of_birth.copy_from("demographics.year")
    before = person.year_of_birth.lineage
    with pytest.raises(RowAlignmentError):
        person.year_of_birth.data = pd.Series([1980])
    pd.testing.assert_frame_equal(person.year_of_birth.lineage, before)
    person.year_of_birth.fill_with(1990)
    assert person.year_of_birth.lineage.empty
    assert not person.person_id.lineage.empty
    person.year_of_birth.copy_from("demographics.year")
    person.year_of_birth.data = person.year_of_birth.data
    assert person.year_of_birth.lineage.empty
    person.year_of_birth.copy_from("demographics.year")
    person.data = person.data
    assert person.lineage.empty
    assert builder.lineage.empty
    person.year_of_birth.copy_from("demographics.year")
    pd.testing.assert_frame_equal(person.year_of_birth.lineage, before)
    pd.testing.assert_frame_equal(person.lineage, before)


@pytest.mark.parametrize(
    "references,options",
    [
        ("demographics.value", {"separator": "-"}),
        ("demographics.value", {"null_policy": "skip"}),
        ("demographics.value", {"strip_time": 1}),
        ("demographics.value", {"unique_only": "yes"}),
        ("demographics.value", {"strip_time": True, "unique_only": True}),
        ("demographics.value", {"strip_time": True, "null_fallback": 1}),
        ("demographics.value", {"unique_only": True, "null_fallback": "missing"}),
        ("demographics.value", {"unique_only": True, "where_source": ""}),
        (
            "demographics.value",
            {"unique_only": True, "where_source_table": "demographics"},
        ),
        ("demographics.value", {"unique_only": True, "where_omop": "person_id=1"}),
        (["demographics.value"], {"unique_only": True}),
        (["demographics.value"], {"strip_time": True}),
        (["demographics.value"], {"null_fallback": ""}),
        (["demographics.value"], {"separator": 1}),
        (["demographics.value"], {"null_policy": "invalid"}),
        (["demographics.value", "DEMOGRAPHICS.VALUE"], {}),
        (["demographics.value", "diagnoses.value"], {}),
        ([], {}),
        ([""], {}),
        ([None], {}),
        ("", {}),
        (None, {}),
        (1, {}),
    ],
)
def test_copy_mode_errors_raise_before_reading_or_allocating(
    dataset, monkeypatch, references, options
):
    builder = Builder(dataset)
    column = builder.person.year_of_birth

    def no_read(*args, **kwargs):
        pytest.fail("Invalid copy options must fail before reading sources.")

    monkeypatch.setattr(builder, "iterate_source_chunks", no_read)
    with pytest.raises(TransformationInstructionError):
        column.copy_from(references, **options)
    assert builder.person.data.empty
    assert builder.lineage.empty
    assert builder._next_ids == {}
    assert not builder.issues


@pytest.mark.parametrize("keyword", ["transform", "transforms", "source_column"])
def test_copy_rejects_removed_keywords_without_changing_existing_data(dataset, keyword):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["A", "B"]}))
    column = rows.table.person_source_value
    column.copy_from("value")
    before, lineage = column.data, column.lineage
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        column.copy_from("value", **{keyword: lambda values: values})
    pd.testing.assert_series_equal(column.data, before)
    pd.testing.assert_frame_equal(column.lineage, lineage)


@pytest.mark.parametrize("references", [["a", "b"], ("a", "b"), ["a"]])
@pytest.mark.parametrize("separator", [None, "", "-"])
def test_copy_sequence_dispatch_and_separator_defaults(dataset, references, separator):
    source = pd.DataFrame({"a": ["A", "C"], "b": ["B", "D"]})
    rows = _rowset(Builder(dataset), source)
    column = rows.table.person_source_value
    options = {} if separator is None else {"separator": separator}
    column.copy_from(references, **options)
    joiner = separator or ""
    expected = [
        joiner.join(source.loc[i, list(references)]) for i in range(len(source))
    ]
    assert column.data.tolist() == expected
    pd.testing.assert_frame_equal(rows.source, source)


def test_empty_rowset_rejects_incompatible_copy_mode(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": pd.Series(dtype="string")}))
    with pytest.raises(TransformationInstructionError, match="single source"):
        rows.table.year_of_birth.copy_from(["value"], strip_time=True)
    with pytest.raises(TransformationInstructionError, match="date destination"):
        rows.table.year_of_birth.copy_from("value", strip_time=True)
    assert rows.data.empty


def test_failed_whole_column_operation_keeps_existing_lineage(dataset, monkeypatch):
    builder = Builder(dataset)
    source = pd.DataFrame({"YEAR": [1980, 1981]})
    _chunks(builder, source, 1, monkeypatch)
    column = builder.person.year_of_birth
    column.copy_from("demographics.year")
    before = builder.lineage
    old_block = column._lineage[0]
    source.loc[1, "YEAR"] = 1990
    with pytest.raises(RowAlignmentError):
        column.copy_from("demographics.year")
    pd.testing.assert_frame_equal(builder.lineage, before)
    assert column._lineage[0] is old_block


def test_submitted_column_lineage_uses_global_target_positions(dataset):
    builder = Builder(dataset)
    builder.allocate_ids("person", 20)
    for start, positions in [(50, [1, 0, 1]), (60, [0, 0])]:
        frame = pd.DataFrame({"VALUE": ["A", "B"]})
        chunk = FrameChunk(frame, start, start + 1, None, None, None, 1, None, 1)
        rows = builder.create_rowset(
            "demographics", chunk, "person", positions=positions
        )
        rows.table.person_source_value.copy_from("value")
        rows.table.gender_source_value.copy_from("value")
        rows.table.race_concept_id.fill_with(0)
        assert rows.table.person_source_value.lineage["target_row"].tolist() == list(
            range(len(positions))
        )
        builder.add_rowset(rows)
    person = builder.person
    expected = pd.DataFrame(
        {
            "source_table": pd.Series(["demographics"] * 5, dtype="string"),
            "source_row": [51, 50, 51, 60, 60],
            "target_row": list(range(5)),
        }
    )
    pd.testing.assert_frame_equal(person.person_source_value.lineage, expected)
    pd.testing.assert_frame_equal(person.gender_source_value.lineage, expected)
    assert person.race_concept_id.lineage.empty
    assert all(
        first is second
        for first, second in zip(
            person.person_source_value._lineage,
            person.gender_source_value._lineage,
            strict=True,
        )
    )
    before = builder.lineage
    result = builder.to_result()
    pd.testing.assert_frame_equal(result.lineage, before)
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


def test_raw_batches_have_no_inferred_lineage_but_offset_following_rowsets(dataset):
    builder = Builder(dataset)
    raw = _rowset(builder, pd.DataFrame({"VALUE": ["A", "B"]}))
    builder.add_batch("person", raw.data)
    assert builder.person.lineage.empty
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["C"]}))
    rows.table.person_source_value.copy_from("value")
    builder.add_rowset(rows)
    assert builder.person.person_source_value.lineage["target_row"].tolist() == [2]
    assert builder.person.person_source_value.lineage["source_row"].tolist() == [0]
    result = builder.to_result()
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


def test_repeated_rowset_branches_do_not_append_duplicate_rows(dataset, capsys):
    builder = Builder(dataset)
    for _ in range(2):
        rows = _rowset(builder, pd.DataFrame({"VALUE": ["A"]}))
        builder.add_rowset(rows)
    result = builder.to_result()
    assert len(result.tables["person"]) == 1
    assert not any(issue.code == "lineage_duplicate" for issue in result.report.issues)
    assert (
        "1 rows already mapped; overwrote 0 columns; appended 0 rows"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("target_row", 1, "lineage_target"),
        ("target_row", True, "lineage_target"),
        ("target_row", 0.5, "lineage_target"),
        ("source_row", -1, "lineage_source"),
        ("source_row", "invalid", "lineage_source"),
        ("target_table", "missing", "lineage_target"),
    ],
)
def test_lineage_output_checks_validate_positions(dataset, field, value, code):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["A"]}))
    builder.add_rowset(rows)
    result = builder.to_result()
    lineage = result.lineage.copy(deep=True)
    lineage[field] = pd.Series([value])
    issues = check_output(builder.schema, result.tables, result.crosswalks, lineage)
    assert code in {issue.code for issue in issues}


def test_flat_lineage_keeps_destination_tables_distinct(dataset):
    builder = Builder(dataset)
    assert list(builder.person.lineage) == [
        "source_table",
        "source_row",
        "target_row",
    ]
    assert list(builder.lineage) == [
        "source_table",
        "source_row",
        "target_row",
        "target_table",
    ]
    source = pd.DataFrame({"VALUE": ["A"]})
    chunk = FrameChunk(source, 4, 4, None, None, None, 1, None, 1)
    for table in ("person", "location"):
        rows = builder.create_rowset("demographics", chunk, table)
        rows.table[f"{table}_source_value"].copy_from("value")
        builder.add_rowset(rows)
        pd.testing.assert_frame_equal(
            builder[table].lineage, rows.table[f"{table}_source_value"].lineage
        )
    lineage = builder.lineage
    assert len(lineage) == 2
    assert set(lineage["target_table"]) == {"person", "location"}
    assert lineage["source_row"].tolist() == [4, 4]
    assert lineage["target_row"].tolist() == [0, 0]
    result = builder.to_result()
    pd.testing.assert_frame_equal(result.lineage, lineage)
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


def test_lineage_deduplicates_distinct_blocks_with_identical_links(dataset):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["A", "B"]}))
    column = rows.table.person_source_value
    column.copy_from("value")
    block = column._lineage[0]
    column._lineage = (
        type(block)(
            block.source_table, block.source_rows.copy(deep=True), block.target_start
        ),
    )
    assert column._lineage[0] is not rows.table.person_id._lineage[0]
    pd.testing.assert_frame_equal(rows.table.lineage, column.lineage)
    builder.add_rowset(rows)
    assert len(builder.person.lineage) == 2
    assert len(builder.to_result().lineage) == 2


@pytest.mark.parametrize(
    "source_table,source_row",
    [
        ("demographics", 1),
        ("diagnoses", 0),
    ],
)
def test_lineage_reports_multiple_establishing_sources_for_one_target(
    dataset, source_table, source_row
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["A"]}))
    builder.add_rowset(rows)
    result = builder.to_result()
    conflicting = result.lineage.copy(deep=True)
    conflicting["source_table"] = source_table
    conflicting["source_row"] = source_row
    lineage = pd.concat([result.lineage, conflicting], ignore_index=True)
    issues = check_output(builder.schema, result.tables, result.crosswalks, lineage)
    assert "lineage_source_conflict" in {issue.code for issue in issues}


@pytest.mark.parametrize("size", [1, 7, 100])
def test_same_omop_table_copy_after_unique_does_not_reread_source(
    dataset, monkeypatch, size
):
    builder = Builder(dataset, chunk_size=size)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    builder.location.location_id.save_decode(source_keys=["demographics.lsoa"])
    before = builder.location.zip.data
    expected_lineage = builder.location.zip.lineage
    next_ids = builder._next_ids.copy()

    def no_read(*args, **kwargs):
        pytest.fail("Same-table copying must not reread the dataset.")

    monkeypatch.setattr(builder, "iterate_source_chunks", no_read)
    builder.location.address_1.copy_from(" OMOP.LOCATION.ZIP ")
    assert len(builder.location.data) == 15
    assert builder.location.address_1.data.tolist() == before.tolist()
    pd.testing.assert_frame_equal(builder.location.address_1.lineage, expected_lineage)
    assert builder.location.address_1._lineage is builder.location.zip._lineage
    assert builder._next_ids == next_ids
    assert len(builder.to_result().lineage) == 15


@pytest.mark.parametrize("rowset_bound", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_same_omop_table_translate_preserves_lineage_and_resolution(
    dataset, monkeypatch, rowset_bound, configured
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"GENDER": ["1", "2", "9", None]})
    if rowset_bound:
        rows = _rowset(builder, frame, positions=[1, 0, 1, 2, 3])
        person = rows.table
        reference = "gender"
    else:
        _chunks(builder, frame, 2, monkeypatch)
        person = builder.person
        reference = "demographics.gender"
    person.gender_source_value.copy_from(reference)
    vocabulary = PATH_MAPPINGS / "GENDER.csv"
    if configured:
        vocabulary = VocabularyResolver.from_csv(
            PATH_MAPPINGS / "GENDER.csv",
            "person.gender_concept_id",
            domains=("Gender",),
        )
    expected = person.gender_source_value.lineage
    source_before = person.gender_source_value.data

    def no_read(*args, **kwargs):
        pytest.fail("Same-table translation must not reread the dataset.")

    monkeypatch.setattr(builder, "iterate_source_chunks", no_read)
    result = person.gender_concept_id.map_from(
        "omop.person.gender_source_value",
        vocabulary_maps=vocabulary,
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )
    assert result["concept_id"].fillna(-1).tolist() == (
        [8532, 8507, 8532, 0, -1] if rowset_bound else [8507, 8532, 0, -1]
    )
    pd.testing.assert_frame_equal(person.gender_concept_id.lineage, expected)
    pd.testing.assert_series_equal(person.gender_source_value.data, source_before)
    pd.testing.assert_frame_equal(person.gender_concept_id.resolution, result)
    result.loc[0, "concept_id"] = 0
    assert person.gender_concept_id.resolution["concept_id"].iloc[0] != 0
    person.gender_concept_id.copy_from("omop.person.gender_concept_id")
    assert person.gender_concept_id.resolution is None
    pd.testing.assert_frame_equal(person.gender_concept_id.lineage, expected)
    if rowset_bound:
        builder.add_rowset(rows)
        pd.testing.assert_frame_equal(
            builder.person.gender_concept_id.lineage, expected
        )


def test_same_omop_table_copy_fallback_and_atomic_failures(dataset):
    rows = _rowset(
        Builder(dataset),
        pd.DataFrame({"VALUE": ["1", None, "2"]}),
        positions=[2, 0, 2, 1],
    )
    person = rows.table
    person.gender_source_value.copy_from("value")
    person.year_of_birth.copy_from(
        "omop.person.gender_source_value",
        null_fallback=1980,
    )
    assert person.year_of_birth.data.tolist() == [2, 1, 2, 1980]
    expected = person.year_of_birth.lineage
    before = person.year_of_birth.data
    for options in ({"separator": "-"}, {"null_policy": "skip"}):
        with pytest.raises(TransformationInstructionError):
            person.year_of_birth.copy_from("omop.person.gender_source_value", **options)
        pd.testing.assert_series_equal(person.year_of_birth.data, before)
        pd.testing.assert_frame_equal(person.year_of_birth.lineage, expected)
    person.gender_source_value.copy_from(
        "omop.person.gender_source_value", null_fallback="9"
    )
    assert person.gender_source_value.data.tolist() == ["2", "1", "2", "9"]
    pd.testing.assert_frame_equal(person.gender_source_value.lineage, expected)


@pytest.mark.parametrize("translate", [False, True])
@pytest.mark.parametrize(
    "reference,error",
    [
        ("omop.location.zip", ValueError),
        ("omop.person.missing", KeyError),
        ("omop.person", ValueError),
        ("omop.person.gender_source_value.extra", ValueError),
        ("omop..gender_source_value", ValueError),
    ],
)
def test_invalid_omop_references_do_not_change_target(
    dataset, translate, reference, error
):
    rows = _rowset(Builder(dataset), pd.DataFrame({"GENDER": ["1"]}))
    target = rows.table.gender_concept_id
    target.map_from(
        "gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    before = target.data
    lineage = target.lineage
    resolution = target.resolution
    with pytest.raises((OMOPSchemaError, TransformationInstructionError)):
        if translate:
            target.map_from(
                reference,
                vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
                source_vocabularies=("nhs", "gender"),
                target_vocabularies=("nhs", "gender"),
            )
        else:
            target.copy_from(reference)
    pd.testing.assert_series_equal(target.data, before)
    pd.testing.assert_frame_equal(target.lineage, lineage)
    pd.testing.assert_frame_equal(target.resolution, resolution)


def test_omop_translation_failure_keeps_data_lineage_and_resolution(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"GENDER": ["1"]}))
    person = rows.table
    target = person.gender_concept_id
    target.map_from(
        "gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    person.gender_source_value.data = pd.Series(["5"])
    before = target.data
    lineage = target.lineage
    resolution = target.resolution
    with pytest.raises(VocabularyDomainError, match="expected domain"):
        target.map_from(
            "omop.person.gender_source_value",
            vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
            source_vocabularies=("nhs", "race"),
            target_vocabularies=("nhs", "race"),
        )
    pd.testing.assert_series_equal(target.data, before)
    pd.testing.assert_frame_equal(target.lineage, lineage)
    pd.testing.assert_frame_equal(target.resolution, resolution)


def test_omop_source_without_lineage_does_not_invent_external_links(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"VALUE": ["1"]}))
    person = rows.table
    person.gender_source_value.fill_with("1")
    person.person_source_value.copy_from("omop.person.gender_source_value")
    person.gender_concept_id.map_from(
        "omop.person.gender_source_value",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert person.person_source_value.data.tolist() == ["1"]
    assert person.gender_concept_id.data.tolist() == [8507]
    assert person.person_source_value.lineage.empty
    assert person.gender_concept_id.lineage.empty


@pytest.mark.parametrize("translate", [False, True])
def test_same_table_sources_respect_closed_builder_and_submitted_rowset(
    dataset, translate
):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"GENDER": ["1"]}))
    rows.table.gender_source_value.copy_from("gender")
    builder.add_rowset(rows)

    def build(column):
        if translate:
            column.map_from(
                "omop.person.gender_source_value",
                vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
                source_vocabularies=("nhs", "gender"),
                target_vocabularies=("nhs", "gender"),
            )
        else:
            column.copy_from("omop.person.gender_source_value")

    with pytest.raises(TransformationStateError, match="Submitted"):
        build(rows.table.gender_concept_id)
    with pytest.raises(TransformationStateError, match="pending batches"):
        build(builder.person.gender_concept_id)
    builder.finalise()
    with pytest.raises(TransformationStateError, match="assembled"):
        build(builder.person.gender_concept_id)


def test_same_table_copy_cannot_replace_primary_key(dataset):
    rows = _rowset(Builder(dataset), pd.DataFrame({"VALUE": ["2"]}))
    before = rows.table.person_id.data
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.person_id.copy_from("omop.person.person_id")
    pd.testing.assert_series_equal(rows.table.person_id.data, before)


@pytest.mark.parametrize(
    "source_keys",
    [
        "DEMOGRAPHICS.PATIENT_ID",
        ["demographics.patient_id"],
        ("demographics.patient_id",),
    ],
)
def test_decode_and_lookup_accept_scalar_or_sequence_source_keys(dataset, source_keys):
    builder = Builder(dataset, chunk_size=7)
    ids = builder.person.person_id.save_decode(source_keys=source_keys)
    assert len(ids) == 20
    pd.testing.assert_series_equal(
        builder.lookup_ids("person", source_keys=source_keys), ids
    )
    pd.testing.assert_series_equal(
        builder.person.person_id.save_decode(source_keys=source_keys), ids
    )


@pytest.mark.parametrize(
    "source_keys",
    [
        "demographics.lsoa",
        ["demographics.lsoa"],
        ("demographics.lsoa",),
    ],
)
def test_unique_decode_and_lookup_accept_scalar_or_sequence_source_keys(
    dataset, source_keys
):
    builder = Builder(dataset, chunk_size=7)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    ids = builder.location.location_id.save_decode(source_keys)
    assert len(ids) == 15
    linked = builder.lookup_ids("location", source_keys=source_keys)
    assert len(linked) == 20
    assert linked.iloc[10:15].tolist() == linked.iloc[:5].tolist()
    assert linked.nunique() == len(ids)


@pytest.mark.parametrize("source_keys", ["", " ", [], ()])
def test_decode_and_lookup_reject_empty_source_keys(dataset, source_keys):
    builder = Builder(dataset)
    with pytest.raises(TransformationInstructionError):
        builder.person.person_id.save_decode(source_keys=source_keys)
    with pytest.raises((DecodeError, TransformationInstructionError)):
        builder.lookup_ids("person", source_keys=source_keys)
    assert builder.person.data.empty


def test_restart_clears_unique_state_and_reuses_existing_column_objects(dataset):
    builder = Builder(dataset, chunk_size=7)
    location = builder.location
    zip_column = location.zip
    zip_column.copy_from("demographics.lsoa", unique_only=True)
    location.location_id.save_decode("demographics.lsoa")
    location.address_1.copy_from("omop.location.zip")
    expected = location.data
    assert builder.get_decode("location").size == 15
    location.restart()
    assert builder.location is location
    assert location.zip is zip_column
    pd.testing.assert_frame_equal(
        location.data, builder.schema.create_empty_table("location")
    )
    assert location.lineage.empty
    assert builder.lineage.empty
    for state in (
        builder._next_ids,
        builder._crosswalks,
        builder._crosswalk_columns,
        builder._column_sources,
        builder._source_hashes,
        builder._unique_keys,
    ):
        assert "location" not in state
    assert location._alignment is None
    with pytest.raises(UnresolvedDecodeKeyError, match="No crosswalk"):
        builder.get_decode("location")
    zip_column.copy_from("demographics.lsoa", unique_only=True)
    location.location_id.save_decode("demographics.lsoa")
    location.address_1.copy_from("omop.location.zip")
    pd.testing.assert_frame_equal(location.data, expected)
    assert location.location_id.data.iloc[0] == 1


def test_restart_clears_whole_column_resolution_and_can_change_source(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    source = pd.DataFrame({"GENDER": ["1", "2"]})
    _chunks(builder, source, 1, monkeypatch)
    person = builder.person
    person.gender_concept_id.map_from(
        "demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    assert person.gender_concept_id.resolution is not None
    person.restart()
    for column in person.columns.values():
        assert column.resolution is None
        assert column.lineage.empty
    source = pd.DataFrame({"LSOA": ["E1", "E2"]})
    chunk = FrameChunk(source, 0, 1, None, None, None, 1, None, 1)
    rows = builder.create_rowset("diagnoses", chunk, "person")
    rows.table.person_source_value.copy_from("lsoa")
    builder.add_rowset(rows)
    assert person.person_id.data.tolist() == [1, 2]
    assert person.person_source_value.data.tolist() == ["E1", "E2"]
    assert set(person.lineage["source_table"]) == {"diagnoses"}


def test_restart_discards_pending_batches_and_branch_checks(dataset):
    builder = Builder(dataset)
    source = pd.DataFrame({"VALUE": ["A"]})
    for _ in range(2):
        rows = _rowset(builder, source)
        rows.table.person_source_value.copy_from("value")
        builder.add_rowset(rows)
    assert len(builder._batches["person"]) == 1
    assert len(builder._rowset_branches) == 1
    builder.person.restart()
    assert not builder._batches["person"]
    assert not builder._rowset_branches
    rows = _rowset(builder, source)
    builder.add_rowset(rows)
    assert rows.data["person_id"].tolist() == [1]
    result = builder.to_result()
    assert len(result.tables["person"]) == 1
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


@pytest.mark.parametrize("submitted", [False, True])
def test_restart_invalidates_old_rowsets_without_invalidating_other_tables(
    dataset, submitted
):
    builder = Builder(dataset)
    source = pd.DataFrame({"VALUE": ["A"]})
    stale = _rowset(builder, source)
    chunk = FrameChunk(source, 0, 0, None, None, None, 1, None, 1)
    other = builder.create_rowset("demographics", chunk, "location")
    if submitted:
        builder.add_rowset(stale)
    builder.person.restart()
    with pytest.raises(TransformationStateError, match="restarted"):
        builder.add_rowset(stale)
    with pytest.raises(TransformationStateError, match="restarted|Submitted"):
        stale.table.gender_source_value.copy_from("value")
    other.table.location_source_value.copy_from("value")
    builder.add_rowset(other)
    assert builder.location.location_id.data.tolist() == [1]
    assert builder.person.data.empty
    fresh = _rowset(builder, source)
    fresh.table.person_source_value.copy_from("value")
    builder.add_rowset(fresh)
    assert builder.person.person_id.data.tolist() == [1]


def test_restart_leaves_dependants_and_other_table_state_unchanged(dataset):
    builder = Builder(dataset)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    builder.person.person_id.save_decode("demographics.patient_id")
    builder.person.location_id.data = builder.lookup_ids(
        "location", source_keys="demographics.lsoa"
    )
    person_data = builder.person.data
    person_lineage = builder.person.lineage
    person_crosswalk = builder.get_decode("person")
    counter = builder._next_ids["person"]
    builder.location.restart()
    pd.testing.assert_frame_equal(builder.person.data, person_data)
    pd.testing.assert_frame_equal(builder.person.lineage, person_lineage)
    pd.testing.assert_series_equal(builder.get_decode("person"), person_crosswalk)
    assert builder._next_ids["person"] == counter
    result = builder.to_result()
    assert any(
        issue.code == "foreign_key"
        and issue.table == "person"
        and issue.column == "location_id"
        for issue in result.report.issues
    )


@pytest.mark.parametrize("finish", ["assemble_tables", "finalise"])
def test_restart_rejects_closed_builder_without_changing_data(dataset, finish):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["A"]}))
    builder.add_rowset(rows)
    getattr(builder, finish)()
    before = builder.person.data
    lineage = builder.lineage
    with pytest.raises(TransformationStateError, match="assembled"):
        builder.person.restart()
    pd.testing.assert_frame_equal(builder.person.data, before)
    pd.testing.assert_frame_equal(builder.lineage, lineage)


def test_restart_rejects_rowset_table_and_resets_raw_id_namespace(dataset):
    builder = Builder(dataset)
    assert builder.allocate_ids("person", 3).tolist() == [1, 2, 3]
    builder.person.restart()
    assert builder.allocate_ids("person", 1).tolist() == [1]
    rows = _rowset(builder, pd.DataFrame({"VALUE": ["A"]}))
    with pytest.raises(TransformationStateError, match="Builder-owned"):
        rows.table.restart()
    rows.validate_alignment()
    builder.person.restart()
    builder.person.restart()
    assert builder.allocate_ids("person", 1).tolist() == [1]
    builder["cdm_source"].restart()
    assert builder["cdm_source"].data.empty


def test_get_decode_replaces_old_name_and_returns_detached_mapping(dataset):
    builder = Builder(dataset)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    assert not hasattr(builder, "get_crosswalk")
    decode = builder.get_decode("location.location_id")
    expected = builder.get_decode("location")
    pd.testing.assert_series_equal(decode, expected)
    decode.iloc[0] = 999
    pd.testing.assert_series_equal(builder.get_decode("location"), expected)
    result = builder.to_result()
    pd.testing.assert_series_equal(result.crosswalks["location"], expected)


@pytest.mark.parametrize("size", [1, 2, 20])
def test_datetime_year_fallback_across_chunks_is_missing_only(
    dataset, monkeypatch, size
):
    builder = Builder(dataset)
    source = pd.DataFrame(
        {
            "Y": [None, "2001", None, "2004"],
            "M": [2, None, 2, 2],
            "D": [29, None, None, 29],
        }
    )
    _chunks(builder, source, size, monkeypatch)
    before = source.copy(deep=True)
    column = builder.person.birth_datetime
    column.construct_datetime_from(
        "demographics.y",
        "demographics.m",
        "demographics.d",
        year_fallback=2000,
        month_fallback=6,
        day_fallback=15,
    )
    assert (
        column.data.tolist()
        == pd.to_datetime(
            [
                "2000-02-29",
                "2001-06-15",
                "2000-02-15",
                "2004-02-29",
            ]
        ).tolist()
    )
    assert column.lineage["source_row"].tolist() == [0, 1, 2, 3]
    pd.testing.assert_frame_equal(source, before)


def test_datetime_year_fallback_with_rowset_expansion(dataset):
    rows = _rowset(
        Builder(dataset),
        pd.DataFrame({"Y": [None, 2001]}),
        positions=[1, 0, 0],
    )
    column = rows.table.birth_datetime
    column.construct_datetime_from(
        "y",
        year_fallback=2000,
        month_fallback=1,
        day_fallback=1,
    )
    assert (
        column.data.tolist()
        == pd.to_datetime(
            [
                "2001-01-01",
                "2000-01-01",
                "2000-01-01",
            ]
        ).tolist()
    )
    assert column.lineage["source_row"].tolist() == [1, 0, 0]


@pytest.mark.parametrize("fallback", [0, 10000, True, 2000.5, "2000"])
def test_datetime_rejects_invalid_year_fallback(dataset, fallback):
    rows = _rowset(Builder(dataset), pd.DataFrame({"Y": [2000]}))
    with pytest.raises(TransformationInstructionError, match="year_fallback"):
        rows.table.birth_datetime.construct_datetime_from(
            "y",
            year_fallback=fallback,
            month_fallback=1,
            day_fallback=1,
        )
    assert rows.table.birth_datetime.data.isna().all()
    assert rows.table.birth_datetime.lineage.empty


@pytest.mark.parametrize(
    "year,month,day",
    [
        ("invalid", 1, 1),
        ("", 1, 1),
        (2000.5, 1, 1),
        (True, 1, 1),
        (0, 1, 1),
        (10000, 1, 1),
        (None, 13, 1),
        (None, 0, 1),
        (None, "invalid", 1),
        (None, 1, 32),
        (None, 2, 30),
    ],
)
def test_datetime_fallbacks_retain_invalid_supplied_components_as_issues(
    dataset, year, month, day
):
    rows = _rowset(
        Builder(dataset), pd.DataFrame({"Y": [year], "M": [month], "D": [day]})
    )
    column = rows.table.birth_datetime
    column.data = pd.Series(pd.to_datetime(["1999-01-01"]))
    column.construct_datetime_from(
        "y",
        "m",
        "d",
        year_fallback=2000,
        month_fallback=1,
        day_fallback=1,
    )
    assert column.data.iloc[0] == (2000 if year is None else year, month, day)
    assert column.issues
    assert column.lineage["source_row"].tolist() == [0]


def test_datetime_invalid_date_after_fallback_retains_attempted_date_and_lineage(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    source = pd.DataFrame({"Y": [2000, None], "M": [2, 2], "D": [28, 29]})
    _chunks(builder, source, 1, monkeypatch)
    column = builder.person.birth_datetime
    column.construct_datetime_from(
        "demographics.y",
        "demographics.m",
        "demographics.d",
        year_fallback=2000,
    )
    before = column.data
    lineage = column.lineage
    next_ids = builder._next_ids.copy()
    column.construct_datetime_from(
        "demographics.y",
        "demographics.m",
        "demographics.d",
        year_fallback=2001,
    )
    assert column.data.iloc[0] == before.iloc[0]
    assert column.data.iloc[1] == (2001, 2, 29)
    assert column.issues
    pd.testing.assert_frame_equal(column.lineage, lineage)
    assert builder._next_ids == next_ids


@pytest.mark.parametrize("size", [1, 7, 100])
@pytest.mark.parametrize("sequence", [False, True])
def test_build_from_decode_whole_columns_and_shared_locations(dataset, size, sequence):
    builder = Builder(dataset, chunk_size=size)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    builder.care_site.care_site_name.copy_from("demographics.sde", unique_only=True)
    before_location = builder.get_decode("location")
    before_care = builder.get_decode("care_site")
    location_key = ["demographics.lsoa"] if sequence else "demographics.lsoa"
    builder.person.location_id.decode_from(location_key, "location.location_id")
    builder.person.care_site_id.decode_from("demographics.sde", table="care_site")
    assert len(builder.person.data) == 20
    assert builder.person.location_id.data.nunique() == 15
    assert builder.person.location_id.data.iloc[10:15].tolist() == (
        builder.person.location_id.data.iloc[:5].tolist()
    )
    assert builder.person.care_site_id.data.eq(1).all()
    assert builder.person.location_id.lineage["source_row"].tolist() == list(range(20))
    pd.testing.assert_frame_equal(
        builder.person.location_id.lineage, builder.person.care_site_id.lineage
    )
    pd.testing.assert_series_equal(builder.get_decode("location"), before_location)
    pd.testing.assert_series_equal(builder.get_decode("care_site"), before_care)
    assert builder._next_ids["location"] == 16
    assert builder._next_ids["care_site"] == 2
    assert not dataset["demographics"].is_dataframe


@pytest.mark.parametrize("qualified", [False, True])
def test_build_from_decode_composite_rowset_keys_follow_expansion(dataset, qualified):
    builder = Builder(dataset)
    parent_keys = pd.DataFrame({"SDE": ["A", "B"], "PATIENT_ID": ["p", "p"]})
    builder.get_or_create_ids("person", parent_keys)
    source = pd.DataFrame({"SDE": ["B", "A"], "PATIENT_ID": ["p", "p"]}, index=[99, 99])
    chunk = FrameChunk(source, 50, 51, None, None, None, 1, None, 1)
    rows = builder.create_rowset(
        "diagnoses", chunk, "visit_occurrence", positions=[1, 0, 1]
    )
    keys = (
        ("DIAGNOSES.SDE", "diagnoses.patient_id")
        if qualified
        else ("sde", "patient_id")
    )
    rows.table.person_id.decode_from(table="person", source_keys=keys)
    assert rows.table.person_id.data.tolist() == [1, 2, 1]
    assert rows.table.person_id.lineage["source_row"].tolist() == [51, 50, 51]
    builder.add_rowset(rows)
    assert builder.visit_occurrence.person_id.data.tolist() == [1, 2, 1]


def test_build_from_decode_follows_unique_target_alignment(dataset):
    builder = Builder(dataset, chunk_size=7)
    builder.care_site.care_site_name.copy_from("demographics.sde", unique_only=True)
    builder.provider.provider_source_value.copy_from(
        "demographics.sde", unique_only=True
    )
    builder.provider.care_site_id.decode_from(
        table="care_site", source_keys="demographics.sde"
    )
    assert builder.provider.care_site_id.data.tolist() == [1]
    assert builder.provider.care_site_id.lineage["source_row"].tolist() == [0]
    assert len(builder.provider.data) == 1


@pytest.mark.parametrize("key", [None, "missing"])
def test_build_from_decode_late_chunk_failure_is_atomic(dataset, monkeypatch, key):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    source = pd.DataFrame({"LSOA": ["E1", key], "GENDER": ["1", "2"]})
    _chunks(builder, source, 1, monkeypatch)
    target = builder.person.gender_concept_id
    target.map_from(
        "demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    before = builder.person.data
    lineage = target.lineage
    resolution = target.resolution
    counters = builder._next_ids.copy()
    decode = builder.get_decode("location")
    with pytest.raises(
        (NullDecodeKeyError, UnresolvedDecodeKeyError), match="nulls|Unresolved"
    ):
        target.decode_from(table="location", source_keys="demographics.lsoa")
    pd.testing.assert_frame_equal(builder.person.data, before)
    pd.testing.assert_frame_equal(target.lineage, lineage)
    pd.testing.assert_frame_equal(target.resolution, resolution)
    pd.testing.assert_series_equal(builder.get_decode("location"), decode)
    assert builder._next_ids == counters


@pytest.mark.parametrize(
    "source_keys",
    [
        [],
        "",
        "demographics.other",
        ["demographics.lsoa", "diagnoses.lsoa"],
        ["demographics.lsoa", "DEMOGRAPHICS.LSOA"],
    ],
)
def test_build_from_decode_rejects_bad_source_keys(dataset, source_keys):
    builder = Builder(dataset)
    builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
    with pytest.raises((DecodeError, TransformationInstructionError)):
        builder.person.location_id.decode_from(source_keys, "location")
    assert builder.person.data.empty
    assert builder.person.lineage.empty
    assert "person" not in builder._next_ids


@pytest.mark.parametrize("size", [1, 3])
def test_build_from_decode_keeps_null_links_and_source_alignment(
    dataset, monkeypatch, size
):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    source = pd.DataFrame({"LSOA": [None, "E1", pd.NA]})
    _chunks(builder, source, size, monkeypatch)
    decode = builder.get_decode("location")
    builder.person.location_id.decode_from(
        "demographics.lsoa", "location", allow_nulls=True
    )
    pd.testing.assert_series_equal(
        builder.person.location_id.data.reset_index(drop=True),
        pd.Series([pd.NA, 1, pd.NA], dtype="Int64", name="location_id"),
    )
    assert builder.person.location_id.lineage["source_row"].tolist() == [0, 1, 2]
    pd.testing.assert_series_equal(builder.get_decode("location"), decode)


@pytest.mark.parametrize("all_null", [False, True])
def test_build_from_decode_null_composite_keys_follow_expanded_rows(dataset, all_null):
    builder = Builder(dataset)
    builder.get_or_create_ids(
        "care_site", pd.DataFrame({"SDE": ["A"], "PATIENT_ID": ["p"]})
    )
    source = pd.DataFrame(
        {"SDE": ["A", None, "A"], "PATIENT_ID": [None if all_null else "p", "p", None]},
        index=[99, 99, 99],
    )
    rows = builder.create_rowset(
        "demographics",
        FrameChunk(source, 50, 52, None, None, None, 1, None, 1),
        "person",
        positions=[2, 0, 1, 0],
    )
    rows.table.care_site_id.decode_from(
        ["sde", "patient_id"], "care_site", allow_nulls=True
    )
    assert rows.table.care_site_id.data.isna().tolist() == (
        [True] * 4 if all_null else [True, False, True, False]
    )
    assert rows.table.care_site_id.lineage["source_row"].tolist() == [52, 50, 51, 50]
    if not all_null:
        assert rows.table.care_site_id.data.dropna().tolist() == [1, 1]


def test_nullable_decode_does_not_hide_unresolved_or_misnamed_keys(dataset):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    rows = _rowset(builder, pd.DataFrame({"LSOA": [None, "missing"]}))
    before = rows.data
    with pytest.raises(UnresolvedDecodeKeyError, match="Unresolved"):
        rows.table.location_id.decode_from("lsoa", "location", allow_nulls=True)
    pd.testing.assert_frame_equal(rows.data, before)
    assert rows.table.location_id.lineage.empty
    empty_keys = _rowset(builder, pd.DataFrame({"OTHER": [None]}))
    with pytest.raises(DecodeError, match="uses"):
        empty_keys.table.location_id.decode_from("other", "location", allow_nulls=True)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_decode_allow_nulls_requires_bool(dataset, value):
    rows = _rowset(Builder(dataset), pd.DataFrame({"LSOA": [None]}))
    with pytest.raises(
        TransformationInstructionError, match="allow_nulls must be a bool"
    ):
        rows.table.location_id.decode_from("lsoa", "location", allow_nulls=value)


def test_build_from_decode_rejects_wrong_composite_key_order(dataset):
    builder = Builder(dataset)
    builder.get_or_create_ids(
        "care_site", pd.DataFrame({"SDE": ["A"], "PATIENT_ID": ["p"]})
    )
    rows = _rowset(builder, pd.DataFrame({"SDE": ["A"], "PATIENT_ID": ["p"]}))
    with pytest.raises(DecodeError, match="uses"):
        rows.table.care_site_id.decode_from(["patient_id", "sde"], "care_site")
    assert rows.table.care_site_id.data.isna().all()


def test_build_from_decode_clears_resolution_on_success_and_protects_primary_keys(
    dataset,
):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    rows = _rowset(builder, pd.DataFrame({"GENDER": ["1"], "LSOA": ["E1"]}))
    target = rows.table.gender_concept_id
    target.map_from(
        "gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies=("nhs", "gender"),
        target_vocabularies=("nhs", "gender"),
    )
    target.decode_from("lsoa", "location")
    assert target.data.tolist() == [1]
    assert target.resolution is None
    assert target.lineage["source_row"].tolist() == [0]
    before = rows.table.person_id.data
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.person_id.decode_from("lsoa", "location")
    pd.testing.assert_series_equal(rows.table.person_id.data, before)
    rows.table.birth_datetime.decode_from("lsoa", "location")
    assert rows.table.birth_datetime.data.tolist() == [1]
    assert rows.table.birth_datetime.issues
    assert rows.table.birth_datetime.lineage["source_row"].tolist() == [0]
    builder.add_rowset(rows)
    with pytest.raises(TransformationStateError, match="Submitted"):
        rows.table.location_id.decode_from("lsoa", "location")
    builder.finalise()
    with pytest.raises(TransformationStateError, match="assembled"):
        builder.person.location_id.decode_from("demographics.lsoa", "location")
