import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

from connectd.config import PATH_MAPPINGS, PATH_SYNTHETIC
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
)
from connectd.omop import Builder, OMOPColumn, helpers, transformation
from connectd.omop.results import check_output
from connectd.omop.rowset import Rowset
from connectd.omop.transformation import _allocate_ids


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    assert source.validate(feedback=False)
    return source


def test_public_toolbox_is_separate_from_private_helpers() -> None:
    assert transformation.__all__ == []
    for name in (
        "copy_from",
        "decode_from",
        "fill_with",
        "construct_datetime_from",
        "map_from",
        "save_decode",
    ):
        assert hasattr(OMOPColumn, name)
        assert not hasattr(helpers, name)


def test_build_api_is_a_clean_rename_without_legacy_aliases() -> None:
    for name in (
        "build_decode",
        "build_from_decode",
        "build_by_fill",
        "build_from_datetime_parts",
        "build_from_column_translate",
        "build_from_column_copy",
        "build_from_column_unique",
        "build_from_column_strip_time",
        "build_from_columns_combine",
    ):
        assert not hasattr(OMOPColumn, name)
    for name in (
        "generate_id",
        "copy_into_column",
        "combine_into_column",
        "copy_column",
        "combine_columns",
        "build_copy_column",
        "build_combine_columns",
        "save_decode",
    ):
        assert not hasattr(Builder, name)
        assert not hasattr(transformation, name)


def test_id_namespaces_and_builder_isolation(dataset: Dataset) -> None:
    first, second = Builder(dataset), Builder(dataset)
    assert first.allocate_ids("person", 3).tolist() == [1, 2, 3]
    assert first.allocate_ids("PERSON", 2).tolist() == [4, 5]
    assert first.allocate_ids("location", 2).tolist() == [1, 2]
    assert second.allocate_ids("person").tolist() == [1]
    assert first.allocate_ids("person", 0).empty
    with pytest.raises(TransformationInstructionError, match="non-vocabulary"):
        first.allocate_ids("concept")


@pytest.mark.parametrize(("start", "count"), [(0, 1), (1, -1), (True, 1), (1, 1.5)])
def test_invalid_id_requests(start: int, count: int) -> None:
    with pytest.raises(TransformationInstructionError):
        _allocate_ids(start, count)


def test_id_overflow() -> None:
    assert _allocate_ids(2**63 - 1, 1).tolist() == [2**63 - 1]
    with pytest.raises(ColumnConversionError):
        _allocate_ids(2**63 - 1, 2)


@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_crosswalk_reuses_entities_across_chunks(
    dataset: Dataset, chunk_size: int
) -> None:
    builder = Builder(dataset)
    keys = pd.DataFrame(
        {"SDE": ["A", "A", "B", "A", "B"], "PATIENT_ID": ["p", "q", "p", "p", "p"]},
        index=[9, 9, 1, 0, 9],
    )
    ids = pd.concat(
        [
            builder.get_or_create_ids("person", keys.iloc[start : start + chunk_size])
            for start in range(0, len(keys), chunk_size)
        ],
        ignore_index=True,
    )
    assert ids.tolist() == [1, 2, 3, 1, 3]
    assert builder.lookup_ids("person", keys).tolist() == ids.tolist()
    crosswalk = builder.get_decode("person")
    assert len(crosswalk) == 3
    crosswalk.iloc[0] = 999
    assert builder.lookup_ids("person", keys).iloc[0] == 1


def test_crosswalk_errors_and_empty_keys(dataset: Dataset) -> None:
    builder = Builder(dataset)
    assert builder.get_or_create_ids("location", pd.DataFrame({"LSOA": []})).empty
    assert builder.get_decode("location").empty
    keys = pd.DataFrame({"LSOA": ["E1", "E2"]})
    assert builder.get_or_create_ids("location", keys).tolist() == [1, 2]
    with pytest.raises(UnresolvedDecodeKeyError, match="Unresolved"):
        builder.lookup_ids("location", pd.DataFrame({"LSOA": ["E3"]}))
    with pytest.raises(NullDecodeKeyError, match="must not contain nulls"):
        builder.get_or_create_ids("location", pd.DataFrame({"LSOA": [None]}))
    with pytest.raises(DecodeError, match="uses"):
        builder.get_or_create_ids("location", pd.DataFrame({"other": ["E1"]}))
    with pytest.raises(UnresolvedDecodeKeyError, match="No crosswalk"):
        builder.get_decode("person")
    assert builder.allocate_ids("location").tolist() == [3]


def _chunk(frame: pd.DataFrame, start: int = 0) -> FrameChunk:
    return FrameChunk(
        frame, start, start + max(len(frame) - 1, 0), None, None, None, 1, None, 1
    )


def test_rowset_expansion_and_positional_lineage(dataset: Dataset) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"value": ["first", "second"]}, index=[10, 10])
    rows = builder.create_rowset(
        "diagnoses",
        _chunk(source, 50),
        "condition_occurrence",
        positions=[1, 0, 1],
        branches=["A", "A", "B"],
    )
    assert rows.data["condition_occurrence_id"].tolist() == [1, 2, 3]
    assert rows.lineage["source_row"].tolist() == [51, 50, 51]
    assert rows.lineage["source_position"].tolist() == [1, 0, 1]
    assert rows.lineage["mapping_branch"].tolist() == ["A", "A", "B"]
    builder.add_rowset(rows)
    builder.assemble_tables()
    assert len(builder.lineage) == 3
    source.iloc[0, 0] = "changed"
    assert rows.source.iloc[0, 0] == "first"
    assert "source_row" not in builder.tables["condition_occurrence"].data
    lineage = builder.lineage
    lineage.iloc[0, 1] = 999
    assert builder.lineage["source_row"].iloc[0] == 51
    with pytest.raises(TransformationStateError, match="created it"):
        Builder(dataset).add_rowset(rows)


@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_entity_rowsets_deduplicate_across_chunks(
    dataset: Dataset, chunk_size: int
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"LSOA": ["E1", "E2", "E1", "E3", "E2"]})
    for start in range(0, len(source), chunk_size):
        frame = source.iloc[start : start + chunk_size]
        rows = builder.create_entity_rowset(
            "demographics", _chunk(frame, start), "location", ["LSOA"]
        )
        builder.add_rowset(rows)
    result = builder.assemble_tables()["location"]
    assert result["location_id"].tolist() == [1, 2, 3]
    assert builder.lineage["source_row"].tolist() == [0, 1, 3]
    assert builder.lookup_ids("location", source).tolist() == [1, 2, 1, 3, 2]


def test_invalid_rowset_selection_and_branches(dataset: Dataset) -> None:
    builder = Builder(dataset)
    chunk = _chunk(pd.DataFrame({"value": ["a"]}))
    for positions in ([-1], [1], [True]):
        with pytest.raises(RowAlignmentError, match="positions"):
            builder.create_rowset(
                "diagnoses", chunk, "condition_occurrence", positions=positions
            )
    with pytest.raises(TransformationInstructionError, match="branch"):
        builder.create_rowset(
            "diagnoses",
            chunk,
            "condition_occurrence",
            positions=[0, 0],
            branches=["A", "A"],
        )
    rows = builder.create_rowset(
        "diagnoses", chunk, "condition_occurrence", positions=[0, 0]
    )
    assert rows.lineage["mapping_branch"].tolist() == ["0", "1"]
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table.condition_occurrence_id.data = pd.Series([999, 1000])
    builder.add_rowset(rows)


def test_helpers_follow_expanded_lineage_without_source_mutation(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame(
        {"SDE": ["A", "B"], "PATIENT": ["p", "q"], "YEAR": [1980, 1990]},
        index=[99, 99],
    )
    before = source.copy(deep=True)
    rows = builder.create_rowset(
        "demographics", _chunk(source), "person", positions=[1, 0, 1]
    )
    rows.table["YEAR_OF_BIRTH"].copy_from("year")
    rows.table["person_source_value"].copy_from(["SDE", "PATIENT"], separator="-")
    assert rows.data["year_of_birth"].tolist() == [1990, 1980, 1990]
    assert rows.data["person_source_value"].tolist() == ["B-q", "A-p", "B-q"]
    assert rows.data["person_id"].tolist() == [1, 2, 3]
    pd.testing.assert_frame_equal(source, before)


def test_combine_null_policies_are_explicit_and_atomic(dataset: Dataset) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame(
        {
            "a": ["A", None, "A", None],
            "b": [None, "B", "B", None],
            "c": ["C", None, None, None],
        }
    )
    rows = builder.create_rowset("demographics", _chunk(source), "person")
    with pytest.raises(TransformationInstructionError, match="null source components"):
        rows.table["person_source_value"].copy_from(["a", "b", "c"], separator="-")
    assert rows.data["person_source_value"].isna().all()
    rows.table["person_source_value"].copy_from(
        ["a", "b", "c"], separator="-", null_policy="propagate"
    )
    assert rows.data["person_source_value"].isna().all()
    rows.table["person_source_value"].copy_from(
        ["a", "b", "c"], separator="-", null_policy="skip"
    )
    assert rows.data["person_source_value"].iloc[:3].tolist() == ["A-C", "B", "A-B"]
    assert pd.isna(rows.data["person_source_value"].iloc[3])


def test_helper_failures_do_not_partially_assign(dataset: Dataset) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"year": ["invalid"], "hash": ["a" * 64]})
    rows = builder.create_rowset("demographics", _chunk(source), "person")
    rows.table["year_of_birth"].copy_from("year")
    rows.table["person_source_value"].copy_from("hash")
    assert rows.table.year_of_birth.issues
    assert rows.table.person_source_value.issues
    before = rows.data.copy(deep=True)
    with pytest.raises(TransformationInstructionError, match="Source column"):
        rows.table["year_of_birth"].copy_from("unknown")
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP column"):
        rows.table["unknown"].copy_from("year")
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        rows.table["person_id"].copy_from("year")
    with pytest.raises(TransformationInstructionError, match="null policy"):
        rows.table["person_source_value"].copy_from(["year"], null_policy="unknown")
    pd.testing.assert_frame_equal(rows.data, before)


def test_copy_nulls_dates_and_precision_guards(dataset: Dataset) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame(
        {"when": pd.to_datetime(["2020-01-02", None]), "number": [1.5, None]}
    )
    rows = builder.create_rowset("lab_tests", _chunk(source), "measurement")
    rows.table["measurement_date"].copy_from("when")
    rows.table["value_as_number"].copy_from("number")
    assert str(rows.data["measurement_date"].dtype) == "datetime64[ns]"
    assert rows.data["measurement_date"].isna().tolist() == [False, True]
    assert rows.data["value_as_number"].iloc[0] == 1.5
    rows.source.loc[0, "when"] = pd.Timestamp("2020-01-02 12:00")
    rows.table["measurement_date"].copy_from("when")
    assert rows.table.measurement_date.data.iloc[0] == pd.Timestamp("2020-01-02 12:00")
    assert rows.table.measurement_date.issues
    rows.source["number"] = pd.Series([2**53 + 1, None], dtype="Int64")
    rows.table["value_as_number"].copy_from("number")
    assert rows.table.value_as_number.data.iloc[0] == 2**53 + 1
    assert rows.table.value_as_number.issues


@pytest.mark.parametrize(
    ("values", "table", "column", "expected", "dtype"),
    [
        (
            pd.Series(["1980", None, "1.98e3", "1980.0"]),
            "person",
            "year_of_birth",
            [1980, None, 1980, 1980],
            "Int64",
        ),
        (
            pd.Series(["1980", 1990, None, 2000.0], dtype="object"),
            "person",
            "year_of_birth",
            [1980, 1990, None, 2000],
            "Int64",
        ),
        (
            pd.Series([1980.0, float("nan")]),
            "person",
            "year_of_birth",
            [1980, None],
            "Int64",
        ),
        (
            pd.Series([2**63 - 1, pd.NA], dtype="Int64"),
            "person",
            "year_of_birth",
            [2**63 - 1, None],
            "Int64",
        ),
        (
            pd.Series(["0.1", None, "1e2"]),
            "measurement",
            "value_as_number",
            [0.1, None, 100.0],
            "Float64",
        ),
        (
            pd.Series([123.4, float("nan")], dtype="float32"),
            "measurement",
            "value_as_number",
            [float(pd.Series([123.4], dtype="float32").iloc[0]), None],
            "Float64",
        ),
        (
            pd.Series([1, pd.NA, 2], dtype="Int64"),
            "person",
            "gender_source_value",
            ["1", None, "2"],
            "string",
        ),
        (
            pd.Series(["male", 2, None], dtype="object"),
            "person",
            "gender_source_value",
            ["male", "2", None],
            "string",
        ),
        (
            pd.Series(["2020-01-02", None]),
            "measurement",
            "measurement_date",
            [pd.Timestamp("2020-01-02"), None],
            "datetime64[ns]",
        ),
        (
            pd.Series(["2020-01-02T12:34:56", None]),
            "measurement",
            "measurement_datetime",
            [pd.Timestamp("2020-01-02 12:34:56"), None],
            "datetime64[ns]",
        ),
    ],
)
def test_copy_automatically_converts_to_schema_without_mutating_source(
    dataset: Dataset,
    values: pd.Series,
    table: str,
    column: str,
    expected: list[object],
    dtype: str,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"value": values})
    before = source.copy(deep=True)
    rows = builder.create_rowset("lab_tests", _chunk(source), table)
    rows.table[f"{table.upper()}.{column.upper()}"].copy_from("LAB_TESTS.VALUE")
    pd.testing.assert_series_equal(
        rows.data[column], pd.Series(expected, dtype=dtype, name=column)
    )
    pd.testing.assert_frame_equal(source, before)
    pd.testing.assert_frame_equal(rows.source, before)


@pytest.mark.parametrize(
    ("values", "table", "column"),
    [
        (["1980.5"], "person", "year_of_birth"),
        ([1980.5], "person", "year_of_birth"),
        ([str(2**63)], "person", "year_of_birth"),
        ([str(-(2**63) - 1)], "person", "year_of_birth"),
        ([True], "person", "year_of_birth"),
        (["1980", True], "person", "year_of_birth"),
        ([""], "person", "year_of_birth"),
        (["invalid"], "measurement", "value_as_number"),
        (["NaN"], "measurement", "value_as_number"),
        (["Infinity"], "measurement", "value_as_number"),
        (["1e400"], "measurement", "value_as_number"),
        (["1e-400"], "measurement", "value_as_number"),
        ([str(2**53 + 1)], "measurement", "value_as_number"),
        ([True], "measurement", "value_as_number"),
        (["01/02/2020"], "measurement", "measurement_date"),
        (["2020-02"], "measurement", "measurement_date"),
        (["2020-02-30"], "measurement", "measurement_date"),
        ([123], "measurement", "measurement_datetime"),
        (["2020-01-02T12:00:00"], "measurement", "measurement_date"),
        (["2020-01-02T12:00:00+01:00"], "measurement", "measurement_datetime"),
        ([pd.Timestamp("2020-01-02", tz="UTC")], "measurement", "measurement_datetime"),
        ([{"key": "value"}], "person", "person_source_value"),
    ],
)
def test_automatic_conversion_retains_invalid_or_lossy_values_with_issues(
    dataset: Dataset,
    values: list[object],
    table: str,
    column: str,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"value": values})
    rows = builder.create_rowset("lab_tests", _chunk(source), table)
    rows.table[column].copy_from("value")
    assert rows.table[column].issues
    assert rows.table[column].data.notna().tolist() == source["value"].notna().tolist()


def test_automatic_copy_preserves_nulls_and_exact_integer_boundaries(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame(
        {
            "empty": pd.Series([None, None, None], dtype="object"),
            "integer": [str(-(2**63)), str(2**63 - 1), None],
        }
    )
    rows = builder.create_rowset("demographics", _chunk(source), "person")
    for column in ["year_of_birth", "birth_datetime", "person_source_value"]:
        rows.table[column].copy_from("empty")
        assert rows.data[column].isna().all()
    rows.table["year_of_birth"].copy_from("integer")
    assert rows.data["year_of_birth"].iloc[:2].tolist() == [-(2**63), 2**63 - 1]


def test_copy_preserves_untransformed_invalid_values(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": ["  year:1980", None]})
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda table: iter([_chunk(frame)])
    )
    builder["person"]["year_of_birth"].copy_from(
        "demographics.value",
    )
    assert builder.person.year_of_birth.data.iloc[0] == "  year:1980"
    assert pd.isna(builder.person.year_of_birth.data.iloc[1])
    assert builder.person.year_of_birth.issues
    assert frame["value"].iloc[0] == "  year:1980"


def test_whole_column_numeric_conversion_failure_in_later_chunk_is_retained(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = Builder(dataset, chunk_size=1)
    frame = pd.DataFrame({"year": ["1980", "1980.5"]})
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda table: iter([_chunk(frame.iloc[:1]), _chunk(frame.iloc[1:], 1)]),
    )
    builder["person"]["person_source_value"].copy_from("demographics.year")
    builder["person"]["year_of_birth"].copy_from("demographics.year")
    assert builder.person.year_of_birth.data.tolist() == [1980, "1980.5"]
    assert builder.person.year_of_birth.issues
    assert builder.allocate_ids("person").tolist() == [3]


def _complete_person(rows: Rowset) -> None:
    for column in ["gender_concept_id", "race_concept_id", "ethnicity_concept_id"]:
        rows.table[column].data = pd.Series([0] * len(rows.data), dtype="Int64")
    rows.table["year_of_birth"].data = pd.Series([1980] * len(rows.data), dtype="Int64")


def test_ethnicity_zero_mappings_do_not_create_required_null_issues(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    rows = builder.create_entity_rowset(
        "demographics",
        _chunk(
            pd.DataFrame(
                {
                    "SDE": ["A", "A", "A", "A"],
                    "PATIENT_ID": ["p1", "p2", "p3", "p4"],
                    "ETHNICITY": ["S", "Z", "99", "A"],
                }
            )
        ),
        "person",
        ["SDE", "PATIENT_ID"],
    )
    race_concept_id = rows.table.race_concept_id
    race_concept_id.map_from(
        "demographics.ETHNICITY",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies="nhs",
        target_vocabularies="race",
        enforce_standard_vocabularies=True,
    )
    race_source_concept_id = rows.table.race_source_concept_id
    race_source_concept_id.map_from(
        "demographics.ETHNICITY",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies="nhs",
        target_vocabularies="nhs",
        target_column="concept_id",
    )

    assert race_concept_id.data.tolist() == [0, 0, 0, 8527]
    assert not race_concept_id.issues
    assert race_source_concept_id.data.tolist() == [0, 0, 0, 700385]
    assert not race_source_concept_id.issues


def test_finalise_distinguishes_successful_checks_from_complete_etl(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    rows = builder.create_entity_rowset(
        "demographics",
        _chunk(pd.DataFrame({"SDE": ["A"], "PATIENT_ID": ["p"]})),
        "person",
        ["SDE", "PATIENT_ID"],
    )
    _complete_person(rows)
    builder.add_rowset(rows)
    period = builder.create_rowset(
        "demographics",
        _chunk(pd.DataFrame({"SDE": ["A"], "PATIENT_ID": ["p"]})),
        "observation_period",
    )
    period.table.person_id.data = builder.person.person_id.data
    period.table.observation_period_start_date.data = pd.Series(
        pd.to_datetime(["2020-01-01"])
    )
    period.table.observation_period_end_date.data = pd.Series(
        pd.to_datetime(["2020-12-31"])
    )
    period.table.period_type_concept_id.data = pd.Series([0], dtype="Int64")
    builder.add_rowset(period)
    result = builder.to_result()
    assert result.report.checks_passed
    assert result.report.status == "incomplete"
    assert result.report.complete is False
    assert result.report.output_mode == "scaffold"
    assert result.report.schema_provenance["release"] == "v5.5.0"
    assert result.report.row_counts["person"] == 1
    assert result.report.terminology_versions == {}
    assert result.report.mapping_versions == {}
    assert "concept_domains_and_standardness" in result.report.checks_not_performed
    result.tables["person"].loc[0, "person_id"] = 999
    assert builder.tables["person"].data["person_id"].iloc[0] == 1
    with pytest.raises(NotImplementedError):
        builder.build()


def test_finalise_empty_scaffold_is_never_complete(dataset: Dataset) -> None:
    report = Builder(dataset).to_result().report
    assert report.status == "issues"
    assert not report.checks_passed
    assert {
        issue.table for issue in report.issues if issue.code == "required_table"
    } == {"person", "observation_period"}
    assert not report.complete


def test_output_checks_report_missing_required_tables(dataset: Dataset) -> None:
    builder = Builder(dataset)
    tables = builder.schema.create_empty_tables()
    tables.pop("observation_period")

    issues = check_output(builder.schema, tables, {}, builder.lineage)

    missing = [issue for issue in issues if issue.code == "required_table"]
    assert [(issue.table, issue.message) for issue in missing] == [
        ("person", "Required table contains no rows."),
        ("observation_period", "Required table is missing."),
    ]


def test_output_checks_report_all_issues_without_correcting_data(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"SDE": ["A", "B"], "PATIENT_ID": ["p", "q"]})
    rows = builder.create_entity_rowset(
        "demographics", _chunk(source), "person", ["SDE", "PATIENT_ID"]
    )
    rows.table["person_source_value"].data = pd.Series(["x" * 51, "ok"], dtype="string")
    rows.table["location_id"].data = pd.Series([99, pd.NA], dtype="Int64")
    builder.add_rowset(rows)
    builder.add_batch("person", rows.data.iloc[:1])
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    result = builder.to_result()
    report = result.report
    assert report.status == "issues"
    assert not report.checks_passed
    assert {"required", "foreign_key", "primary_key", "crosswalk"}.issubset(
        {issue.code for issue in report.issues}
    )
    result.tables["person"]["person_source_value"] = pd.Series(
        ["x" * 51, "ok", "x" * 51], dtype="string"
    )
    issues = check_output(
        builder.schema, result.tables, result.crosswalks, result.lineage
    )
    length = next(issue for issue in issues if issue.code == "length")
    assert length.rows == (0, 2)
    assert builder.person.person_source_value.data.tolist() == [
        "x" * 51,
        "ok",
        "x" * 51,
    ]


def test_output_checks_catch_post_assembly_mutation_and_duplicate_lineage(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "demographics", _chunk(pd.DataFrame({"a": ["x"]})), "person"
    )
    _complete_person(rows)
    rows.table.person_source_value.copy_from("a")
    builder.add_rowset(rows)
    builder.add_rowset(rows)
    assert len(builder.person.data) == 1
    builder.assemble_tables()
    with pytest.raises(TransformationStateError, match="assembled"):
        builder.person.person_id.data = pd.Series([9], dtype="Int64")
    result = builder.to_result()
    tables = dict(result.tables)
    tables["person"] = pd.concat([tables["person"]] * 2, ignore_index=True)
    tables["person"]["person_id"] = pd.Series([9, 9], dtype="int64")
    lineage = pd.concat([result.lineage] * 2, ignore_index=True)
    lineage["target_row"] = len(tables["person"])
    issues = check_output(builder.schema, tables, result.crosswalks, lineage)
    assert {"dtype", "primary_key", "lineage_duplicate", "lineage_target"}.issubset(
        {issue.code for issue in issues}
    )


def test_date_and_missing_column_checks_are_actionable(dataset: Dataset) -> None:
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "demographics", _chunk(pd.DataFrame({"a": ["x"]})), "observation_period"
    )
    rows.table["observation_period_start_date"].data = pd.Series(
        pd.to_datetime(["2020-01-02 12:00"])
    )
    builder.add_rowset(rows)
    builder.assemble_tables()
    result = builder.to_result()
    result.tables["person"].drop(columns=["person_id"], inplace=True)
    result.tables["observation_period"]["observation_period_start_date"] = pd.Series(
        pd.to_datetime(["2020-01-02 12:00"])
    )
    issues = check_output(
        builder.schema, result.tables, result.crosswalks, result.lineage
    )
    assert {"date_only", "columns"}.issubset({issue.code for issue in issues})


def test_pipeline_is_invariant_to_chunk_size_and_keeps_source_unchanged(
    dataset: Dataset,
) -> None:
    source = pd.DataFrame(
        {
            "SDE": ["A", "A", "B", "A", "B"],
            "PATIENT_ID": ["p", "q", "p", "p", "p"],
            "LSOA": ["E1", "E2", "E1", "E1", "E1"],
        },
        index=[5, 5, 0, 0, 5],
    )
    before = source.copy(deep=True)
    reference = None
    for chunk_size in [1, 2, 5]:
        builder = Builder(dataset)
        for start in range(0, len(source), chunk_size):
            frame = source.iloc[start : start + chunk_size]
            chunk = _chunk(frame, start)
            locations = builder.create_entity_rowset(
                "demographics", chunk, "location", ["LSOA"]
            )
            locations.table["location_source_value"].copy_from("LSOA")
            builder.add_rowset(locations)
            people = builder.create_entity_rowset(
                "demographics", chunk, "person", ["SDE", "PATIENT_ID"]
            )
            _complete_person(people)
            people.source["LOCATION_ID"] = builder.lookup_ids(
                "location", frame[["LSOA"]]
            ).array
            people.table["location_id"].copy_from("LOCATION_ID")
            people.table["person_source_value"].copy_from(
                ["SDE", "PATIENT_ID"], separator="-"
            )
            builder.add_rowset(people)
        result = builder.to_result()
        assert {(issue.code, issue.table) for issue in result.report.issues} == {
            ("required_table", "observation_period")
        }
        assert not result.report.complete
        if reference is None:
            reference = result
        else:
            for name in result.tables:
                pd.testing.assert_frame_equal(
                    result.tables[name], reference.tables[name]
                )
            pd.testing.assert_frame_equal(
                result.lineage.sort_values(["target_table", "target_row"]).reset_index(
                    drop=True
                ),
                reference.lineage.sort_values(
                    ["target_table", "target_row"]
                ).reset_index(drop=True),
            )
    pd.testing.assert_frame_equal(source, before)


def test_expanded_clinical_rows_inherit_the_correct_patient_and_date(
    dataset: Dataset,
) -> None:
    source = pd.DataFrame(
        {
            "patient": pd.Series([10, 20], dtype="Int64"),
            "when": pd.to_datetime(["2020-01-01", "2020-02-02"]),
        },
    )
    source.index = [7, 7]
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "diagnoses",
        _chunk(source, 100),
        "condition_occurrence",
        positions=[1, 0, 1],
        branches=["mapped-A", "mapped-A", "mapped-B"],
    )
    rows.table["person_id"].copy_from("patient")
    rows.table["condition_start_date"].copy_from("when")
    assert rows.data["person_id"].tolist() == [20, 10, 20]
    assert rows.data["condition_start_date"].tolist() == [
        pd.Timestamp("2020-02-02"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-02-02"),
    ]
    assert rows.data["condition_occurrence_id"].tolist() == [1, 2, 3]
    assert rows.lineage["source_row"].tolist() == [101, 100, 101]


def test_helpers_retain_integer_overflow_but_reject_damaged_alignment(
    dataset: Dataset,
) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame({"value": pd.Series([2**63], dtype="uint64")})
    rows = builder.create_rowset("demographics", _chunk(source), "person")
    rows.table["year_of_birth"].copy_from("value")
    assert rows.table.year_of_birth.issues
    rows.lineage.loc[0, "source_position"] = 99
    with pytest.raises(RowAlignmentError, match="invalid source positions"):
        rows.table["year_of_birth"].copy_from("value")
    assert rows.data["year_of_birth"].tolist() == [2**63]


@pytest.fixture(scope="module", params=[False, True], ids=["path", "imported"])
def whole_dataset(request: pytest.FixtureRequest) -> Dataset:
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=request.param)
    assert source.validate(feedback=False)
    return source


@pytest.mark.parametrize("chunk_size", [1, 3, 100])
def test_whole_column_person_pipeline(whole_dataset: Dataset, chunk_size: int) -> None:
    builder = Builder(whole_dataset, chunk_size=chunk_size)
    chunks = list(builder.iterate_source_chunks("demographics"))
    item = whole_dataset.get("demographics")
    assert item is not None
    if item.is_path:
        assert all(len(chunk.df) <= chunk_size for chunk in chunks)
    else:
        assert len(chunks) == 1
    source = pd.concat([chunk.df for chunk in chunks], ignore_index=True)
    builder["person"]["person_source_value"].copy_from(
        ["demographics.SDE", "demographics.PATIENT_ID"], separator="-"
    )
    before_ids = builder.tables["person"].data["person_id"].copy()
    ids = builder["person"]["person_id"].save_decode(
        source_keys=["demographics.SDE", "demographics.PATIENT_ID"]
    )
    pd.testing.assert_series_equal(ids, before_ids)
    for component in ["year", "month", "day"]:
        builder[(f"person.{component}_of_birth").split(".")[0]][
            (f"person.{component}_of_birth").split(".")[1]
        ].copy_from(f"demographics.{component.upper()}_OF_BIRTH")
    builder["person"]["gender_source_value"].copy_from("demographics.GENDER")
    builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    assert builder["person"]["person_id"].save_decode().tolist() == ids.tolist()
    result = builder.to_result()
    person = result.tables["person"]
    assert (
        person["person_source_value"].tolist()
        == (
            source["SDE"].astype("string") + "-" + source["PATIENT_ID"].astype("string")
        ).tolist()
    )
    assert (
        person["year_of_birth"].tolist()
        == source["YEAR_OF_BIRTH"].astype("Int64").tolist()
    )
    assert (
        person["gender_source_value"].tolist()
        == source["GENDER"].astype("string").tolist()
    )
    person_lineage = result.lineage.loc[result.lineage["target_table"].eq("person")]
    assert len(person) == len(source) == len(person_lineage)
    assert person_lineage["source_row"].tolist() == list(range(len(source)))
    assert (
        builder.lookup_ids("person", source[["SDE", "PATIENT_ID"]]).tolist()
        == ids.tolist()
    )
    assert not any(issue.code.startswith("lineage") for issue in result.report.issues)
    assert not result.report.complete
    after = pd.concat(
        [chunk.df for chunk in builder.iterate_source_chunks("demographics")],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(source, after)
    with pytest.raises(TransformationStateError, match="assembled"):
        builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")


def test_whole_column_ids_can_establish_rows(dataset: Dataset) -> None:
    builder = Builder(dataset, chunk_size=2)
    ids = builder["PERSON"]["PERSON_ID"].save_decode(
        source_keys=["demographics.SDE", "demographics.PATIENT_ID"]
    )
    assert ids.tolist() == list(range(1, len(ids) + 1))
    assert len(builder.get_decode("person")) == len(ids)
    ids.iloc[0] = 999
    assert builder.tables["person"].data["person_id"].iloc[0] == 1
    builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    assert builder.allocate_ids("person").tolist() == [len(ids) + 1]
    assert len(builder.assemble_tables()["person"]) == len(ids)


def test_whole_column_failures_are_atomic(dataset: Dataset, monkeypatch) -> None:
    builder = Builder(dataset, chunk_size=1)
    original = builder.iterate_source_chunks

    def broken_chunks(name):
        for i, chunk in enumerate(original(name)):
            yield chunk if i == 0 else chunk._replace(start=99)

    with monkeypatch.context() as patch:
        patch.setattr(builder, "iterate_source_chunks", broken_chunks)
        with pytest.raises(RowAlignmentError):
            builder["person"]["ethnicity_source_value"].copy_from(
                "demographics.ETHNICITY"
            )
    assert builder.tables["person"].data.empty
    assert builder.allocate_ids("person").tolist() == [1]
    builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    before = builder.tables["person"].data.copy(deep=True)
    with monkeypatch.context() as patch:
        patch.setattr(builder, "iterate_source_chunks", broken_chunks)
        with pytest.raises(RowAlignmentError):
            builder["person"]["year_of_birth"].copy_from("demographics.PATIENT_ID")
    pd.testing.assert_frame_equal(builder.tables["person"].data, before)


def test_whole_column_alignment_and_batch_guards(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(dataset)
    builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    before = builder.tables["person"].data.copy(deep=True)
    builder["person"]["ethnicity_source_value"].copy_from("diagnoses.PATIENT_ID")
    pd.testing.assert_frame_equal(
        builder.tables["person"].data.iloc[: len(before)], before
    )
    assert len(builder.tables["person"].data) > len(before)
    assert builder["person"]["person_id"].data.is_unique
    before = builder.tables["person"].data.copy(deep=True)
    with pytest.raises(TransformationStateError, match="mix"):
        builder.add_batch("person", before)
    original = list(builder.iterate_source_chunks("demographics"))
    changed = original[0].df.iloc[::-1].copy()
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda table: iter([original[0]._replace(df=changed)]),
    )
    with pytest.raises(RowAlignmentError, match="Source rows changed"):
        builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    pd.testing.assert_frame_equal(builder.tables["person"].data, before)
    other = Builder(dataset)
    other.add_batch("person", before)
    with pytest.raises(TransformationStateError, match="mix"):
        other["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")


def test_whole_column_duplicate_keys_fail_without_allocating(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(dataset, chunk_size=1)
    frame = pd.DataFrame({"SDE": ["A", "A"], "PATIENT_ID": ["p", "p"]})
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda table: iter([_chunk(frame.iloc[:1]), _chunk(frame.iloc[1:], 1)]),
    )
    with pytest.raises(DecodeError, match="must be unique"):
        builder["person"]["person_id"].save_decode(
            source_keys=["demographics.SDE", "demographics.PATIENT_ID"]
        )
    assert builder.tables["person"].data.empty
    with pytest.raises(UnresolvedDecodeKeyError, match="No crosswalk"):
        builder.get_decode("person")
    assert builder.allocate_ids("person").tolist() == [1]


def test_whole_column_empty_sources_and_argument_guards(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(dataset)
    monkeypatch.setattr(builder, "iterate_source_chunks", lambda table: iter([]))
    builder["person"]["ethnicity_source_value"].copy_from("demographics.ETHNICITY")
    assert (
        builder["person"]["person_id"]
        .save_decode(source_keys=["demographics.SDE", "demographics.PATIENT_ID"])
        .empty
    )
    assert builder.get_decode("person").empty
    with pytest.raises(TransformationInstructionError, match="Primary keys"):
        builder["person"]["person_id"].copy_from("demographics.PATIENT_ID")
    with pytest.raises(TransformationInstructionError, match="Unknown combine"):
        builder["person"]["person_source_value"].copy_from(
            ["demographics.SDE"], null_policy="invalid"
        )
    with pytest.raises(TransformationInstructionError, match="explicit join"):
        builder["person"]["person_source_value"].copy_from(
            ["demographics.SDE", "diagnoses.PATIENT_ID"]
        )
    with pytest.raises(TransformationInstructionError, match="table.column"):
        builder["person"]["ethnicity_source_value"].copy_from("ETHNICITY")
    with pytest.raises(TransformationInstructionError, match="primary key"):
        builder["person"]["year_of_birth"].save_decode(source_table="demographics")
    with pytest.raises(TransformationInstructionError, match="unambiguously"):
        builder["person"]["ethnicity_source_value"].copy_from(
            "demographics.NOT_A_COLUMN"
        )


def test_qualified_references_are_case_insensitive_everywhere(
    whole_dataset: Dataset,
) -> None:
    builder = Builder(whole_dataset, chunk_size=3)
    builder[" PERSON "][" PERSON_SOURCE_VALUE "].copy_from(
        [" DeMoGrApHiCs . SdE ", "DEMOGRAPHICS.PATIENT_id"],
        separator="-",
    )
    ids = builder[" PeRsOn "][" PeRsOn_Id "].save_decode(
        source_keys=["DEMOGRAPHICS.sde", "Demographics.patient_id"]
    )
    builder["PERSON"]["ETHNICITY_SOURCE_VALUE"].copy_from("DEMOGRAPHICS.eThNiCiTy")
    repeated = builder["PERSON"]["PERSON_ID"].save_decode(
        source_keys=["demographics.SDE", "demographics.PATIENT_ID"]
    )
    pd.testing.assert_series_equal(ids, repeated)
    pd.testing.assert_series_equal(
        ids,
        builder.lookup_ids(
            "PERSON.PERSON_ID",
            source_keys=[" DEMOGRAPHICS . sde ", "demographics.patient_id"],
        ),
    )
    crosswalk = builder.get_decode(" PeRsOn . PeRsOn_Id ")
    keys = crosswalk.reset_index().drop(columns="person_id")
    renamed = keys.rename(columns=lambda name: f"LAB_TESTS.{name.lower()}")
    pd.testing.assert_series_equal(ids, builder.lookup_ids("pErSoN.pErSoN_iD", renamed))
    pd.testing.assert_series_equal(
        ids, builder.get_or_create_ids("PERSON.PERSON_ID", renamed)
    )
    assert list(builder.get_decode("person").index.names) == ["SDE", "PATIENT_ID"]
    assert keys.columns.tolist() == ["SDE", "PATIENT_ID"]
    assert builder.schema.get_column(" PERSON . YEAR_OF_BIRTH ").name == "year_of_birth"
    assert (
        builder.schema.get_column("person", "PERSON.YEAR_OF_BIRTH").name
        == "year_of_birth"
    )
    assert builder.schema.get_table("PERSON").get_column("person.PERSON_ID").primary_key
    assert not builder.to_result().report.complete


def test_qualified_rowset_helpers_and_entity_keys(dataset: Dataset) -> None:
    builder = Builder(dataset)
    source = pd.DataFrame(
        {"SDE": ["A", "B"], "PATIENT_ID": ["p", "q"], "YEAR": [1980, 1990]}
    )
    rows = builder.create_entity_rowset(
        " DeMoGrApHiCs ",
        _chunk(source),
        "PERSON",
        ["demographics.sde", "DEMOGRAPHICS.patient_id"],
    )
    rows.table["PERSON.YEAR_OF_BIRTH"].copy_from("DEMOGRAPHICS.year")
    rows.table["Person.person_SOURCE_value"].copy_from(
        ["Demographics.SDE", "demographics.patient_ID"], separator="-"
    )
    assert rows.data["year_of_birth"].tolist() == [1980, 1990]
    assert rows.data["person_source_value"].tolist() == ["A-p", "B-q"]
    with pytest.raises(TransformationInstructionError, match="does not belong"):
        rows.table["person.year_of_birth"].copy_from("lab_tests.YEAR")
    with pytest.raises(TransformationInstructionError, match="does not belong"):
        rows.table["location.year_of_birth"].copy_from("demographics.YEAR")
    builder.add_rowset(rows)
    assert builder.lookup_ids(
        "PERSON.person_ID", source[["SDE", "PATIENT_ID"]].rename(columns=str.lower)
    ).tolist() == [1, 2]


def test_case_insensitive_references_reject_ambiguity(dataset: Dataset) -> None:
    builder = Builder(dataset)
    with pytest.raises(TransformationInstructionError, match="unique ignoring case"):
        builder["person"]["person_id"].save_decode(
            source_keys=["demographics.SDE", "DEMOGRAPHICS.sde"]
        )
    with pytest.raises(TransformationInstructionError, match="unique"):
        builder["person"]["person_source_value"].copy_from(
            ["demographics.SDE", "DEMOGRAPHICS.sde"],
        )
    with pytest.raises(DecodeError, match="unique"):
        builder.get_or_create_ids(
            "person.person_id", pd.DataFrame({"SDE": ["A"], "sde": ["A"]})
        )
    with pytest.raises(DecodeError, match="one source table"):
        builder.get_or_create_ids(
            "person.person_id",
            pd.DataFrame({"demographics.SDE": ["A"], "lab_tests.PATIENT_ID": ["p"]}),
        )
    with pytest.raises(OMOPSchemaError, match="Unknown OMOP column"):
        builder.get_decode("person.patient_id")
    with pytest.raises(DecodeError, match="primary key"):
        builder.lookup_ids("person.year_of_birth", pd.DataFrame({"SDE": ["A"]}))
    with pytest.raises(TransformationInstructionError, match="table.column"):
        builder.schema.get_column("person..person_id")
    assert builder.tables["person"].data.empty


def test_qualified_lookup_argument_guards(dataset: Dataset) -> None:
    builder = Builder(dataset, chunk_size=1)
    builder["person"]["person_id"].save_decode(
        source_keys=["demographics.SDE", "demographics.PATIENT_ID"]
    )
    with pytest.raises(DecodeError, match="not both"):
        builder.lookup_ids(
            "person.person_id",
            pd.DataFrame({"SDE": []}),
            source_keys=["demographics.SDE"],
        )
    with pytest.raises(DecodeError, match="one source table"):
        builder.lookup_ids(
            "person.person_id",
            source_keys=["demographics.SDE", "lab_tests.PATIENT_ID"],
        )
    with pytest.raises(DecodeError, match="Provide keys"):
        builder.lookup_ids("person.person_id")
    with pytest.raises(DecodeError, match="non-empty"):
        builder.lookup_ids("person.person_id", source_keys=[])
    with pytest.raises(TransformationInstructionError, match="unambiguously"):
        builder.lookup_ids("person.person_id", source_keys=["demographics.UNKNOWN"])


@pytest.mark.parametrize("chunk_size", [1, 7])
def test_qualified_lab_lookup_reuses_person_ids(
    whole_dataset: Dataset, chunk_size: int
) -> None:
    builder = Builder(whole_dataset, chunk_size=chunk_size)
    builder["PERSON"]["PERSON_ID"].save_decode(
        source_keys=["demographics.SDE", "DEMOGRAPHICS.patient_id"]
    )
    before = builder.get_decode("person.person_id")
    labs = pd.concat(
        [chunk.df for chunk in builder.iterate_source_chunks("LAB_TESTS")],
        ignore_index=True,
    )
    expected = builder.lookup_ids("person", labs[["SDE", "PATIENT_ID"]])
    actual = builder.lookup_ids(
        "PERSON.person_id",
        source_keys=["LaB_TeStS.SdE", "lab_tests.patient_ID"],
    )
    pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(before, builder.get_decode("PERSON.person_ID"))
    with pytest.raises(UnresolvedDecodeKeyError, match="Unresolved"):
        builder.lookup_ids(
            "PERSON.person_ID",
            pd.DataFrame({"sde": ["unknown"], "patient_id": ["missing"]}),
        )
    pd.testing.assert_series_equal(before, builder.get_decode("person.person_id"))
