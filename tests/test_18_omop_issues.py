import inspect
import io
import json

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk
from valediction.validation.issues import Issues, IssueType

from connectd.config import PATH_MAPPINGS, PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import (
    RowAlignmentError,
    TransformationInstructionError,
    TransformationStateError,
    VocabularyIntegrityError,
    VocabularySelectionError,
)
from connectd.issues import ConnectDIssueType
from connectd.omop import Builder
from connectd.omop import builder as builder_module
from connectd.omop import helpers as helpers_module
from connectd.omop import issues as issues_module
from connectd.omop import rowset as rowset_module
from connectd.omop import table as table_module
from connectd.omop.terminology import VocabularyResolver
from connectd.vocabulary import CONCEPT_FIELDS


@pytest.fixture(scope="module")
def dataset():
    dataset = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    assert dataset.validate(feedback=False)
    return dataset


def _chunk(frame, start=0):
    return FrameChunk(
        frame, start, start + len(frame) - 1, None, None, None, 1, None, 1
    )


def _rowset(builder, frame, target="person"):
    return builder.create_rowset("demographics", _chunk(frame), target)


def _gender_resolver():
    return VocabularyResolver.from_csv(
        PATH_MAPPINGS / "GENDER.csv",
        "person.gender_concept_id",
        domains=("Gender",),
    )


def _race_resolver():
    return VocabularyResolver.from_csv(
        PATH_MAPPINGS / "ETHNICITY.csv",
        "person.race_concept_id",
        domains=("Race",),
    )


def _positions(issues, table, column, kind):
    return [
        row
        for issue in issues.get(table, column, kind)
        for span in issue.ranges
        for row in range(span.start, span.end + 1)
    ]


def test_transformation_log_records_six_helpers_and_exports(dataset):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1", "E2"]}))
    source = pd.DataFrame(
        {
            "gender": ["1", "2"],
            "lsoa": ["E1", "E2"],
            "year": [2000, 2001],
            "month": [1, 2],
            "day": [2, 3],
        }
    )
    rows = _rowset(builder, source)
    empty = builder.transformation_log
    assert empty.empty
    rows.table.gender_source_value.copy_from("gender")
    rows.table.location_id.decode_from("lsoa", "location")
    rows.table.ethnicity_concept_id.fill_with(0)
    rows.table.birth_datetime.construct_datetime_from("year", "month", "day")
    resolver = _gender_resolver()
    resolution = rows.table.gender_concept_id.map_from(
        "gender",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )
    ids = rows.table.person_id.save_decode()
    assert ids.tolist() == [1, 2]
    pd.testing.assert_frame_equal(resolution, rows.table.gender_concept_id.resolution)
    log = builder.transformation_log
    assert log.columns.tolist() == empty.columns.tolist()
    assert log.dtypes.equals(empty.dtypes)
    assert log["function"].tolist() == [
        "copy_from",
        "decode_from",
        "fill_with",
        "construct_datetime_from",
        "map_from",
        "save_decode",
    ]
    assert log["attempt_id"].tolist() == list(range(1, 7))
    assert log["status"].eq("completed").all()
    assert log["duration_seconds"].ge(0).all()
    assert log["started_at"].le(log["stopped_at"]).all()
    assert str(log["started_at"].dtype) == "datetime64[ns, UTC]"
    assert log["exception_type"].isna().all()
    assert log["source_table"].iloc[[0, 1, 3, 4, 5]].eq("demographics").all()
    assert pd.isna(log["source_table"].iloc[2])
    assert json.loads(log["source_columns"].iloc[3]) == ["year", "month", "day"]
    assert json.loads(log["variables"].iloc[1])["table"] == "location"
    assert json.loads(log["variables"].iloc[2])["value"] == 0
    assert (
        json.loads(log["variables"].iloc[4])["vocabulary_maps"]["type"]
        == "VocabularyResolver"
    )
    assert "E1" not in log.to_json()
    assert len(pd.read_csv(io.StringIO(log.to_csv(index=False)))) == 6
    assert len(json.loads(log.to_json(orient="records", date_format="iso"))) == 6
    log.loc[0, "variables"] = "changed"
    assert builder.transformation_log.loc[0, "variables"] != "changed"
    assert (
        "source_keys" in inspect.signature(rows.table.person_id.save_decode).parameters
    )
    assert (
        "strip_time"
        in inspect.signature(rows.table.gender_source_value.copy_from).parameters
    )


def test_log_issue_counts_describe_column_state_not_new_failures(dataset):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["unknown", "L"]}))
    column = rows.table.race_concept_id
    resolver_path = PATH_MAPPINGS / "ETHNICITY.csv"
    column.map_from(
        "value",
        vocabulary_maps=resolver_path,
        source_vocabularies="nhs",
        target_vocabularies="race",
    )
    first = builder.transformation_log.iloc[-1]
    counts = json.loads(first["issue_counts_after"])
    assert first["status"] == "completed_with_issues"
    assert counts[IssueType.REQUIRED_NULL.value] == 1
    assert counts[ConnectDIssueType.VOCABULARY_MISMATCH.value] == 1
    column.fill_with(0, where_omop="person_id < 0")
    noop = builder.transformation_log.iloc[-1]
    assert json.loads(noop["issue_counts_before"]) == counts
    assert json.loads(noop["issue_counts_after"]) == counts
    assert noop["status"] == "completed_with_issues"
    column.fill_with(0, where_omop="person_id = 1")
    corrected = builder.transformation_log.iloc[-1]
    assert json.loads(corrected["issue_counts_before"]) == counts
    assert json.loads(corrected["issue_counts_after"]) == {}
    assert corrected["status"] == "completed"
    assert json.loads(first["variables"])["vocabulary_maps"] == str(resolver_path)


def test_log_exceptions_invalid_arguments_and_safe_metadata(dataset, tmp_path):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["not-logged"]}))
    column = rows.table.gender_concept_id
    with pytest.raises(FileNotFoundError):
        column.map_from(
            "value",
            vocabulary_maps=tmp_path / "missing.csv",
            source_vocabularies="a",
            target_vocabularies="b",
        )
    with pytest.raises(TypeError):
        column.copy_from("value", invalid_keyword=True)

    class NoRepresentation:
        def __repr__(self):
            pytest.fail("Logging must not inspect arbitrary objects.")

        __str__ = __repr__

    with pytest.raises(TransformationInstructionError):
        column.fill_with(NoRepresentation())
    recursive = []
    recursive.append(recursive)
    with pytest.raises(TransformationInstructionError):
        column.fill_with(recursive)
    log = builder.transformation_log
    assert log["status"].eq("exception").all()
    assert log["exception_type"].tolist() == [
        "FileNotFoundError",
        "TypeError",
        "TransformationInstructionError",
        "TransformationInstructionError",
    ]
    assert json.loads(log["variables"].iloc[2])["value"] == {"type": "NoRepresentation"}
    assert "not-logged" not in log.to_json()
    assert "exception_message" not in log.columns
    assert column.data.isna().all()


def test_restart_removes_only_matching_attempts_and_keeps_sequence(dataset):
    builder = Builder(dataset)
    person = _rowset(builder, pd.DataFrame({"value": ["A"]}))
    person.table.person_source_value.copy_from("value")
    location = _rowset(builder, pd.DataFrame({"value": ["E1"]}), target="location")
    location.table.zip.copy_from("value")
    with pytest.raises(TypeError):
        person.table.person_source_value.fill_with()
    snapshot = builder.transformation_log
    with pytest.raises(TransformationStateError):
        person.table.restart()
    pd.testing.assert_frame_equal(builder.transformation_log, snapshot)
    builder.person.restart()
    assert builder.transformation_log["attempt_id"].tolist() == [2]
    fresh = _rowset(builder, pd.DataFrame({"value": ["B"]}))
    fresh.table.person_source_value.copy_from("value")
    assert builder.transformation_log["attempt_id"].tolist() == [2, 4]
    assert len(snapshot) == 3
    assert Builder(dataset).transformation_log.empty


def test_logging_and_log_reads_do_not_materialise_or_revalidate(dataset, monkeypatch):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["bad"]}))
    column = rows.table.year_of_birth
    column.copy_from("value")

    def forbidden(*args, **kwargs):
        pytest.fail("Logging must use metadata only.")

    monkeypatch.setattr(issues_module, "_column_issues", forbidden)
    monkeypatch.setattr(issues_module._IssueParent, "data", property(forbidden))
    monkeypatch.setattr(builder, "iterate_source_chunks", forbidden)
    monkeypatch.setattr(pd.util, "hash_pandas_object", forbidden)
    # A primary-key decode on an established rowset does not validate any cells.
    rows.table.person_id.save_decode()
    monkeypatch.setattr(table_module.OMOPTable, "_frame", forbidden)
    assert len(builder.transformation_log) == 2
    assert builder.transformation_log["function"].tolist() == [
        "copy_from",
        "save_decode",
    ]


def test_log_once_across_chunks_expansion_and_late_rollback(
    dataset, tmp_path, monkeypatch, local_mapping_registry
):
    builder = Builder(dataset, chunk_size=1)
    source = pd.DataFrame({"value": ["mapped", "unknown"]})
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda name: iter(
            [_chunk(source.iloc[[i]].copy(), i) for i in range(len(source))]
        ),
    )
    path = _zero_mapping(tmp_path / "first.csv", local_mapping_registry)
    second = _zero_mapping(
        tmp_path / "second.csv", local_mapping_registry, other_zero=True
    )
    column = builder.person.gender_concept_id
    result = column.map_from(
        "demographics.value",
        vocabulary_maps=[path, second],
        source_vocabularies="source",
        target_vocabularies="target",
        allow_many=True,
    )
    assert len(result) == 3
    assert len(builder.transformation_log) == 1
    before = builder.person.data
    source.loc[1, "value"] = "changed"
    with pytest.raises(RowAlignmentError):
        column.copy_from("demographics.value")
    pd.testing.assert_frame_equal(builder.person.data, before)
    log = builder.transformation_log
    assert log["status"].tolist() == ["completed_with_issues", "exception"]
    assert json.loads(log["issue_counts_before"].iloc[1]) == json.loads(
        log["issue_counts_after"].iloc[1]
    )
    assert log["exception_type"].iloc[1] == "RowAlignmentError"
    builder.finalise()
    assert len(builder.transformation_log) == 2


def test_unique_and_omop_copy_record_source_references_without_extra_entries(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    source = pd.DataFrame({"value": ["A", "A", "B"]})
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda name: iter([_chunk(source)])
    )
    builder.location.zip.copy_from("demographics.value", unique_only=True)
    builder.location.address_1.copy_from("omop.location.zip")
    log = builder.transformation_log
    assert log["source_table"].tolist() == ["demographics", "omop.location"]
    assert json.loads(log["variables"].iloc[0])["unique_only"] is True
    assert len(builder.location.data) == 2
    assert len(builder.location.zip.lineage) == 2


def test_log_preserves_composite_key_order_and_interrupted_attempt(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"SDE": ["A"], "LSOA": ["E1"]}))
    rows = _rowset(builder, pd.DataFrame({"SDE": ["A"], "LSOA": ["E1"]}))
    rows.table.location_id.decode_from(["sde", "lsoa"], "location")
    record = builder.transformation_log.iloc[-1]
    assert json.loads(record["source_columns"]) == ["sde", "lsoa"]
    assert json.loads(record["variables"])["source_keys"] == ["sde", "lsoa"]
    sentinel = KeyboardInterrupt()

    def interrupt(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(rows.table, "_require_writable", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        rows.table.year_of_birth.fill_with(2000)
    assert caught.value is sentinel
    record = builder.transformation_log.iloc[-1]
    assert record["status"] == "exception"
    assert record["exception_type"] == "KeyboardInterrupt"
    assert pd.notna(record["stopped_at"])


@pytest.mark.parametrize(
    "value,kind",
    [
        ("bad", IssueType.TYPE_MISMATCH),
        (True, IssueType.TYPE_MISMATCH),
        (1.5, IssueType.TYPE_MISMATCH),
        ({"bad": 1}, IssueType.TYPE_MISMATCH),
        ([1, 2], IssueType.TYPE_MISMATCH),
        (str(2**63), IssueType.INTEGER_OUT_OF_RANGE),
    ],
)
def test_invalid_values_are_preserved_and_inspectable(dataset, value, kind):
    rows = _rowset(Builder(dataset), pd.DataFrame({"year": [1980, 1990]}))
    year = rows.table.year_of_birth
    year.data = pd.Series(["1980", value], dtype=object, index=[77, 77])
    assert year.dtype == "Int64"
    assert year.data.dtype == object
    assert year.data.iloc[0] == 1980
    assert year.data.iloc[1] == value
    assert isinstance(year.issues, Issues)
    assert _positions(year.issues, "person", "year_of_birth", kind) == [1]
    issue = year.issues.get("person", "year_of_birth", kind)[0]
    inspected = issue.inspect(additional_columns=True, print_header=False)
    assert inspected["person_id"].tolist() == [2]
    assert inspected["year_of_birth"].iloc[0] == value
    parent_data = issue.parent.data
    parent_data["year_of_birth"] = 2000
    assert year.data.iloc[1] == value
    year.data = pd.Series([1980, 1990])
    assert year.data.dtype == "Int64"
    assert not year.issues
    assert issue.inspect(print_header=False).iloc[0, 0] == value


def test_table_batch_aggregation_finalisation_and_snapshot(dataset):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"year": ["bad", 2000]}))
    rows.table.year_of_birth.copy_from("year")
    rows.table.person_source_value.data = pd.Series(["x" * 51, "ok"])
    builder.add_rowset(rows)
    for issues in (
        builder.person.year_of_birth.issues,
        builder.person.issues,
        builder.issues,
    ):
        assert _positions(
            issues, "person", "year_of_birth", IssueType.TYPE_MISMATCH
        ) == [0]
    result = builder.to_result()
    assert result.tables["person"]["year_of_birth"].tolist() == ["bad", 2000]
    assert _positions(
        result.issues, "person", "person_source_value", IssueType.TEXT_TOO_LONG
    ) == [0]
    assert not result.report.checks_passed
    assert any(
        issue.code == "dtype" and issue.rows == (0,) for issue in result.report.issues
    )
    assert any(
        issue.code == "length" and issue.rows == (0,) for issue in result.report.issues
    )
    assert (
        result.issues.get("person", "year_of_birth")[0]
        .inspect(print_header=False)
        .iloc[0, 0]
        == "bad"
    )
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": [1, 2]}))
    batch = rows.data
    batch["year_of_birth"] = ["bad", 2000]
    other = Builder(dataset)
    other.add_batch("person", batch)
    assert _positions(
        other.person.issues, "person", "year_of_birth", IssueType.TYPE_MISMATCH
    ) == [0]
    other.person.restart()
    assert not other.issues


@pytest.mark.parametrize("size", [1, 3])
def test_scoped_updates_preserve_other_sources_and_clear_only_corrected_issues(
    dataset, monkeypatch, size
):
    builder = Builder(dataset, chunk_size=size)
    frames = {
        "appointments": pd.DataFrame({"value": ["bad", "20", "also bad"]}),
        "ed_visits": pd.DataFrame({"value": ["bad", "20", "also bad"]}),
    }

    def iterate(table):
        frame = frames[table]
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size].copy(), start)

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)
    visits = builder.visit_occurrence
    column = visits.visit_concept_id
    for source in frames:
        column.copy_from(f"{source}.value")
    kind = IssueType.TYPE_MISMATCH
    assert _positions(column.issues, visits.name, column.name, kind) == [0, 2, 3, 5]
    column.fill_with(
        9201, where_source_table="appointments", where_omop="visit_occurrence_id = 1"
    )
    assert _positions(column.issues, visits.name, column.name, kind) == [2, 3, 5]
    column.fill_with(
        "invalid",
        where_source_table="appointments",
        where_omop="visit_occurrence_id = 2",
    )
    assert _positions(column.issues, visits.name, column.name, kind) == [1, 2, 3, 5]
    column.fill_with(9201, where_source_table=["appointments", "ed_visits"])
    assert not column.issues
    assert column.data.dtype == "Int64"
    assert visits.visit_occurrence_id.data.tolist() == list(range(1, 7))


@pytest.mark.parametrize(
    "target,column", [("person", "birth_datetime"), ("death", "death_date")]
)
def test_invalid_datetime_parts_preserve_attempted_components(dataset, target, column):
    builder = Builder(dataset)
    rows = _rowset(
        builder,
        pd.DataFrame(
            {
                "year": ["2024", "2024", "bad", None],
                "month": [1, 2, 3, 4],
                "day": [2, 31, 1, 1],
            }
        ),
        target,
    )
    dates = rows.table[column]
    dates.construct_datetime_from("year", "month", "day")
    assert dates.data.iloc[0] == pd.Timestamp("2024-01-02")
    assert dates.data.iloc[1] == ("2024", 2, 31)
    assert dates.data.iloc[2] == ("bad", 3, 1)
    assert dates.data.iloc[3] == (None, 4, 1)
    assert _positions(dates.issues, target, column, IssueType.TYPE_MISMATCH) == [
        1,
        2,
        3,
    ]
    builder.add_rowset(rows)
    assert _positions(builder.issues, target, column, IssueType.TYPE_MISMATCH) == [
        1,
        2,
        3,
    ]


def test_invalid_date_copy_and_strip_time(dataset):
    builder = Builder(dataset)
    rows = _rowset(
        builder,
        pd.DataFrame(
            {
                "date": [
                    "2024-01-02T23:59:00-11:00",
                    "not a date",
                    "2024-02-31",
                    "1500-01-01",
                ]
            }
        ),
        "death",
    )
    column = rows.table.death_date
    column.copy_from("date", strip_time=True)
    assert column.data.tolist() == [
        pd.Timestamp("2024-01-02"),
        "not a date",
        "2024-02-31",
        "1500-01-01",
    ]
    assert _positions(
        column.issues, "death", "death_date", IssueType.TYPE_MISMATCH
    ) == [1, 2, 3]
    column.data = pd.Series(
        [
            "2024-01-01T10:00:00",
            "bad",
            "2024-02-31",
            "2024-01-01",
        ]
    )
    assert column.data.iloc[0] == pd.Timestamp("2024-01-01T10:00:00")
    assert _positions(
        column.issues, "death", "death_date", IssueType.INCONSISTENT_DATE
    ) == [0]


def _translate(column, resolver, **options):
    return column.map_from(
        "value",
        vocabulary_maps=resolver,
        source_vocabularies="nhs",
        target_vocabularies=["nhs", "race"],
        **options,
    )


@pytest.mark.parametrize("invalid", ["not a code", True, 1.5, ["not", "a", "code"]])
def test_unmapped_translations_are_issues_and_clear_on_rewrite(dataset, invalid):
    builder = Builder(dataset)
    frame = pd.DataFrame({"value": [invalid, "L", None]})
    rows = _rowset(builder, frame)
    column = rows.table.race_concept_id
    resolver = _race_resolver()
    _translate(column, resolver)
    assert column.data.iloc[1] == 700365
    assert column.data.isna().tolist() == [True, False, True]
    kind = ConnectDIssueType.VOCABULARY_MISMATCH
    assert _positions(column.issues, "person", column.name, kind) == [0]
    builder.add_rowset(rows)
    assert _positions(builder.issues, "person", column.name, kind) == [0]
    result = builder.to_result()
    assert _positions(result.issues, "person", column.name, kind) == [0]
    assert any(
        issue.code == "vocabulary" and issue.rows == (0,)
        for issue in result.report.issues
    )
    assert not result.report.checks_passed
    builder = Builder(dataset)
    first = _rowset(builder, frame)
    _translate(first.table.race_concept_id, resolver)
    builder.add_rowset(first)
    second = _rowset(builder, frame)
    second.table.race_concept_id.fill_with(0, where_omop="person_id = 4")
    builder.add_rowset(second)
    assert not builder.person.race_concept_id.issues.get("person", column.name, kind)


def test_inactive_mapping_is_null_with_issues_but_explicit_zero_remains_valid(
    dataset, tmp_path, local_mapping_registry
):
    path = _zero_mapping(tmp_path / "mixed.csv", local_mapping_registry)
    vocabulary = local_mapping_registry.inventory("target", "Gender")
    frame = pd.read_csv(vocabulary, dtype="string", keep_default_na=False)
    frame.loc[frame["concept_code"].eq("M"), "invalid_reason"] = "D"
    frame.to_csv(vocabulary, index=False)
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["zero", "mapped", "absent", None]}))
    column = rows.table.gender_concept_id
    column.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="source",
        target_vocabularies="target",
    )
    assert column.data.fillna(-1).tolist() == [0, -1, -1, -1]
    assert _positions(
        column.issues, "person", column.name, ConnectDIssueType.VOCABULARY_MISMATCH
    ) == [1, 2]
    assert _positions(
        column.issues, "person", column.name, IssueType.REQUIRED_NULL
    ) == [1, 2, 3]


def _zero_mapping(path, registry, *, other_zero=False):
    fields = [
        f"{prefix}_{field}"
        for prefix in ("source", "target")
        for field in CONCEPT_FIELDS
    ]
    records = []
    for code, source_id, target_id in (
        ("zero", "1001", "0"),
        ("absent", "1002", ""),
        ("mapped", "1003", "8507"),
        ("source-zero", "0", "0"),
    ):
        row = dict.fromkeys(fields, "")
        row.update(
            source_concept_code=code,
            source_concept_name=code,
            source_concept_id=source_id,
        )
        if source_id != "0":
            row.update(
                source_vocabulary_id="TEST",
                source_domain_id="Gender",
                source_valid_start_date="20000101",
                source_valid_end_date="20991231",
            )
        row["target_concept_id"] = "0" if other_zero and code == "mapped" else target_id
        if row["target_concept_id"] == "0":
            row["target_vocabulary_id"] = "Gender"
        if row["target_concept_id"] == "8507":
            row.update(
                target_concept_code="M",
                target_concept_name="Male",
                target_vocabulary_id="Gender",
                target_domain_id="Gender",
                target_standard_concept="S",
                target_valid_start_date="20000101",
                target_valid_end_date="20991231",
            )
        records.append(row)
    return registry.register(path, "source", "target", records)


@pytest.mark.parametrize("enforce", [False, True])
def test_explicit_zero_is_valid_but_failed_translation_is_null(
    dataset, tmp_path, enforce, local_mapping_registry
):
    path = _zero_mapping(tmp_path / "zero.csv", local_mapping_registry)
    builder = Builder(dataset)
    rows = _rowset(
        builder,
        pd.DataFrame(
            {"value": ["zero", "absent", "unknown", "mapped", None, "source-zero"]}
        ),
    )
    column = rows.table.gender_concept_id
    resolution = column.map_from(
        "value",
        vocabulary_maps=path,
        source_vocabularies="source",
        target_vocabularies="target",
        enforce_standard_vocabularies=enforce,
    )
    assert column.data.iloc[[0, 3, 5]].tolist() == [0, 8507, 0]
    assert column.data.isna().tolist() == [False, True, True, False, True, False]
    assert column.data.dtype == "Int64"
    assert resolution["outcome"].tolist() == [
        "mapped_to_zero",
        "unmapped",
        "unmapped",
        "standard",
        "missing",
        "mapped_to_zero",
    ]
    assert resolution["source_concept_id"].iloc[[0, 1, 3, 5]].tolist() == [
        1001,
        1002,
        1003,
        0,
    ]
    assert resolution["source_concept_id"].iloc[[2, 4]].isna().all()
    kind = ConnectDIssueType.VOCABULARY_MISMATCH
    for issues in (column.issues, rows.table.issues):
        assert _positions(issues, "person", column.name, kind) == [1, 2]
        assert _positions(issues, "person", column.name, IssueType.REQUIRED_NULL) == [
            1,
            2,
            4,
        ]
    column.fill_with(0, where_omop="person_id = 2")
    assert _positions(column.issues, "person", column.name, kind) == [2]
    assert _positions(
        column.issues, "person", column.name, IssueType.REQUIRED_NULL
    ) == [2, 4]
    assert column.data.iloc[1] == 0
    builder.add_rowset(rows)
    assert _positions(builder.issues, "person", column.name, kind) == [2]
    result = builder.to_result()
    assert result.tables["person"][column.name].iloc[[0, 5]].eq(0).all()
    assert _positions(result.issues, "person", column.name, kind) == [2]


@pytest.mark.parametrize("field", ["concept_code", "concept_name"])
def test_zero_string_outputs_require_the_requested_field(
    dataset, tmp_path, field, local_mapping_registry
):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["zero", "absent"]}))
    column = rows.table.gender_source_value
    result = column.map_from(
        "value",
        vocabulary_maps=_zero_mapping(tmp_path / "zero.csv", local_mapping_registry),
        source_vocabularies="source",
        target_vocabularies="target",
        target_column=field,
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].iloc[0] == 0
    assert pd.isna(result["concept_id"].iloc[1])
    assert pd.isna(column.data.iloc[1])
    assert pd.isna(column.data.iloc[0])
    assert result["outcome"].iloc[0] == "unmapped"
    assert field in result["reason"].iloc[0]
    assert _positions(
        column.issues, "person", column.name, ConnectDIssueType.VOCABULARY_MISMATCH
    ) == [0, 1]


def test_source_code_zero_does_not_imply_target_zero(
    dataset, tmp_path, local_mapping_registry
):
    rows = _rowset(
        Builder(dataset), pd.DataFrame({"value": ["0", 0, None, "unknown", {}, 1.5]})
    )
    column = rows.table.gender_concept_id
    result = column.map_from(
        "value",
        vocabulary_maps=_zero_mapping(tmp_path / "zero.csv", local_mapping_registry),
        source_vocabularies="source",
        target_vocabularies="target",
    )
    assert column.data.isna().all()
    assert result["source_concept_id"].isna().all()
    assert result["outcome"].tolist() == [
        "unmapped",
        "unmapped",
        "missing",
        "unmapped",
        "unmapped",
        "unmapped",
    ]
    assert _positions(
        column.issues, "person", column.name, ConnectDIssueType.VOCABULARY_MISMATCH
    ) == [0, 1, 3, 4, 5]


@pytest.mark.parametrize("field", ["target_concept_id", "target_invalid_reason"])
def test_mapping_edges_reject_embedded_concept_metadata(
    tmp_path, local_mapping_registry, field
):
    path = _zero_mapping(tmp_path / "invalid.csv", local_mapping_registry)
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    frame[field] = ""
    frame.to_csv(path, index=False)
    with pytest.raises(VocabularyIntegrityError):
        VocabularyResolver.from_csv(path, "test")


@pytest.mark.parametrize(
    "metadata",
    [
        {"invalid_reason": "D"},
        {"valid_start_date": "20000101", "valid_end_date": "20010101"},
    ],
)
def test_ineligible_target_concepts_do_not_poison_zero_mappings(
    tmp_path, local_mapping_registry, metadata
):
    path = _zero_mapping(tmp_path / "mixed.csv", local_mapping_registry)
    vocabulary = local_mapping_registry.inventory("target", "Gender")
    frame = pd.read_csv(vocabulary, dtype="string", keep_default_na=False)
    frame.loc[frame["concept_code"].eq("M"), list(metadata)] = list(metadata.values())
    frame.to_csv(vocabulary, index=False)
    resolver = VocabularyResolver.from_csv(path, "test")
    result = resolver.resolve(
        pd.Series(["zero", "mapped"]),
        "test",
        source_vocabularies="source",
        target_vocabularies="target",
    )
    assert result["concept_id"].fillna(-1).tolist() == [0, -1]
    assert result["outcome"].tolist() == ["mapped_to_zero", "unmapped"]


def test_zero_selection_priority_and_mapping_filters(tmp_path, local_mapping_registry):
    path = _zero_mapping(tmp_path / "zero.csv", local_mapping_registry)
    target = "person.gender_concept_id"
    resolver = VocabularyResolver.from_csv(path, target, domains=("Gender",))
    for targets in (["target", "source"], ["source", "target"]):
        result = resolver.resolve(
            pd.Series(["zero"]),
            target,
            source_vocabularies="source",
            target_vocabularies=targets,
            enforce_standard_vocabularies=True,
        )
        assert result["concept_id"].tolist() == [0]
        assert result["outcome"].tolist() == ["mapped_to_zero"]
    options = dict(source_vocabularies="source", target_vocabularies="target")
    zero = resolver.resolve(
        pd.Series(["zero", "absent", "unknown"]),
        target,
        **options,
        where_mapping="concept_id = 0",
    )
    assert zero["source_value"].tolist() == ["zero"]
    missing = resolver.resolve(
        pd.Series(["zero", "absent", "unknown"]),
        target,
        **options,
        where_mapping="concept_id IS NULL",
    )
    assert missing["source_value"].tolist() == ["absent", "unknown"]
    native = resolver.resolve(
        pd.Series(["source-zero"]),
        target,
        source_vocabularies="source",
        target_vocabularies="source",
        enforce_standard_vocabularies=True,
    )
    assert native["concept_id"].tolist() == [0]


def test_explicit_zero_survives_independent_mapping_resources(
    dataset, tmp_path, local_mapping_registry
):
    paths = [
        _zero_mapping(tmp_path / "first.csv", local_mapping_registry),
        _zero_mapping(tmp_path / "second.csv", local_mapping_registry, other_zero=True),
    ]
    target = "person.gender_concept_id"
    result = VocabularyResolver.from_csv(paths, target, domains=("Gender",)).resolve(
        pd.Series(["zero", "mapped"]),
        target,
        source_vocabularies="source",
        target_vocabularies="target",
        allow_many=True,
    )
    assert result["concept_id"].tolist() == [0, 8507, 0]
    assert result["input_row"].tolist() == [0, 1, 1]
    assert result["outcome"].tolist() == [
        "mapped_to_zero",
        "standard",
        "mapped_to_zero",
    ]
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["mapped", "unknown"]}))
    column = rows.table.gender_concept_id
    column.map_from(
        "value",
        vocabulary_maps=paths,
        source_vocabularies="source",
        target_vocabularies="target",
        allow_many=True,
        enforce_standard_vocabularies=True,
    )
    assert column.data.iloc[[0, 2]].tolist() == [8507, 0]
    assert column.data.isna().tolist() == [False, True, False]
    kind = ConnectDIssueType.VOCABULARY_MISMATCH
    assert _positions(column.issues, "person", column.name, kind) == [1]
    builder.add_rowset(rows)
    assert _positions(builder.to_result().issues, "person", column.name, kind) == [1]


def test_programming_errors_still_raise_and_do_not_create_issues(dataset, tmp_path):
    rows = _rowset(Builder(dataset), pd.DataFrame({"value": ["L", "G"]}))
    column = rows.table.race_concept_id
    before = rows.data
    with pytest.raises(FileNotFoundError):
        _translate(column, tmp_path / "missing.csv")
    resolver = _race_resolver()
    with pytest.raises(VocabularySelectionError):
        column.map_from(
            "value",
            vocabulary_maps=resolver,
            source_vocabularies="unknown",
            target_vocabularies="race",
        )
    with pytest.raises(TypeError, match="unexpected keyword argument 'transform'"):
        column.copy_from("value", transform=lambda values: [1, 2])
    with pytest.raises(RowAlignmentError):
        column.data = pd.Series([1])
    pd.testing.assert_frame_equal(rows.data, before)


@pytest.mark.parametrize("mode", ["rowset", "submitted", "batch", "whole"])
def test_repeated_issues_reads_never_validate_or_materialise_data(
    dataset, monkeypatch, mode
):
    builder = Builder(dataset)
    source = pd.DataFrame({"value": ["bad", "2000"]})
    if mode == "whole":
        monkeypatch.setattr(
            builder, "iterate_source_chunks", lambda name: iter([_chunk(source)])
        )
        builder.person.year_of_birth.copy_from("demographics.value")
        target = builder.person
    else:
        rows = _rowset(builder, source)
        rows.table.year_of_birth.copy_from("value")
        if mode == "submitted":
            builder.add_rowset(rows)
        elif mode == "batch":
            builder.add_batch("person", rows.data)
        target = rows.table if mode == "rowset" else builder.person
    expected = _positions(
        target.issues, "person", "year_of_birth", IssueType.TYPE_MISMATCH
    )
    assert expected == [0]

    def forbidden(*args, **kwargs):
        pytest.fail("Reading stored Issues must not validate, read or concatenate data")

    for module in (issues_module, helpers_module):
        monkeypatch.setattr(module, "_convert_column", forbidden)
    monkeypatch.setattr(issues_module, "_column_issues", forbidden)
    for module in (issues_module, table_module, rowset_module, builder_module):
        monkeypatch.setattr(module, "_table_issues", forbidden)
    monkeypatch.setattr(table_module.OMOPTable, "_frame", forbidden)
    monkeypatch.setattr(pd, "concat", forbidden)
    for _ in range(3):
        assert (
            _positions(
                target.year_of_birth.issues,
                "person",
                "year_of_birth",
                IssueType.TYPE_MISMATCH,
            )
            == expected
        )
        assert target.issues[0]
        if mode != "rowset":
            assert (
                _positions(
                    builder.issues, "person", "year_of_birth", IssueType.TYPE_MISMATCH
                )
                == expected
            )
    detached = target.year_of_birth.issues
    detached.add(IssueType.TEXT_TOO_LONG, "person", "year_of_birth")
    assert not target.year_of_birth.issues.get(
        "person", "year_of_birth", IssueType.TEXT_TOO_LONG
    )


@pytest.mark.parametrize("whole", [False, True])
def test_writes_check_only_the_affected_column_and_reads_do_not_recheck(
    dataset, monkeypatch, whole
):
    builder = Builder(dataset)
    source = pd.DataFrame({"value": ["bad", "2000"]})
    if whole:
        monkeypatch.setattr(
            builder, "iterate_source_chunks", lambda name: iter([_chunk(source)])
        )
        target = builder.person
        target.year_of_birth.copy_from("demographics.value")
    else:
        target = _rowset(builder, source).table
        target.year_of_birth.copy_from("value")
    checked = []
    original = issues_module._column_issues

    def record(values, definition, parent):
        checked.append(definition.name)
        return original(values, definition, parent)

    monkeypatch.setattr(issues_module, "_column_issues", record)
    target.year_of_birth.fill_with(1990, where_omop="person_id = 1")
    assert checked == ["year_of_birth"]
    assert not target.year_of_birth.issues
    assert target.issues
    if whole:
        assert builder.issues
    assert checked == ["year_of_birth"]


def test_stored_issues_survive_late_failure_and_restart(dataset, monkeypatch):
    builder = Builder(dataset, chunk_size=1)
    source = pd.DataFrame({"value": ["bad", "2000"]})
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda name: iter(
            [_chunk(source.iloc[[i]].copy(), i) for i in range(len(source))]
        ),
    )
    target = builder.person
    target.year_of_birth.copy_from("demographics.value")
    before = target.year_of_birth.issues
    source.loc[1, "value"] = "changed"
    with pytest.raises(RowAlignmentError):
        target.year_of_birth.copy_from("demographics.value")
    assert _positions(
        target.year_of_birth.issues, "person", "year_of_birth", IssueType.TYPE_MISMATCH
    ) == [0]
    pd.testing.assert_frame_equal(
        target.year_of_birth.issues[0].inspect(print_header=False),
        before[0].inspect(print_header=False),
    )
    builder.person.restart()
    assert not target.issues
    assert not builder.issues


def test_assembled_issue_inspection_uses_assembled_snapshot(dataset, monkeypatch):
    builder = Builder(dataset)
    rows = _rowset(builder, pd.DataFrame({"value": ["bad", 2000]}))
    rows.table.year_of_birth.copy_from("value")
    builder.add_batch("person", rows.data)
    before = builder.person.year_of_birth.issues[0]
    builder.assemble_tables()
    after = builder.person.year_of_birth.issues[0]

    def forbidden(*args, **kwargs):
        pytest.fail("Assembled Issue inspection must not concatenate old batches")

    monkeypatch.setattr(pd, "concat", forbidden)
    assert after.inspect(print_header=False)["year_of_birth"].tolist() == ["bad"]
    assert before.ranges == after.ranges
