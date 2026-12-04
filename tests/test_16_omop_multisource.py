from datetime import date, datetime, timezone

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

from connectd.config import PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import (
    DecodeError,
    NullDecodeKeyError,
    RowAlignmentError,
    SQLFilterError,
    TransformationInstructionError,
    TransformationStateError,
    UnresolvedDecodeKeyError,
)
from connectd.omop import Builder


@pytest.fixture(scope="module")
def dataset():
    dataset = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    assert dataset.validate(feedback=False)
    return dataset


def _sources(builder, monkeypatch, size=1):
    frames = {
        name: pd.DataFrame(
            {
                "PATIENT_ID": ["p", "q"],
                "LABEL": [name + "-a", name + "-b"],
                "START": ["2024-01-02T23:59:00-11:00", "2024-01-03T00:01:00+14:00"],
                "NUMBER": [10, 20],
                "YEAR": [2024, 2024],
                "MONTH": [1, 2],
                "DAY": [2, 3],
            },
            index=[7, 7],
        )
        for name in ("appointments", "inpatient_spells", "ed_visits")
    }
    reads = []

    def iterate(table):
        reads.append(table)
        frame = frames[table]
        for start in range(0, len(frame), size):
            part = frame.iloc[start : start + size].copy(deep=True)
            yield FrameChunk(
                part, start, start + len(part) - 1, None, None, None, 1, None, 1
            )

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)
    builder.get_or_create_ids("person", pd.DataFrame({"PATIENT_ID": ["p", "q"]}))
    return frames, reads


@pytest.mark.parametrize("size", [1, 2, 20])
def test_three_sources_have_stable_ids_and_independent_writes(
    dataset, monkeypatch, size, capsys
):
    builder = Builder(dataset)
    frames, reads = _sources(builder, monkeypatch, size)
    original_frames = {name: frame.copy(deep=True) for name, frame in frames.items()}
    visits = builder.visit_occurrence
    names = ("inpatient_spells", "ed_visits", "appointments")
    for code, name in enumerate(names, 9201):
        before = visits.data
        visits.person_id.decode_from(f"{name}.patient_id", "person")
        visits.visit_source_value.copy_from(f"{name}.label")
        visits.visit_start_date.copy_from(f"{name}.start", strip_time=True)
        visits.visit_concept_id.fill_with(code, where_source_table=name)
        pd.testing.assert_frame_equal(visits.data.iloc[: len(before)], before)
        assert "overwriting" not in capsys.readouterr().out
    assert visits.visit_occurrence_id.data.tolist() == [1, 2, 3, 4, 5, 6]
    assert visits.person_id.data.tolist() == [1, 2] * 3
    assert visits.visit_concept_id.data.tolist() == [9201, 9201, 9202, 9202, 9203, 9203]
    assert (
        visits.visit_start_date.data.tolist()
        == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")] * 3
    )
    before = visits.data
    visits.person_id.decode_from("ed_visits.patient_id", "person")
    visits.visit_source_value.copy_from("ed_visits.label")
    assert capsys.readouterr().out.count("overwriting 2 already mapped rows.") == 2
    pd.testing.assert_frame_equal(visits.data, before)
    assert visits.visit_occurrence_id.save_decode().tolist() == [1, 2, 3, 4, 5, 6]
    reads.clear()
    visits.visit_type_concept_id.fill_with(
        32817,
        where_source_table=["ED_VISITS", "appointments"],
        where_omop="visit_type_concept_id IS NULL",
    )
    visits.visit_end_date.copy_from("omop.visit_occurrence.visit_start_date")
    assert not reads
    assert visits.visit_type_concept_id.data.isna().tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert visits.visit_end_date._lineage is visits.visit_start_date._lineage
    visits.visit_source_value.fill_with("global")
    assert visits.visit_source_value.lineage.empty
    visits.visit_source_value.fill_with("ed", where_source_table="ed_visits")
    assert visits.visit_source_value.data.tolist() == [
        "global",
        "global",
        "ed",
        "ed",
        "global",
        "global",
    ]
    assert visits._source_lineage["source_table"].tolist() == [
        name for name in names for _ in range(2)
    ]
    for name in names:
        pd.testing.assert_frame_equal(frames[name], original_frames[name])
    visits.restart()
    assert visits._source_lineage.empty
    assert "visit_occurrence" not in builder._column_sources
    assert "visit_occurrence" not in builder._source_hashes


def test_decode_from_supports_explicit_crosswalk_key_alias(dataset, monkeypatch):
    builder = Builder(dataset)
    frames = {
        "inpatient_spells": pd.DataFrame({"SPELL_ID": ["s1", "s2"]}),
        "diagnoses": pd.DataFrame({"ENCOUNTER_ID": ["s2", "s1"]}),
    }

    def iterate(table):
        frame = frames[table]
        yield FrameChunk(frame, 0, len(frame) - 1, None, None, None, 1, None, 1)

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)
    builder.visit_occurrence.visit_occurrence_id.save_decode(
        source_keys="inpatient_spells.spell_id"
    )
    target = builder.condition_occurrence.visit_occurrence_id

    with pytest.raises(DecodeError, match="key_aliases"):
        target.decode_from("diagnoses.encounter_id", "visit_occurrence")

    target.decode_from(
        "diagnoses.encounter_id",
        "visit_occurrence",
        key_aliases={"encounter_id": "spell_id"},
    )

    assert target.data.tolist() == [2, 1]


def test_save_decode_registers_single_keys_from_multiple_sources(dataset, monkeypatch):
    builder = Builder(dataset)
    frames = {
        "inpatient_spells": pd.DataFrame(
            {"SPELL_ID": ["s1", "s2"], "LABEL": ["ip1", "ip2"]}
        ),
        "appointments": pd.DataFrame(
            {"APPOINTMENT_ID": ["a1", "a2"], "LABEL": ["ap1", "ap2"]}
        ),
        "diagnoses": pd.DataFrame({"ENCOUNTER_ID": ["a2", "s1", "s2", "a1"]}),
    }

    def iterate(table):
        frame = frames[table]
        yield FrameChunk(frame, 0, len(frame) - 1, None, None, None, 1, None, 1)

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)
    builder.visit_occurrence.visit_source_value.copy_from("inpatient_spells.label")
    builder.visit_occurrence.visit_source_value.copy_from("appointments.label")
    visit_id = builder.visit_occurrence.visit_occurrence_id
    assert visit_id.save_decode("inpatient_spells.spell_id").tolist() == [1, 2]
    assert visit_id.save_decode("appointments.appointment_id").tolist() == [3, 4]
    pd.testing.assert_series_equal(
        builder.lookup_ids("visit_occurrence", source_keys="diagnoses.encounter_id"),
        pd.Series([4, 1, 2, 3], dtype="Int64", name="visit_occurrence_id"),
    )
    crosswalk = builder.get_decode("visit_occurrence")
    assert len(crosswalk) == 4
    assert crosswalk.index.names == ["key_columns", "key_values"]

    target = builder.condition_occurrence.visit_occurrence_id
    target.decode_from("diagnoses.encounter_id", "visit_occurrence")
    assert target.data.tolist() == [4, 1, 2, 3]
    result = builder.to_result()
    pd.testing.assert_series_equal(result.crosswalks["visit_occurrence"], crosswalk)


def test_save_decode_rejects_colliding_keys_across_single_key_schemas(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    frames = {
        "inpatient_spells": pd.DataFrame({"SPELL_ID": ["same"]}),
        "appointments": pd.DataFrame({"APPOINTMENT_ID": ["same"]}),
    }

    def iterate(table):
        frame = frames[table]
        yield FrameChunk(frame, 0, len(frame) - 1, None, None, None, 1, None, 1)

    monkeypatch.setattr(builder, "iterate_source_chunks", iterate)
    visit_id = builder.visit_occurrence.visit_occurrence_id
    visit_id.save_decode("inpatient_spells.spell_id")

    with pytest.raises(DecodeError, match="globally unique"):
        visit_id.save_decode("appointments.appointment_id")

    assert builder.visit_occurrence.data["visit_occurrence_id"].tolist() == [1]
    assert "appointments" not in builder._column_sources["visit_occurrence"]


@pytest.mark.parametrize("size", [1, 3])
def test_filters_select_initial_contribution_then_only_update_existing_rows(
    dataset, monkeypatch, size
):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch, size)
    visits = builder.visit_occurrence
    visits.visit_source_value.copy_from(
        "ed_visits.label",
        where_source="number = 20",
    )
    assert visits.visit_source_value.data.tolist() == ["ed_visits-b"]
    visits.person_id.decode_from("ed_visits.patient_id", "person")
    assert visits.person_id.data.tolist() == [2]
    visits.visit_source_value.copy_from("appointments.label")
    visits.visit_concept_id.copy_from(
        "appointments.number",
        where_source_table=["appointments", "ed_visits"],
        where_source="number = 20",
        where_omop="visit_concept_id IS NULL",
    )
    assert visits.visit_concept_id.data.isna().tolist() == [True, True, False]
    before = visits.data
    lineage = visits.visit_concept_id.lineage
    visits.visit_concept_id.copy_from(
        "appointments.number", where_source_table="ed_visits"
    )
    pd.testing.assert_frame_equal(visits.data, before)
    pd.testing.assert_frame_equal(visits.visit_concept_id.lineage, lineage)
    visits.visit_concept_id.fill_with(
        99,
        where_source_table="appointments",
        where_source="number = 10",
        where_omop="visit_concept_id IS NULL",
    )
    assert visits.visit_concept_id.data.iloc[1:].tolist() == [99, 20]
    frames["ed_visits"].iloc[0, frames["ed_visits"].columns.get_loc("NUMBER")] = 11
    with pytest.raises(RowAlignmentError, match="changed"):
        visits.person_id.decode_from("ed_visits.patient_id", "person")


def test_empty_contribution_is_not_repopulated_and_target_filter_is_update_only(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    _, reads = _sources(builder, monkeypatch)
    counters = builder._next_ids.copy()
    visits = builder.visit_occurrence
    with pytest.raises(
        TransformationStateError, match="established source contribution"
    ):
        visits.person_id.decode_from(
            "appointments.patient_id",
            "person",
            where_omop="person_id IS NULL",
        )
    assert not reads and visits.data.empty and builder._next_ids == counters
    visits.person_id.decode_from(
        "appointments.patient_id", "person", where_source="number < 0"
    )
    assert visits.data.empty and builder._column_sources["visit_occurrence"] == {
        "appointments"
    }
    visits.visit_source_value.copy_from("appointments.label")
    assert visits.data.empty
    visits.person_id.decode_from("ed_visits.patient_id", "person")
    assert len(visits.data) == 2
    before = visits.data
    visits.visit_source_value.fill_with("unused", where_source_table="inpatient_spells")
    pd.testing.assert_frame_equal(visits.data, before)


@pytest.mark.parametrize(
    "selector", ["", [], ["ed_visits", "ED_VISITS"], ["unknown"], True]
)
def test_source_selectors_are_explicit_and_validated(dataset, monkeypatch, selector):
    builder = Builder(dataset)
    _sources(builder, monkeypatch)
    builder.visit_occurrence.person_id.decode_from("ed_visits.patient_id", "person")
    with pytest.raises(TransformationInstructionError, match="where_source_table"):
        builder.visit_occurrence.visit_concept_id.fill_with(
            9201, where_source_table=selector
        )


def test_late_chunk_failure_preserves_other_sources_and_all_state(
    dataset, monkeypatch, capsys
):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    visits = builder.visit_occurrence
    visits.visit_concept_id.copy_from("ed_visits.number")
    before, provenance, lineage = (
        visits.data,
        visits._source_lineage.copy(deep=True),
        visits.lineage,
    )
    concept = visits.visit_concept_id
    progress = (
        visits.row_count,
        concept.null_count,
        concept.source_columns,
        visits.contributing_tables,
    )
    assert progress[0] == len(before)
    assert progress[1] == before["visit_concept_id"].isna().sum()
    assert progress[2] == ("ed_visits.number",)
    assert progress[3] == ("ed_visits",)
    counters = builder._next_ids.copy()
    original = builder.iterate_source_chunks

    def broken_chunks(name):
        for i, chunk in enumerate(original(name)):
            yield chunk if i == 0 else chunk._replace(start=99)

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(builder, "iterate_source_chunks", broken_chunks)
        with pytest.raises(RowAlignmentError):
            visits.visit_concept_id.copy_from("appointments.number")
    pd.testing.assert_frame_equal(visits.data, before)
    pd.testing.assert_frame_equal(visits._source_lineage, provenance)
    pd.testing.assert_frame_equal(visits.lineage, lineage)
    assert (
        visits.row_count,
        concept.null_count,
        concept.source_columns,
        visits.contributing_tables,
    ) == progress
    assert builder._column_sources["visit_occurrence"] == {"ed_visits"}
    assert set(builder._source_hashes["visit_occurrence"]) == {"ed_visits"}
    assert builder._next_ids == counters
    assert not capsys.readouterr().out
    frames["ed_visits"].drop(columns="NUMBER", inplace=True)
    with pytest.raises(RowAlignmentError):
        visits.visit_concept_id.fill_with(99, where_source="number=10")
    pd.testing.assert_frame_equal(visits.data, before)


def test_decode_null_and_unknown_keys_remain_explicit(dataset, monkeypatch):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    frames["ed_visits"]["PATIENT_ID"] = ["p", None]
    visits = builder.visit_occurrence
    with pytest.raises(NullDecodeKeyError):
        visits.person_id.decode_from("ed_visits.patient_id", "person")
    visits.person_id.decode_from("ed_visits.patient_id", "person", allow_nulls=True)
    assert visits.person_id.data.isna().tolist() == [False, True]
    frames["appointments"]["PATIENT_ID"] = ["p", "unknown"]
    with pytest.raises(UnresolvedDecodeKeyError):
        visits.person_id.decode_from(
            "appointments.patient_id", "person", allow_nulls=True
        )
    assert len(visits.data) == 2


def test_combine_and_datetime_parts_share_scoped_write_semantics(dataset, monkeypatch):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    frames["ed_visits"]["YEAR"] = ["bad", 2024]
    target = builder.visit_occurrence
    target.person_id.decode_from("ed_visits.patient_id", "person")
    target.visit_source_value.copy_from(
        ["ed_visits.label", "ed_visits.number"],
        separator=":",
        where_source="number=10",
        where_omop="visit_source_value IS NULL",
    )
    assert target.visit_source_value.data.iloc[0] == "ed_visits-a:10"
    assert pd.isna(target.visit_source_value.data.iloc[1])
    target.visit_start_date.construct_datetime_from(
        "ed_visits.year",
        "ed_visits.month",
        "ed_visits.day",
        where_source_table="ED_VISITS",
        where_source="number=20",
        where_omop="visit_start_date IS NULL",
    )
    assert target.visit_start_date.data.isna().tolist() == [True, False]
    assert target.visit_start_date.data.iloc[1] == pd.Timestamp("2024-02-03")
    assert target.visit_start_date.lineage["source_row"].tolist() == [1]


def test_source_filtered_fill_is_atomic_across_contributions(
    dataset, monkeypatch, capsys
):
    builder = Builder(dataset)
    frames, reads = _sources(builder, monkeypatch)
    frames["ed_visits"].drop(columns="NUMBER", inplace=True)
    target = builder.visit_occurrence
    for source in ("appointments", "ed_visits"):
        target.person_id.decode_from(f"{source}.patient_id", "person")
    target.visit_source_value.fill_with("original")
    target.visit_source_value.fill_with("x" * 51, where_source_table="appointments")
    stored = repr(target.visit_source_value.issues)
    before = target.data
    capsys.readouterr()
    reads.clear()
    with pytest.raises(SQLFilterError, match="source ed_visits"):
        target.visit_source_value.fill_with(
            "changed",
            where_source_table=["appointments", "ed_visits"],
            where_source="number=10",
        )
    assert reads == ["appointments", "ed_visits"]
    pd.testing.assert_frame_equal(target.data, before)
    assert repr(target.visit_source_value.issues) == stored
    assert not capsys.readouterr().out


def test_datetime_vector_floor_retains_a_date_below_ns_range_as_issue(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    frames["ed_visits"]["START"] = pd.Series([pd.Timestamp.min, pd.NaT]).array
    builder.visit_occurrence.visit_start_date.copy_from(
        "ed_visits.start", strip_time=True
    )
    assert builder.visit_occurrence.visit_start_date.data.iloc[0] == pd.Timestamp.min
    assert builder.visit_occurrence.visit_start_date.issues


@pytest.mark.parametrize(
    "values",
    [
        pd.Series(["2024-01-02T23:59:00-11:00", "2024-01-03T00:01:00+14:00", None]),
        pd.Series(
            [datetime(2024, 1, 2, 23, tzinfo=timezone.utc), date(2024, 1, 3), None],
            dtype=object,
        ),
        pd.Series(pd.to_datetime(["2024-01-02T23:59:00", "2024-01-03T00:01:00", None])),
        pd.Series(
            pd.to_datetime(["2024-01-02T23:59:00Z", "2024-01-03T00:01:00Z", None])
        ),
    ],
)
@pytest.mark.parametrize("whole", [False, True])
def test_strip_time_preserves_local_dates_nulls_and_schema_dtype(
    dataset, monkeypatch, values, whole
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": values})
    chunk = FrameChunk(frame, 0, len(frame) - 1, None, None, None, 1, None, 1)
    if whole:
        monkeypatch.setattr(
            builder, "iterate_source_chunks", lambda table: iter([chunk])
        )
        target = builder.visit_occurrence
        reference = "ed_visits.value"
    else:
        target = builder.create_rowset("ed_visits", chunk, "visit_occurrence").table
        reference = "value"
    target.visit_start_date.copy_from(reference, strip_time=True)
    expected = pd.Series(
        pd.to_datetime(["2024-01-02", "2024-01-03", None]), name="visit_start_date"
    )
    pd.testing.assert_series_equal(target.visit_start_date.data, expected)
    assert target.visit_start_date.lineage["source_row"].tolist() == [0, 1, 2]
    target.visit_end_date.copy_from(
        "omop.visit_occurrence.visit_start_date",
        strip_time=True,
        where_omop="visit_start_date IS NOT NULL",
    )
    assert target.visit_end_date.data.dtype == "datetime64[ns]"
    pd.testing.assert_frame_equal(frame, pd.DataFrame({"VALUE": values}))


@pytest.mark.parametrize(
    "value", ["not-a-date", "2024-02-30", "1500-01-01", 1234, pd.Timestamp.min]
)
def test_strip_time_invalid_values_are_retained_with_issues(
    dataset, monkeypatch, value
):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    frames["ed_visits"]["START"] = ["2024-01-02T10:00:00", value]
    target = builder.visit_occurrence
    target.visit_start_date.copy_from("ed_visits.start", strip_time=True)
    assert target.visit_start_date.data.tolist() == [pd.Timestamp("2024-01-02"), value]
    assert target.visit_start_date.issues


def test_strip_time_filters_before_conversion_and_copy_retains_time_as_issue(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    frames, _ = _sources(builder, monkeypatch)
    frames["ed_visits"]["START"] = ["bad", "2024-01-03T12:00:00"]
    target = builder.visit_occurrence
    with pytest.raises(TransformationInstructionError, match="date destination"):
        target.visit_start_datetime.copy_from("ed_visits.start", strip_time=True)
    target.visit_start_date.copy_from(
        "ed_visits.start", strip_time=True, where_source="number=20"
    )
    assert target.visit_start_date.data.tolist() == [pd.Timestamp("2024-01-03")]
    target.visit_start_date.copy_from("ed_visits.start")
    assert target.visit_start_date.data.tolist() == [
        pd.Timestamp("2024-01-03T12:00:00")
    ]
    assert target.visit_start_date.issues
    with pytest.raises(SQLFilterError):
        target.visit_source_value.fill_with("bad", where_source="missing=1")
