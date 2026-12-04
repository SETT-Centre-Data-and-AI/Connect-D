import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

from connectd.config import PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import (
    RowAlignmentError,
    TransformationInstructionError,
)
from connectd.omop import Builder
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


def _sources(builder, monkeypatch, size):
    frames = {
        "demographics": pd.DataFrame(
            {
                "PATIENT_ID": ["p", "q", "r"],
                "YEAR_OF_DEATH": [None, 2024, 2025],
                "MONTH_OF_DEATH": [None, None, 2],
                "DAY_OF_DEATH": [None, None, 3],
            },
            index=[9, 9, 9],
        ),
        "diagnoses": pd.DataFrame(
            {
                "PATIENT_ID": ["p"],
                "YEAR_OF_DEATH": [2023],
                "MONTH_OF_DEATH": [4],
                "DAY_OF_DEATH": [5],
            }
        ),
    }

    def chunks(name):
        frame = frames[name]
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size].copy(deep=True), start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    builder.get_or_create_ids("person", pd.DataFrame({"PATIENT_ID": ["p", "q", "r"]}))
    return frames


@pytest.mark.parametrize("size", [1, 2, 20])
def test_death_decode_uses_person_ids_without_a_generated_column(
    dataset, monkeypatch, size
):
    builder = Builder(dataset)
    _sources(builder, monkeypatch, size)
    death = builder.death
    death.person_id.decode_from(
        "demographics.patient_id",
        "person",
        where_source="year_of_death IS NOT NULL",
    )
    death.death_date.construct_datetime_from(
        "demographics.year_of_death",
        "demographics.month_of_death",
        "demographics.day_of_death",
        month_fallback=1,
        day_fallback=1,
    )
    assert death.person_id.data.tolist() == [2, 3]
    assert death.death_date.data.tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2025-02-03"),
    ]
    assert tuple(death.data.columns) == builder.schema.get_table("death").column_names
    assert death._row_ids().tolist() == [2, 3]
    before, ids, lineage = death.data, death._row_ids().copy(), death.lineage
    death.person_id.decode_from("demographics.patient_id", "person")
    pd.testing.assert_frame_equal(death.data, before)
    pd.testing.assert_series_equal(death._row_ids(), ids)
    pd.testing.assert_frame_equal(death.lineage, lineage)
    death.cause_source_value.fill_with("selected", where_omop="person_id=2")
    assert death.cause_source_value.data.iloc[0] == "selected"
    assert pd.isna(death.cause_source_value.data.iloc[1])
    death.person_id.decode_from("diagnoses.patient_id", "person")
    death.death_date.construct_datetime_from(
        "diagnoses.year_of_death",
        "diagnoses.month_of_death",
        "diagnoses.day_of_death",
    )
    assert death.person_id.data.tolist() == [2, 3, 1]
    assert death._row_ids().tolist() == [2, 3, 4]
    pd.testing.assert_frame_equal(
        death.data.iloc[:2],
        before.assign(cause_source_value=pd.array(["selected", None], dtype="string")),
    )
    result = builder.to_result()
    assert result.tables["death"]["person_id"].tolist() == [2, 3, 1]
    assert tuple(result.tables["death"].columns) == death.definition.column_names
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


def test_keyless_late_failure_preserves_ids_and_restart_clears_identity(
    dataset, monkeypatch
):
    builder = Builder(dataset)
    frames = _sources(builder, monkeypatch, 1)
    death = builder.death
    death.person_id.decode_from(
        "demographics.patient_id", "person", where_source="year_of_death IS NOT NULL"
    )
    before, ids = death.data, death._row_ids().copy()
    counters = builder._next_ids.copy()
    frames["diagnoses"] = pd.concat([frames["diagnoses"]] * 2, ignore_index=True)
    frames["diagnoses"]["YEAR_OF_DEATH"] = [2024, "bad"]
    original = builder.iterate_source_chunks

    def broken_chunks(name):
        for i, chunk in enumerate(original(name)):
            yield chunk if i == 0 else chunk._replace(start=99)

    with monkeypatch.context() as patch:
        patch.setattr(builder, "iterate_source_chunks", broken_chunks)
        with pytest.raises(RowAlignmentError):
            death.cause_source_value.copy_from("diagnoses.year_of_death")
    pd.testing.assert_frame_equal(death.data, before)
    pd.testing.assert_series_equal(death._row_ids(), ids)
    assert builder._next_ids == counters
    assert builder._column_sources["death"] == {"demographics"}
    death.restart()
    assert death._row_ids().empty and death._source_lineage.empty
    assert "death" not in builder._next_ids
    death.person_id.decode_from(
        "demographics.patient_id", "person", where_source="year_of_death IS NOT NULL"
    )
    assert death._row_ids().tolist() == [2, 3]


@pytest.mark.parametrize(
    "target,column",
    [("death", "cause_source_value"), ("cdm_source", "cdm_source_name")],
)
def test_keyless_copy_update_and_same_target_copy_are_generic(
    dataset, monkeypatch, target, column
):
    builder = Builder(dataset)
    frame = pd.DataFrame(
        {"VALUE": ["first", "second"], "replacement": ["FIRST", "SECOND"]}
    )
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda name: iter([_chunk(frame)])
    )
    table = builder[target]
    table[column].copy_from("demographics.value")
    assert table[column].data.tolist() == ["first", "second"]
    table[column].copy_from(
        "demographics.replacement",
        where_omop=f"{column}='second'",
    )
    assert table[column].data.tolist() == ["first", "SECOND"]
    table[column].copy_from(f"omop.{target}.{column}", where_omop=f"{column}='SECOND'")
    assert table[column].data.tolist() == ["first", "SECOND"]
    assert table._row_ids().tolist() == [1, 2]
    assert tuple(table.data.columns) == table.definition.column_names


def test_empty_keyless_contribution_stays_empty(dataset, monkeypatch):
    builder = Builder(dataset)
    _sources(builder, monkeypatch, 1)
    builder.death.person_id.decode_from(
        "demographics.patient_id", "person", where_source="year_of_death < 0"
    )
    builder.death.person_id.decode_from("demographics.patient_id", "person")
    assert builder.death.data.empty and builder.death._row_ids().empty
    assert builder._column_sources["death"] == {"demographics"}
    assert "death" not in builder._next_ids


def test_keyless_rowset_submission_reuses_identity_not_foreign_key(dataset):
    builder = Builder(dataset)
    builder.get_or_create_ids("person", pd.DataFrame({"PATIENT_ID": ["p", "q"]}))
    frame = pd.DataFrame({"PATIENT_ID": ["p", "p"], "VALUE": ["a", "b"]})
    first = builder.create_rowset("demographics", _chunk(frame), "death")
    first.table.person_id.decode_from("patient_id", "person")
    first.table.cause_source_value.copy_from("value")
    builder.add_rowset(first)
    assert builder.death.person_id.data.tolist() == [1, 1]
    assert builder.death._row_ids().tolist() == [1, 2]
    repeat = builder.create_rowset("demographics", _chunk(frame), "death")
    repeat.table.cause_source_value.fill_with("updated", where_source="value='b'")
    # Only the explicitly built column is resubmitted; person_id must survive.
    builder.add_rowset(repeat)
    assert repeat.lineage["target_id"].tolist() == [1, 2]
    assert builder.death.person_id.data.tolist() == [1, 1]
    assert len(builder.death.data) == 2
    builder.add_rowset(repeat)
    assert builder.death._row_ids().tolist() == [1, 2]
    builder.assemble_tables()
    assert builder.death._row_ids().tolist() == [1, 2]
    assert not builder._alignment_issues


def test_keyless_raw_batches_and_rowsets_have_independent_internal_ids(dataset):
    builder = Builder(dataset)
    raw = builder.schema.create_empty_table("death").reindex(range(1))
    raw["person_id"] = pd.Series([42], dtype="Int64")
    builder.add_batch("death", raw)
    rows = builder.create_rowset(
        "demographics", _chunk(pd.DataFrame({"VALUE": ["later"]})), "death"
    )
    rows.table.cause_source_value.copy_from("value")
    builder.add_rowset(rows)
    assert builder.death._row_ids().tolist() == [1, 2]
    assert builder.death.person_id.data.iloc[0] == 42
    assert rows.lineage["target_id"].tolist() == [2]
    assert (
        tuple(builder.assemble_tables()["death"].columns)
        == builder.schema.get_table("death").column_names
    )


def test_keyless_helpers_do_not_expose_internal_ids_as_decode_keys(dataset):
    builder = Builder(dataset)
    with pytest.raises(TransformationInstructionError, match="integer primary key"):
        builder.allocate_ids("death")
    with pytest.raises(TransformationInstructionError, match="integer primary key"):
        builder.death.person_id.save_decode("demographics.patient_id")
    with pytest.raises(TransformationInstructionError, match="integer primary key"):
        builder.get_or_create_ids("death", pd.DataFrame({"PATIENT_ID": ["p"]}))
    with pytest.raises(TransformationInstructionError, match="non-vocabulary"):
        builder.create_rowset(
            "demographics", _chunk(pd.DataFrame({"VALUE": ["a"]})), "concept_synonym"
        )
    assert not builder._next_ids


@pytest.mark.parametrize("invalid", [[1, 1], [1, None], [0, 2], ["a", "b"]])
def test_keyless_rowset_alignment_checks_internal_ids(dataset, invalid):
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "demographics", _chunk(pd.DataFrame({"VALUE": ["a", "b"]})), "death"
    )
    rows.lineage["target_id"] = invalid
    with pytest.raises(RowAlignmentError, match="internal row IDs"):
        rows.validate_alignment()


def test_keyless_translation_expands_and_reuses_internal_branches(
    dataset, monkeypatch, local_mapping_registry
):
    rows = []
    for number in (101, 102):
        row = {}
        for prefix, identifier, code, vocabulary, standard in (
            ("source", 1, "A", "TEST", ""),
            ("target", number, str(number), "SNOMED", "S"),
        ):
            values = dict(
                concept_id=str(identifier),
                concept_code=code,
                concept_name=code,
                vocabulary_id=vocabulary,
                domain_id="Condition",
                standard_concept=standard,
                valid_start_date="20000101",
                valid_end_date="20991231",
                invalid_reason="",
            )
            row.update({f"{prefix}_{field}": values[field] for field in CONCEPT_FIELDS})
        rows.append(row)
    path = local_mapping_registry.register("test.csv", "source", "target", rows)
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A", "A"]})
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda name: iter([_chunk(frame)])
    )
    builder.death.cause_source_value.copy_from("demographics.value")
    options = dict(
        vocabulary_maps=path,
        source_vocabularies="source",
        target_vocabularies="target",
        allow_many=True,
    )
    builder.death.cause_concept_id.map_from("demographics.value", **options)
    assert builder.death.cause_concept_id.data.tolist() == [101, 101, 102, 102]
    assert builder.death._row_ids().tolist() == [1, 2, 3, 4]
    before, lineage = builder.death.data, builder.death.lineage
    builder.death.cause_concept_id.map_from("demographics.value", **options)
    pd.testing.assert_frame_equal(builder.death.data, before)
    pd.testing.assert_frame_equal(builder.death.lineage, lineage)
    assert tuple(builder.death.data.columns) == builder.death.definition.column_names
