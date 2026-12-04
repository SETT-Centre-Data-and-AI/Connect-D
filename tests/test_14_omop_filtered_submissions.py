import csv

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk
from valediction.validation.issues import IssueType

from connectd.config import PATH_MAPPINGS, PATH_SYNTHETIC, PATH_VOCABULARIES
from connectd.dataset import Dataset
from connectd.exceptions import (
    RowAlignmentError,
    SQLFilterError,
    TransformationInstructionError,
    TransformationStateError,
    VocabularyDomainError,
    VocabularyIntegrityError,
    VocabularySelectionError,
    VocabularyStandardError,
)
from connectd.issues import ConnectDIssueType
from connectd.omop import Builder
from connectd.omop.filtering import _where_positions
from connectd.omop.terminology import VocabularyResolver
from connectd.vocabulary import CONCEPT_FIELDS


@pytest.fixture(scope="module")
def dataset():
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    assert source.validate(feedback=False)
    return source


def _chunk(frame, start=0):
    return FrameChunk(
        frame, start, start + len(frame) - 1, None, None, None, 1, None, 1
    )


def _clinical_rows():
    rows = []

    def concept(identifier, code, vocabulary, domain):
        return {
            "concept_id": str(identifier),
            "concept_code": code,
            "concept_name": code,
            "vocabulary_id": vocabulary,
            "domain_id": domain,
            "standard_concept": "S" if vocabulary == "SNOMED" else "",
            "valid_start_date": "20000101",
            "valid_end_date": "20991231",
            "invalid_reason": "",
        }

    sources = {
        "A": concept(100, "A", "ICD10", "Condition"),
        "B": concept(101, "B", "ICD10", "Observation"),
        "C": concept(102, "C", "ICD10", "Condition"),
    }
    targets = {
        200: concept(200, "target-200", "SNOMED", "Condition"),
        201: concept(201, "target-201", "SNOMED", "Observation"),
        202: concept(202, "target-202", "SNOMED", "Condition"),
    }
    for code, identifier in (
        ("A", 201),
        ("A", 200),
        ("A", 202),
        ("B", 201),
        ("C", 0),
    ):
        row = {f"icd_{key}": value for key, value in sources[code].items()}
        row.update(
            {f"snomed_{key}": value for key, value in targets[identifier].items()}
            if identifier
            else {f"snomed_{key}": "" for key in CONCEPT_FIELDS}
        )
        if not identifier:
            row["snomed_concept_id"] = "0"
        row["mapping_status"] = "provisional" if identifier else "ready"
        rows.append(row)
    return rows


@pytest.fixture
def mapping(local_mapping_registry):
    return local_mapping_registry.register(
        "clinical.csv", "icd", "snomed", _clinical_rows()
    )


def _translate(column, mapping, **options):
    return column.map_from(
        "value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        **options,
    )


@pytest.mark.parametrize("where", [None, "", "   ", "VALUE IS NULL OR VALUE >= 2"])
def test_sql_selection_preserves_positions_dtypes_and_nulls(where):
    frame = pd.DataFrame(
        {
            "VALUE": pd.array([None, 1, 2, 3], dtype="Int64"),
            "__connectd_position": pd.array(["x", "y", "z", "w"], dtype="string"),
        },
        index=[9, 9, 2, 1],
    )
    before = frame.copy(deep=True)
    positions = _where_positions(frame, where, context="test")
    assert positions.tolist() == (
        [0, 2, 3] if where and where.strip() else [0, 1, 2, 3]
    )
    assert frame.iloc[positions]["VALUE"].dtype == frame["VALUE"].dtype
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("where", ["missing = 1", "VALUE = (", "VALUE = 1; SELECT 1"])
def test_sql_errors_are_explicit_even_with_no_rows(where, empty):
    frame = pd.DataFrame({"VALUE": pd.array([] if empty else [1], dtype="Int64")})
    with pytest.raises(SQLFilterError, match="Invalid test filter"):
        _where_positions(frame, where, context="test")


def test_sql_rejects_non_string_predicate_and_ambiguous_columns():
    with pytest.raises(SQLFilterError, match="string or None"):
        _where_positions(pd.DataFrame(), True, context="test")
    with pytest.raises(SQLFilterError, match="unique column"):
        _where_positions(
            pd.DataFrame([[1, 2]], columns=["a", "A"]), "a=1", context="test"
        )


def test_source_where_keeps_repeated_positions_branches_and_chunk_offsets(dataset):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A", None, "B"]}, index=[8, 8, 8])
    rows = builder.create_rowset(
        "diagnoses",
        _chunk(frame, 20),
        "observation",
        positions=[2, 0, 2, 1],
        branches=["b", "a", "c", "missing"],
        where_source="VALUE IS NOT NULL AND VALUE = 'B'",
    )
    assert rows.lineage["source_position"].tolist() == [2, 2]
    assert rows.lineage["source_row"].tolist() == [22, 22]
    assert rows.lineage["mapping_branch"].tolist() == ["b", "c"]
    assert rows.data["observation_id"].tolist() == [1, 2]
    rows.table.observation_source_value.copy_from("value")
    assert rows.data["observation_source_value"].tolist() == ["B", "B"]
    with pytest.raises(SQLFilterError, match="Invalid source diagnoses"):
        builder.create_rowset(
            "diagnoses", _chunk(frame), "observation", where_source="missing=1"
        )
    assert builder._next_ids["observation"] == 3


def test_entity_filter_precedes_crosswalk_registration(dataset):
    builder = Builder(dataset)
    frame = pd.DataFrame({"LSOA": ["a", None, "b", "a"]})
    rows = builder.create_entity_rowset(
        "demographics",
        _chunk(frame, 10),
        "location",
        ["LSOA"],
        where_source="LSOA IS NOT NULL",
    )
    assert rows.lineage["source_row"].tolist() == [10, 12]
    assert builder.get_decode("location").tolist() == [1, 2]
    empty = builder.create_entity_rowset(
        "demographics",
        _chunk(frame),
        "location",
        ["LSOA"],
        where_source="LSOA = 'b'",
    )
    assert empty.data.empty
    assert builder._next_ids["location"] == 3


@pytest.mark.parametrize("allow_many", [False, True])
def test_mapping_filter_precedes_cardinality_and_domain_checks(mapping, allow_many):
    resolver = VocabularyResolver.from_csv(mapping, "condition", domains=("Condition",))
    result = resolver.resolve(
        pd.Series(["A", "B", "missing", None, "A"], index=[7] * 5),
        "condition",
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="domain_id = 'Condition' AND vocabulary_id = 'SNOMED'",
        allow_many=allow_many,
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].tolist() == (
        [200, 202, 200, 202] if allow_many else [200, 200]
    )
    assert result["input_row"].tolist() == ([0, 0, 4, 4] if allow_many else [0, 4])
    assert result["standard_concept"].tolist() == ["S"] * len(result)
    with pytest.raises(VocabularyDomainError, match="expected domain"):
        resolver.resolve(
            pd.Series(["A"]),
            "condition",
            source_vocabularies="icd",
            target_vocabularies="snomed",
        )


def test_mapping_standard_flag_is_exact_and_filtered_before_enforcement(
    mapping, local_mapping_registry
):
    vocabulary = local_mapping_registry.inventory("snomed", "SNOMED")
    frame = pd.read_csv(vocabulary, dtype="string", keep_default_na=False)
    frame.loc[frame["concept_id"].eq("201"), "standard_concept"] = "C"
    frame.to_csv(vocabulary, index=False)
    resolver = VocabularyResolver.from_csv(mapping, "test")
    options = dict(source_vocabularies="icd", target_vocabularies="snomed")
    result = resolver.resolve(pd.Series(["A"]), "test", **options)
    assert result["standard_concept"].tolist() == ["C"]
    assert result["outcome"].tolist() == ["permitted_non_standard"]
    result = resolver.resolve(
        pd.Series(["A"]),
        "test",
        **options,
        where_mapping="standard_concept = 'S'",
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].tolist() == [200]
    result = resolver.resolve(
        pd.Series(["A"]), "test", **options, enforce_standard_vocabularies=True
    )
    assert result["concept_id"].tolist() == [200]
    with pytest.raises(VocabularyStandardError, match="not standard"):
        resolver.resolve(
            pd.Series(["B"]), "test", **options, enforce_standard_vocabularies=True
        )


def test_mapping_nulls_zero_matches_and_invalid_filters(mapping):
    resolver = VocabularyResolver.from_csv(mapping, "test")
    options = dict(source_vocabularies="icd", target_vocabularies="snomed")
    unknown = resolver.resolve(
        pd.Series(["C", "missing", None]),
        "test",
        **options,
        where_mapping="domain_id IS NULL AND concept_id IS NULL",
    )
    assert len(unknown) == 2
    assert unknown["concept_id"].isna().all()
    assert unknown["input_row"].tolist() == [1, 2]
    assert unknown["outcome"].tolist() == ["unmapped", "missing"]
    empty = resolver.resolve(
        pd.Series(["A"]), "test", **options, where_mapping="concept_id < 0"
    )
    assert empty.empty and str(empty["input_row"].dtype) == "int64"
    with pytest.raises(SQLFilterError, match="Invalid mapping test"):
        resolver.resolve(
            pd.Series([], dtype="string"), "test", **options, where_mapping="missing=1"
        )


def test_mapping_filter_does_not_hide_invalid_resource_metadata(
    mapping, local_mapping_registry
):
    vocabulary = local_mapping_registry.inventory("snomed", "SNOMED")
    frame = pd.read_csv(vocabulary, dtype="string", keep_default_na=False)
    frame.loc[0, "valid_end_date"] = "not-a-date"
    frame.to_csv(vocabulary, index=False)
    with pytest.raises(VocabularyIntegrityError, match="invalid validity dates"):
        VocabularyResolver.from_csv(mapping, "test")


@pytest.mark.parametrize("size", [1, 2, 20])
def test_multisource_translation_is_stable_and_preserves_other_contributions(
    dataset, mapping, monkeypatch, size
):
    builder = Builder(dataset)
    names = ("appointments", "inpatient_spells", "ed_visits")
    frames = {name: pd.DataFrame({"VALUE": ["A", "B"]}) for name in names}
    reads = []

    def chunks(name):
        reads.append(name)
        frame = frames[name]
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    table = builder.observation
    for name in names:
        table.observation_source_value.copy_from(f"{name}.value")
        table.value_as_string.fill_with(name, where_source_table=name)
        before = table.data
        unrelated = ~table._source_lineage["source_table"].eq(name)
        table.observation_concept_id.map_from(
            f"{name}.value",
            vocabulary_maps=mapping,
            source_vocabularies="icd",
            target_vocabularies="snomed",
            where_mapping="domain_id='Condition'",
            allow_many=True,
        )
        pd.testing.assert_frame_equal(
            table.data.loc[unrelated[unrelated].index],
            before.loc[unrelated[unrelated].index],
        )
        assert reads[-1] == name
    before, lineage, resolution = (
        table.data,
        table.lineage,
        table.observation_concept_id.resolution,
    )
    for name in names:
        table.observation_concept_id.map_from(
            f"{name}.value",
            vocabulary_maps=mapping,
            source_vocabularies="icd",
            target_vocabularies="snomed",
            where_mapping="domain_id='Condition'",
            allow_many=True,
        )
    pd.testing.assert_frame_equal(table.data, before)
    pd.testing.assert_frame_equal(table.lineage, lineage)
    pd.testing.assert_frame_equal(table.observation_concept_id.resolution, resolution)
    assert len(table.data) == 9 and table.observation_id.data.is_unique
    assert not table._source_lineage.duplicated(
        ["source_table", "source_row", "mapping_branch"]
    ).any()
    reads.clear()
    table.observation_concept_id.map_from(
        "omop.observation.observation_source_value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="concept_id < 0",
    )
    assert not reads
    pd.testing.assert_frame_equal(table.data, before)
    pd.testing.assert_frame_equal(table.observation_concept_id.resolution, resolution)
    builder.assemble_tables()
    pd.testing.assert_frame_equal(table.lineage, lineage)
    assert not builder._alignment_issues


def test_existing_mapping_branches_outside_target_filter_are_not_overwritten(
    dataset, mapping, monkeypatch, local_mapping_registry
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A"]})
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda name: iter([_chunk(frame)])
    )
    table = builder.observation
    table.observation_source_value.copy_from("diagnoses.value")
    options = dict(
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="domain_id='Condition'",
        allow_many=True,
    )
    table.observation_concept_id.map_from("diagnoses.value", **options)
    table.value_as_string.fill_with("keep")
    before = table.data
    previous = table.observation_concept_id.resolution
    local_mapping_registry.add_concept(
        "snomed",
        "SNOMED",
        {
            "concept_id": "203",
            "concept_code": "target-203",
            "concept_name": "target-203",
            "vocabulary_id": "SNOMED",
            "domain_id": "Condition",
            "standard_concept": "S",
            "valid_start_date": "20000101",
            "valid_end_date": "20991231",
            "invalid_reason": "",
        },
    )
    local_mapping_registry.add_edge(mapping, "icd", "snomed", "A", "target-203")
    result = table.observation_concept_id.map_from(
        "diagnoses.value",
        **options,
        where_omop="observation_id=1",
    )
    assert result["concept_id"].tolist() == [200, 203]
    assert table.observation_id.data.tolist() == [1, 2, 3]
    assert table.observation_concept_id.data.tolist() == [200, 202, 203]
    assert table.value_as_string.data.tolist() == ["keep"] * 3
    pd.testing.assert_frame_equal(table.data.iloc[[1]], before.iloc[[1]])
    pd.testing.assert_frame_equal(
        table.observation_concept_id.resolution.iloc[[1]], previous.iloc[[1]]
    )
    before, resolution = table.data, table.observation_concept_id.resolution
    table.observation_concept_id.map_from(
        "diagnoses.value",
        **options,
        where_source="value='not-present'",
    )
    pd.testing.assert_frame_equal(table.data, before)
    pd.testing.assert_frame_equal(table.observation_concept_id.resolution, resolution)


@pytest.mark.parametrize("allow_many", [False, True])
def test_staged_mapping_filter_aligns_all_columns_ids_and_lineage(
    dataset, mapping, allow_many
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["B", "A", "C", "A"]}, index=[4] * 4)
    rows = builder.create_rowset("diagnoses", _chunk(frame, 30), "condition_occurrence")
    rows.table.condition_source_value.copy_from("value")
    result = _translate(
        rows.table.condition_concept_id,
        mapping,
        where_mapping="domain_id = 'Condition'",
        allow_many=allow_many,
    )
    expected = [30, 31, 32, 33, 31, 33] if allow_many else [30, 31, 32, 33]
    assert rows.lineage["source_row"].tolist() == expected
    assert result["input_row"].tolist() == ([1, 1, 3, 3] if allow_many else [1, 3])
    assert rows.data["condition_source_value"].tolist() == (
        ["B", "A", "C", "A", "A", "A"] if allow_many else ["B", "A", "C", "A"]
    )
    assert rows.data["condition_occurrence_id"].tolist() == (
        [1, 2, 3, 4, 5, 6] if allow_many else [1, 2, 3, 4]
    )
    main = rows.table.condition_concept_id
    copied = rows.table.condition_source_value
    assert main.lineage["source_row"].tolist() == (
        [31, 33, 31, 33] if allow_many else [31, 33]
    )
    assert copied.lineage["source_row"].tolist() == expected
    builder.add_rowset(rows)
    assert builder.condition_occurrence.lineage["source_row"].tolist() == expected
    assert builder.condition_occurrence.lineage["target_row"].tolist() == list(
        range(len(expected))
    )


@pytest.mark.parametrize("size", [1, 2, 10])
@pytest.mark.parametrize("allow_many", [False, True])
def test_fresh_root_filter_and_subsequent_source_alignment(
    dataset, mapping, monkeypatch, size, allow_many
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["B", "A", "C", "A"]}, index=[5] * 4)

    def chunks(table):
        assert table == "diagnoses"
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    column = builder.condition_occurrence.condition_concept_id
    column.map_from(
        "diagnoses.value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="domain_id = 'Condition'",
        allow_many=allow_many,
    )
    builder.condition_occurrence.condition_source_value.copy_from("diagnoses.value")
    assert builder.condition_occurrence.condition_source_value.data.tolist() == [
        "A"
    ] * (4 if allow_many else 2)
    before = builder.condition_occurrence.data
    ids = builder._next_ids.copy()
    skipped = column.map_from(
        "diagnoses.value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="concept_id < 0",
    )
    assert skipped.empty
    pd.testing.assert_frame_equal(builder.condition_occurrence.data, before)
    assert builder._next_ids == ids


@pytest.mark.parametrize("size", [1, 3])
def test_filtering_native_diagnoses_before_person_decode_preserves_alignment(
    dataset, mapping, monkeypatch, size
):
    builder = Builder(dataset)
    builder.get_or_create_ids("person", pd.DataFrame({"PATIENT_ID": ["p", "q"]}))
    frame = pd.DataFrame(
        {"VALUE": ["A", "B", "target-200"], "PATIENT_ID": ["p", "missing", "q"]}
    )

    def chunks(table):
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    column = builder.condition_occurrence.condition_concept_id
    result = column.map_from(
        "diagnoses.value",
        vocabulary_maps=mapping,
        source_vocabularies=["ICD", "SNOMED"],
        target_vocabularies=["ICD", "SNOMED"],
        where_mapping="domain_id = 'Condition'",
    )
    builder.condition_occurrence.person_id.decode_from(
        "diagnoses.patient_id", "person", allow_nulls=False
    )
    assert result["concept_id"].tolist() == [100, 200]
    assert builder.condition_occurrence.person_id.data.tolist() == [1, 2]
    assert builder.condition_occurrence.person_id.lineage["source_row"].tolist() == [
        0,
        2,
    ]
    assert builder.condition_occurrence.condition_concept_id.lineage[
        "source_row"
    ].tolist() == [0, 2]


def test_same_omop_source_filter_preserves_unselected_staged_and_root_rows(
    dataset, mapping, monkeypatch
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A", "B"]})
    rows = builder.create_rowset("diagnoses", _chunk(frame), "observation")
    rows.table.observation_source_value.copy_from("value")
    rows.table.observation_concept_id.map_from(
        "omop.observation.observation_source_value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="domain_id = 'Condition'",
    )
    assert rows.data["observation_source_value"].tolist() == ["A", "B"]
    assert rows.table.observation_concept_id.data.iloc[0] == 200
    assert pd.isna(rows.table.observation_concept_id.data.iloc[1])
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda table: iter([_chunk(frame)])
    )
    builder.observation.observation_source_value.copy_from("diagnoses.value")
    before = builder.observation.data
    builder.observation.observation_concept_id.map_from(
        "omop.observation.observation_source_value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="domain_id = 'Condition'",
    )
    pd.testing.assert_frame_equal(builder.observation.data.iloc[[1]], before.iloc[[1]])
    assert builder.observation.observation_concept_id.data.iloc[0] == 200


def test_overlapping_submissions_overwrite_changed_columns_and_append_new_rows(
    dataset, mapping, capsys
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A", "B", "C"]})
    first = builder.create_rowset(
        "diagnoses", _chunk(frame, 10), "observation", positions=[0, 1]
    )
    first.table.observation_source_value.copy_from("value")
    _translate(first.table.observation_concept_id, mapping)
    builder.add_rowset(first)
    frame.loc[0, "VALUE"] = "B"
    repeat = builder.create_rowset("diagnoses", _chunk(frame, 10), "observation")
    repeat.table.observation_source_value.copy_from("value")
    _translate(repeat.table.observation_concept_id, mapping)
    subset = repeat._selected(pd.Index([2], dtype="int64"))
    assert len(subset.table.observation_concept_id.resolution) == 1
    assert subset.table.observation_concept_id.resolution["concept_id"].tolist() == [0]
    assert (
        subset.table.observation_concept_id._lineage[0]
        is subset.table.observation_source_value._lineage[0]
    )
    builder.add_rowset(repeat)
    builder.add_rowset(repeat)
    assert builder.observation.observation_source_value.data.tolist() == ["B", "B", "C"]
    assert builder.observation.observation_id.data.tolist() == [1, 2, 5]
    assert builder.observation.lineage["source_row"].tolist() == [10, 11, 12]
    assert builder.observation.lineage["target_row"].tolist() == [0, 1, 2]
    assert (
        "2 rows already mapped; overwrote 2 columns; appended 1 rows"
        in capsys.readouterr().out
    )
    assert repeat.data["observation_id"].tolist() == [1, 2, 5]
    with pytest.raises(TransformationStateError, match="Submitted"):
        repeat.table.observation_source_value.fill_with("changed")


def test_stable_multistep_expansion_branches_ignore_generated_ids(dataset, mapping):
    builder = Builder(dataset)
    branches = []
    for _ in range(2):
        rows = builder.create_rowset(
            "diagnoses",
            _chunk(pd.DataFrame({"VALUE": ["A"]})),
            "observation",
        )
        _translate(rows.table.observation_concept_id, mapping, allow_many=True)
        _translate(
            rows.table.observation_source_concept_id,
            mapping,
            where_mapping="domain_id = 'Condition'",
            allow_many=True,
        )
        branches.append(rows.lineage["mapping_branch"].tolist())
        assert len(set(branches[-1])) == 6
        builder.add_rowset(rows)
        builder.allocate_ids("observation", 20)
    assert branches[0] == branches[1]
    assert len(builder.observation.data) == 6
    assert len(builder._submitted_rows["observation"]) == 6


def test_sources_targets_and_explicit_branches_are_independent(dataset):
    builder = Builder(dataset)
    chunk = _chunk(pd.DataFrame({"VALUE": ["A"]}))
    for source, target, branch in (
        ("diagnoses", "observation", "0"),
        ("demographics", "observation", "0"),
        ("diagnoses", "condition_occurrence", "0"),
        ("diagnoses", "observation", "another-event"),
    ):
        builder.add_rowset(
            builder.create_rowset(source, chunk, target, branches=[branch])
        )
    assert len(builder.observation.data) == 3
    assert len(builder.condition_occurrence.data) == 1
    builder.observation.restart()
    builder.add_rowset(builder.create_rowset("diagnoses", chunk, "observation"))
    builder.add_rowset(
        builder.create_rowset("diagnoses", chunk, "condition_occurrence")
    )
    assert builder.observation.observation_id.data.tolist() == [1]
    assert len(builder.condition_occurrence.data) == 1


def test_failed_submission_does_not_publish_registry_batches_or_lineage(dataset):
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "diagnoses", _chunk(pd.DataFrame({"VALUE": ["A"]})), "observation"
    )
    rows.lineage.at[0, "target_id"] = 999
    reserved = builder._next_ids.copy()
    with pytest.raises(RowAlignmentError, match="target IDs"):
        builder.add_rowset(rows)
    assert not builder._submitted_rows
    assert not builder._rowset_branches
    assert not builder._batches["observation"]
    assert builder.observation.lineage.empty
    assert builder._next_ids == reserved and not rows._submitted
    rows.lineage.at[0, "target_id"] = rows._data.at[0, "observation_id"]
    rows.table.observation_source_value.fill_with("valid")
    builder.add_rowset(rows)
    assert len(builder.observation.data) == 1


def test_all_filtered_rowset_retains_established_rows(dataset, mapping):
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "diagnoses", _chunk(pd.DataFrame({"VALUE": ["A"]})), "observation"
    )
    result = _translate(
        rows.table.observation_concept_id, mapping, where_mapping="concept_id < 0"
    )
    assert result.empty and rows.table.observation_concept_id.resolution is None
    assert len(rows.data) == 1
    rows.table.observation_source_value.copy_from("value")
    builder.add_rowset(rows)
    builder.add_rowset(rows)
    assert len(builder.observation.data) == 1 and builder._submitted_rows
    assert len(builder._rowset_branches) == 1


@pytest.mark.parametrize("size", [1, 10])
def test_unmapped_issues_follow_expansion_and_scoped_corrections(
    dataset, mapping, monkeypatch, size
):
    builder = Builder(dataset, chunk_size=size)
    source = pd.DataFrame(
        {"value": ["A", "unknown", "C"], "long_value": ["x" * 51, "unknown", "C"]}
    )
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda table: iter(
            [
                _chunk(source.iloc[start : start + size].copy(), start)
                for start in range(0, len(source), size)
            ]
        ),
    )
    table = builder.condition_occurrence
    column = table.condition_concept_id
    table.condition_source_value.copy_from(
        "diagnoses.long_value",
    )
    options = dict(
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        allow_many=True,
        where_mapping="domain_id = 'Condition' OR concept_id IS NULL",
    )
    column.map_from("diagnoses.value", **options)
    before = table.data
    assert len(before) == 4
    column.map_from("diagnoses.value", **options)
    pd.testing.assert_frame_equal(table.data, before)
    inherited = table.condition_source_value.issues.get(
        table.name,
        "condition_source_value",
        IssueType.TEXT_TOO_LONG,
    )[0]
    assert inherited.inspect(additional_columns=True, print_header=False)[
        "condition_occurrence_id"
    ].tolist() == [1, 4]
    kind = ConnectDIssueType.VOCABULARY_MISMATCH
    issue = column.issues.get(table.name, column.name, kind)[0]
    inspected = issue.inspect(additional_columns=True, print_header=False)
    assert inspected["condition_occurrence_id"].tolist() == [2]
    table.condition_source_value.fill_with("unrelated")
    column.fill_with(0, where_omop="condition_occurrence_id = 2")
    assert not column.issues.get(table.name, column.name, kind)
    result = builder.to_result()
    assert not result.issues.get(table.name, column.name, kind)
    assert not any(item.code == "vocabulary" for item in result.report.issues)


def test_empty_source_where_does_not_allocate_ids(dataset):
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "diagnoses",
        _chunk(pd.DataFrame({"VALUE": ["A"]})),
        "observation",
        where_source="VALUE = 'not-present'",
    )
    assert rows.data.empty and not builder._next_ids


@pytest.mark.parametrize("size", [1, 2, 20])
def test_mapping_input_row_predicate_is_independent_of_source_chunking(
    dataset, mapping, monkeypatch, size
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A", "B", "A", "A"]})

    def chunks(table):
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    resolution = builder.observation.observation_concept_id.map_from(
        "diagnoses.value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_mapping="input_row IN (1, 3)",
    )
    assert resolution["input_row"].tolist() == [1, 3]
    assert builder.observation.lineage["source_row"].tolist() == [1, 3]
    builder.observation.observation_source_value.copy_from("diagnoses.value")
    assert builder.observation.observation_source_value.data.tolist() == ["B", "A"]


@pytest.mark.parametrize("size", [1, 20])
def test_repeated_whole_column_gender_translation_prints_once(
    dataset, monkeypatch, capsys, size
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"GENDER": ["1", "2"]})

    def chunks(table):
        assert table == "demographics"
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    column = builder.person.gender_concept_id
    options = dict(
        source_column="demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )
    column.map_from(**options)
    assert "overwriting" not in capsys.readouterr().out
    column.map_from(**options, target_column="concept_id")
    assert (
        capsys.readouterr().out.count(
            "person.gender_concept_id: overwriting 2 already mapped rows."
        )
        == 1
    )
    assert column.data.tolist() == [8507, 8532]
    assert builder.person.person_id.data.tolist() == [1, 2]
    before = column.resolution
    with pytest.raises(SQLFilterError, match="Invalid mapping"):
        column.map_from(**options, where_mapping="missing=1")
    assert not capsys.readouterr().out
    pd.testing.assert_frame_equal(column.resolution, before)


@pytest.mark.parametrize("rowset_bound", [False, True])
def test_copy_fill_and_assignment_print_only_successful_overwrites(
    dataset, monkeypatch, capsys, rowset_bound
):
    builder = Builder(dataset)
    source = pd.DataFrame({"VALUE": ["a", "b"]})
    if rowset_bound:
        rows = builder.create_rowset("diagnoses", _chunk(source), "observation")
        table = rows.table
        reference = "value"
    else:
        monkeypatch.setattr(
            builder, "iterate_source_chunks", lambda table: iter([_chunk(source)])
        )
        table = builder.observation
        reference = "diagnoses.value"
    column = table.observation_source_value
    column.copy_from(reference)
    assert not capsys.readouterr().out
    column.copy_from(reference)
    assert column.data.tolist() == ["a", "b"]
    assert capsys.readouterr().out.count("overwriting 2 already mapped rows.") == 1
    column.fill_with(None)
    assert column.data.isna().all()
    assert capsys.readouterr().out.count("overwriting 2 already mapped rows.") == 1
    column.data = pd.Series(["x" * 51, "bad"])
    assert capsys.readouterr().out.count("overwriting 2 already mapped rows.") == 1
    assert column.data.tolist() == ["x" * 51, "bad"]
    assert column.issues
    column.data = pd.Series(["new", "values"])
    assert capsys.readouterr().out.count("overwriting 2 already mapped rows.") == 1
    if not rowset_bound:
        table.restart()
        column.copy_from(reference)
        assert not capsys.readouterr().out


def test_rowset_overwrites_only_built_columns_including_explicit_nulls(dataset):
    builder = Builder(dataset)
    frame = pd.DataFrame(
        {"VALUE": ["a", "b", "c", "d"], "OTHER": ["keep0", "keep1", "keep2", "keep3"]}
    )
    first = builder.create_rowset("diagnoses", _chunk(frame), "observation")
    first.table.observation_source_value.copy_from("value")
    first.table.value_as_string.copy_from("other")
    builder.add_rowset(first)
    original = builder.observation.value_as_string._lineage[0]
    repeat = builder.create_rowset(
        "diagnoses", _chunk(frame), "observation", positions=[1]
    )
    repeat.table.observation_source_value.fill_with(None)
    builder.add_rowset(repeat)
    assert builder.observation.observation_source_value.data.isna().tolist() == [
        False,
        True,
        False,
        False,
    ]
    assert builder.observation.value_as_string.data.tolist() == frame["OTHER"].tolist()
    assert builder.observation.value_as_string._lineage[0] is original
    assert builder.observation.observation_id._lineage[0] is original
    assert builder.observation.observation_source_value.lineage[
        "target_row"
    ].tolist() == [0, 2, 3]
    assert repeat.data["observation_id"].tolist() == [2]
    assert repeat.lineage["target_id"].tolist() == [2]
    assert len(builder._rowset_branches) == 1
    replacement = builder.create_rowset(
        "diagnoses", _chunk(frame), "observation", positions=[1]
    )
    replacement.table.observation_source_value.copy_from("value")
    builder.add_rowset(replacement)
    assert (
        builder.observation.observation_source_value.data.tolist()
        == frame["VALUE"].tolist()
    )
    assert builder.observation.observation_source_value.lineage[
        "target_row"
    ].tolist() == [0, 1, 2, 3]


def test_unordered_updates_across_batches_preserve_ids_and_append_after_raw_batch(
    dataset, capsys
):
    builder = Builder(dataset)
    raw = builder.create_rowset(
        "demographics", _chunk(pd.DataFrame({"VALUE": ["raw"]})), "observation"
    )
    raw.table.observation_source_value.copy_from("value")
    builder.add_batch("observation", raw.data)
    for start, values in ((0, ["A", "B"]), (2, ["C", "D"])):
        rows = builder.create_rowset(
            "diagnoses", _chunk(pd.DataFrame({"VALUE": values}), start), "observation"
        )
        rows.table.observation_source_value.copy_from("value")
        builder.add_rowset(rows)
    repeat = builder.create_rowset(
        "diagnoses",
        _chunk(pd.DataFrame({"VALUE": ["u0", "u1", "u2", "u3", "u4"]})),
        "observation",
        positions=[3, 1, 4, 0],
    )
    repeat.table.observation_source_value.copy_from("value")
    builder.add_rowset(repeat)
    assert builder.observation.observation_source_value.data.tolist() == [
        "raw",
        "u0",
        "u1",
        "C",
        "u3",
        "u4",
    ]
    assert builder.observation.observation_id.data.tolist() == [1, 2, 3, 4, 5, 8]
    assert repeat.data["observation_id"].tolist() == [5, 3, 8, 2]
    assert builder.observation.observation_source_value.lineage[
        "source_row"
    ].tolist() == [0, 1, 2, 3, 4]
    assert builder.observation.observation_source_value.lineage[
        "target_row"
    ].tolist() == [1, 2, 3, 4, 5]
    assert (
        "3 rows already mapped; overwrote 1 columns; appended 1 rows"
        in capsys.readouterr().out
    )
    result = builder.to_result()
    assert not any(issue.scope == "lineage" for issue in result.report.issues)


def test_invalid_mixed_update_and_append_retains_data_and_issues(dataset, capsys):
    builder = Builder(dataset)
    first = builder.create_rowset(
        "diagnoses", _chunk(pd.DataFrame({"VALUE": ["original"]})), "observation"
    )
    first.table.observation_source_value.copy_from("value")
    builder.add_rowset(first)
    repeat = builder.create_rowset(
        "diagnoses", _chunk(pd.DataFrame({"VALUE": ["changed", "new"]})), "observation"
    )
    repeat.table.observation_source_value.copy_from("value")
    repeat._data.at[1, "observation_source_value"] = "x" * 51
    reserved = builder._next_ids.copy()
    capsys.readouterr()
    builder.add_rowset(repeat)
    assert builder.observation.observation_source_value.data.tolist() == [
        "changed",
        "x" * 51,
    ]
    assert builder.observation.observation_source_value.issues
    assert builder._next_ids == reserved
    assert repeat._submitted
    assert repeat.data["observation_id"].tolist() == [1, 3]
    assert "overwrote" in capsys.readouterr().out
    assert builder.observation.observation_id.data.tolist() == [1, 3]


def test_expanded_duplicate_branches_overwrite_columns_without_touching_other_values(
    dataset, mapping
):
    builder = Builder(dataset)
    frame = pd.DataFrame({"VALUE": ["A"]})
    first = builder.create_rowset("diagnoses", _chunk(frame), "observation")
    _translate(first.table.observation_concept_id, mapping, allow_many=True)
    first.table.value_as_string.fill_with("keep")
    builder.add_rowset(first)
    repeat = builder.create_rowset("diagnoses", _chunk(frame), "observation")
    _translate(repeat.table.observation_concept_id, mapping, allow_many=True)
    repeat.table.observation_concept_id.fill_with(0)
    builder.add_rowset(repeat)
    assert builder.observation.observation_concept_id.data.tolist() == [0, 0, 0]
    assert builder.observation.value_as_string.data.tolist() == ["keep"] * 3
    assert builder.observation.observation_id.data.tolist() == [1, 2, 3]
    assert repeat.data["observation_id"].tolist() == [1, 2, 3]
    assert builder.observation.observation_concept_id.lineage.empty
    assert len(builder._rowset_branches) == 1


@pytest.fixture
def pair_maps(mapping, local_mapping_registry):
    rows = []
    for row in _clinical_rows():
        copied = {
            (
                field.replace("icd_", "icdcm_", 1)
                if field.startswith("icd_")
                else field
            ): value
            for field, value in row.items()
        }
        copied["icdcm_concept_id"] = str(int(copied["icdcm_concept_id"]) + 1000)
        copied["icdcm_vocabulary_id"] = "ICD10CM"
        if copied["icdcm_concept_code"] == "A":
            copied["icdcm_concept_code"] = "CM"
            copied["icdcm_concept_name"] = "CM"
        rows.append(copied)
    path = local_mapping_registry.register(
        "ICD10CM_SNOMED.csv", "icdcm", "snomed", rows
    )
    return [mapping, path]


@pytest.mark.parametrize("allow_many", [False, True])
def test_multiple_pairwise_resources_resolve_without_cross_joins(pair_maps, allow_many):
    resolver = VocabularyResolver.from_csv(pair_maps, "test")
    result = resolver.resolve(
        pd.Series(["A", "CM", "B", "target-201"]),
        "test",
        source_vocabularies=["icd", "icdcm", "snomed"],
        target_vocabularies="snomed",
        allow_many=allow_many,
    )
    assert result["concept_id"].tolist() == (
        [201, 200, 202, 201, 200, 202, 201, 201] if allow_many else [201] * 4
    )
    assert result["input_row"].tolist() == (
        [0, 0, 0, 1, 1, 1, 2, 3] if allow_many else [0, 1, 2, 3]
    )
    version = resolver.mapping_versions["test"]
    assert all(path.name in version for path in pair_maps)
    no_chain = resolver.resolve(
        pd.Series(["A"]),
        "test",
        source_vocabularies="icd",
        target_vocabularies="icdcm",
        allow_many=True,
    )
    assert len(no_chain) == 1
    assert no_chain["concept_id"].isna().all()
    assert no_chain["outcome"].tolist() == ["unmapped"]


@pytest.mark.parametrize("reverse_files", [False, True])
@pytest.mark.parametrize("allow_many", [False, True])
def test_native_identity_beats_target_and_resource_order(
    pair_maps, reverse_files, allow_many
):
    resolver = VocabularyResolver.from_csv(
        pair_maps[::-1] if reverse_files else pair_maps, "test"
    )
    result = resolver.resolve(
        pd.Series(["target-201"]),
        "test",
        source_vocabularies=["icd", "icdcm", "snomed"],
        target_vocabularies=["icdcm", "icd", "snomed"],
        allow_many=allow_many,
    )
    assert result["concept_id"].tolist() == [201]
    assert result["source_concept_id"].tolist() == [201]
    assert result["vocabulary_id"].tolist() == ["SNOMED"]
    assert not result["provisional"].any()
    translated = resolver.resolve(
        pd.Series(["target-201"]),
        "test",
        source_vocabularies="snomed",
        target_vocabularies=["icdcm", "icd"],
        allow_many=allow_many,
    )
    assert translated["concept_id"].tolist() == ([1100, 1101] if allow_many else [1100])
    assert translated["vocabulary_id"].tolist() == ["ICD10CM"] * len(translated)
    with pytest.raises(VocabularyStandardError, match="not standard"):
        resolver.resolve(
            pd.Series(["target-201"]),
            "test",
            source_vocabularies="snomed",
            target_vocabularies=["icdcm", "icd"],
            enforce_standard_vocabularies=True,
        )


@pytest.mark.parametrize("targets", [("ICD", "SNOMED"), ("SNOMED", "ICD")])
@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("allow_many", [False, True])
def test_native_preference_respects_standard_enforcement_and_cardinality(
    mapping, targets, enforce, allow_many
):
    resolver = VocabularyResolver.from_csv(mapping, "test")
    result = resolver.resolve(
        pd.Series(["A", "target-201"]),
        "test",
        source_vocabularies=["icd", "snomed"],
        target_vocabularies=targets,
        enforce_standard_vocabularies=enforce,
        allow_many=allow_many,
    )
    expected = (
        ([201, 200, 202, 201] if allow_many else [201, 201]) if enforce else [100, 201]
    )
    assert result["concept_id"].tolist() == expected
    assert result["source_concept_id"].tolist() == [100] * (len(expected) - 1) + [201]
    assert result["provisional"].tolist() == [enforce] * (len(expected) - 1) + [False]


@pytest.mark.parametrize("allow_many", [False, True])
def test_standard_alternatives_beat_nonstandard_targets(
    mapping, allow_many, local_mapping_registry
):
    vocabulary = local_mapping_registry.inventory("snomed", "SNOMED")
    frame = pd.read_csv(vocabulary, dtype="string", keep_default_na=False)
    frame.loc[frame["concept_id"].eq("201"), "standard_concept"] = "C"
    frame.to_csv(vocabulary, index=False)
    resolver = VocabularyResolver.from_csv(mapping, "test")
    result = resolver.resolve(
        pd.Series(["A"]),
        "test",
        source_vocabularies="icd",
        target_vocabularies=["icd", "snomed"],
        enforce_standard_vocabularies=True,
        allow_many=allow_many,
    )
    assert result["concept_id"].tolist() == ([200, 202] if allow_many else [200])
    for code in ("B",):
        with pytest.raises(VocabularyStandardError, match="not standard"):
            resolver.resolve(
                pd.Series([code]),
                "test",
                source_vocabularies="icd",
                target_vocabularies=["icd", "snomed"],
                enforce_standard_vocabularies=True,
            )


def test_native_without_translation_is_retained_and_unknowns_stay_null(mapping):
    resolver = VocabularyResolver.from_csv(mapping, "test")
    result = resolver.resolve(
        pd.Series(["C", "missing", None]),
        "test",
        source_vocabularies="icd",
        target_vocabularies=["snomed", "icd"],
        allow_many=True,
    )
    assert result["concept_id"].fillna(-1).tolist() == [102, -1, -1]
    assert result["source_concept_id"].fillna(-1).tolist() == [102, -1, -1]
    assert result["outcome"].tolist() == [
        "permitted_non_standard",
        "unmapped",
        "missing",
    ]


@pytest.mark.parametrize("enforce", [False, True])
def test_column_translation_preserves_native_rows_and_expands_only_alternatives(
    dataset, mapping, enforce
):
    builder = Builder(dataset)
    rows = builder.create_rowset(
        "diagnoses", _chunk(pd.DataFrame({"VALUE": ["A", "target-201"]})), "observation"
    )
    rows.table.observation_source_value.copy_from("value")
    result = rows.table.observation_concept_id.map_from(
        "value",
        vocabulary_maps=mapping,
        source_vocabularies=["icd", "snomed"],
        target_vocabularies=["snomed", "icd"],
        enforce_standard_vocabularies=enforce,
        allow_many=True,
    )
    expected = [201, 200, 202, 201] if enforce else [100, 201]
    assert result["concept_id"].tolist() == expected
    assert rows.data["observation_concept_id"].tolist() == (
        [201, 201, 200, 202] if enforce else expected
    )
    assert rows.data["observation_source_value"].tolist() == (
        ["A", "target-201", "A", "A"] if enforce else ["A", "target-201"]
    )
    assert rows.lineage["source_row"].tolist() == ([0, 1, 0, 0] if enforce else [0, 1])
    assert rows.data["observation_id"].is_unique


def test_native_preference_preserves_domain_errors_and_mapping_filters(mapping):
    resolver = VocabularyResolver.from_csv(
        mapping, "observation", domains=("Observation",)
    )
    options = dict(source_vocabularies="icd", target_vocabularies=["snomed", "icd"])
    with pytest.raises(VocabularyDomainError, match="expected domain"):
        resolver.resolve(pd.Series(["A"]), "observation", **options)
    filtered = resolver.resolve(
        pd.Series(["A"]),
        "observation",
        **options,
        where_mapping="domain_id = 'Observation'",
    )
    assert filtered.empty


@pytest.mark.parametrize(
    "sources,identifier",
    [
        (["icd", "icdcm", "snomed"], 101),
        (["icdcm", "icd", "snomed"], 1101),
    ],
)
def test_source_priority_is_explicit_across_files(pair_maps, sources, identifier):
    resolver = VocabularyResolver.from_csv(pair_maps[::-1], "test")
    result = resolver.resolve(
        pd.Series(["B"]),
        "test",
        source_vocabularies=sources,
        target_vocabularies="snomed",
    )
    assert result["source_concept_id"].tolist() == [identifier]


def test_mapping_resources_with_inconsistent_inventories_are_rejected(
    mapping, local_mapping_registry
):
    rows = _clinical_rows()
    for row in rows:
        row["snomed_vocabulary_id"] = "SNOMED_ALT"
    alternate = local_mapping_registry.register("alternate.csv", "icd", "snomed", rows)
    with pytest.raises(VocabularySelectionError, match="inconsistent inventories"):
        VocabularyResolver.from_csv([mapping, alternate], "test")


@pytest.mark.parametrize("paths", [[], None, 10])
def test_invalid_mapping_resource_collections_fail(paths):
    with pytest.raises(TransformationInstructionError, match="mapping path"):
        VocabularyResolver.from_csv(paths, "test")


def test_duplicate_mapping_paths_are_rejected(mapping):
    with pytest.raises(TransformationInstructionError, match="unique"):
        VocabularyResolver.from_csv([mapping, mapping], "test")


@pytest.mark.parametrize("size", [1, 2, 20])
def test_both_translation_predicates_keep_original_coordinates(
    dataset, pair_maps, monkeypatch, size
):
    builder = Builder(dataset)
    frame = pd.DataFrame(
        {
            "VALUE": [False, "CM", "A", "B"],
            "LAB_TEST_CODE": ["other", "HB", "HB", "HB"],
        },
        index=[7] * 4,
    )

    def chunks(table):
        for start in range(0, len(frame), size):
            yield _chunk(frame.iloc[start : start + size], start)

    monkeypatch.setattr(builder, "iterate_source_chunks", chunks)
    result = builder.observation.observation_concept_id.map_from(
        "diagnoses.value",
        vocabulary_maps=pair_maps,
        source_vocabularies=["icd", "icdcm", "snomed"],
        target_vocabularies="snomed",
        where_source="WHERE lab_test_code = 'HB'",
        where_mapping="WHERE domain_id = 'Condition' AND input_row >= 2",
        allow_many=True,
    )
    assert result["concept_id"].tolist() == [200, 202]
    assert result["input_row"].tolist() == [2, 2]
    assert builder.observation.lineage["source_row"].tolist() == [2, 2]
    builder.observation.observation_source_value.copy_from("diagnoses.value")
    assert builder.observation.observation_source_value.data.tolist() == ["A", "A"]


def test_raw_source_where_supports_staged_and_root_omop_updates(
    dataset, mapping, monkeypatch
):
    builder = Builder(dataset)
    frame = pd.DataFrame(
        {"VALUE": ["A", "B", "A"], "LAB_TEST_CODE": ["HB", "other", "HB"]}
    )
    rows = builder.create_rowset(
        "diagnoses", _chunk(frame, 20), "observation", positions=[2, 0, 2, 1]
    )
    rows.table.observation_source_value.copy_from("value")
    result = rows.table.observation_concept_id.map_from(
        "omop.observation.observation_source_value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_source="where lab_test_code = 'HB'",
        where_mapping="WHERE domain_id = 'Condition'",
        allow_many=True,
    )
    assert result["input_row"].tolist() == [0, 0, 1, 1, 2, 2]
    assert rows.lineage["source_row"].tolist() == [22, 20, 22, 21, 22, 20, 22]
    monkeypatch.setattr(
        builder, "iterate_source_chunks", lambda table: iter([_chunk(frame)])
    )
    builder.observation.observation_source_value.copy_from("diagnoses.value")
    before = builder.observation.data
    builder.observation.observation_concept_id.map_from(
        "omop.observation.observation_source_value",
        vocabulary_maps=mapping,
        source_vocabularies="icd",
        target_vocabularies="snomed",
        where_source="WHERE LAB_TEST_CODE = 'HB'",
    )
    pd.testing.assert_frame_equal(builder.observation.data.iloc[[1]], before.iloc[[1]])
    assert builder.observation.observation_concept_id.data.iloc[[0, 2]].tolist() == [
        201,
        201,
    ]


@pytest.mark.parametrize("predicate", ["WHERE", "where   ", "WHERE missing = 1"])
def test_invalid_prefixed_where_is_explicit(predicate):
    with pytest.raises(SQLFilterError, match="Invalid"):
        _where_positions(pd.DataFrame({"VALUE": []}), predicate, context="test")


@pytest.mark.parametrize(
    "sources,targets",
    [
        (["ICD", "SNOMED"], ["SNOMED"]),
        (["IcD", "sNoMeD"], ["sNoMeD"]),
    ],
)
def test_vocabulary_prefix_selection_is_case_insensitive(mapping, sources, targets):
    resolver = VocabularyResolver.from_csv(mapping, "test")
    result = resolver.resolve(
        pd.Series(["A"]),
        "test",
        source_vocabularies=sources,
        target_vocabularies=targets,
    )
    assert result["concept_id"].tolist() == [201]


def test_case_insensitive_prefixes_preserve_priority_across_resources(pair_maps):
    resolver = VocabularyResolver.from_csv(pair_maps, "test")
    result = resolver.resolve(
        pd.Series(["B", "CM", "target-201"]),
        "test",
        source_vocabularies=["ICDCM", "ICD", "SNOMED"],
        target_vocabularies=["SNOMED"],
    )
    assert result["source_concept_id"].tolist() == [1101, 1100, 201]


@pytest.mark.parametrize("option", ["source_vocabularies", "target_vocabularies"])
def test_prefix_errors_show_available_values_and_reject_case_duplicates(
    mapping, option
):
    resolver = VocabularyResolver.from_csv(mapping, "test")
    options = dict(source_vocabularies="icd", target_vocabularies="snomed")
    options[option] = ["SNOMED", "snomed"]
    with pytest.raises(VocabularySelectionError, match="unique existing.*available:"):
        resolver.resolve(pd.Series(["A"]), "test", **options)
    options[option] = ["not_present"]
    with pytest.raises(VocabularySelectionError, match="available:.*icd.*snomed"):
        resolver.resolve(pd.Series(["A"]), "test", **options)


def test_gender_code_with_explicit_zero_mapping_resolves_to_zero():
    path = PATH_MAPPINGS / "GENDER.csv"
    with (PATH_VOCABULARIES / "GENDER_NHS.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        source_codes = {row["concept_code"] for row in csv.DictReader(stream)}
    assert "9" in source_codes
    resolver = VocabularyResolver.from_csv(path, "gender")
    result = resolver.resolve(
        pd.Series(["1", "9"]),
        "gender",
        source_vocabularies="NHS",
        target_vocabularies="GENDER",
    )
    assert result["concept_id"].fillna(-1).tolist() == [8507, 0]
    assert result["source_concept_id"].isna().all()
