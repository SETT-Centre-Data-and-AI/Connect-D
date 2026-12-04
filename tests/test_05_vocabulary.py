from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from valediction.datasets.datasets import DatasetItem
from valediction.validation.helpers import Range

from connectd import helpers as helpers_module
from connectd import support as support_module
from connectd import validation as validation_module
from connectd.config import PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import VocabularyIntegrityError
from connectd.helpers import strip_invalid_ICDs
from connectd.issues import ConnectDIssueType
from connectd.omop.terminology import VocabularyResolver
from connectd.validation import validate_vocabulary
from connectd.vocabulary import VocabularyResource, standardise_vocabulary


def _create_dataset(values: list[object], column: str = "gender") -> Dataset:
    return Dataset.create_from(
        {"demographics": pd.DataFrame({column: values})},
        import_data=False,
        require_all_tables=False,
    )


def _write_vocabulary(path: Path, codes: list[str | None]) -> Path:
    standardise_vocabulary(pd.DataFrame({"concept_code": codes})).to_csv(
        path, index=False
    )
    return path


def _set_gender_vocabulary_map(
    monkeypatch: pytest.MonkeyPatch, **vocabularies: Path
) -> None:
    monkeypatch.setattr(
        support_module,
        "VOCABULARY_MAP",
        {name: VocabularyResource(path) for name, path in vocabularies.items()},
    )


def test_strip_invalid_icds_treats_vocabulary_selector_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get_vocabulary(name: str) -> pd.DataFrame:
        return pd.DataFrame({"concept_code": ["A20"]})

    monkeypatch.setattr(helpers_module, "get_vocabulary", fake_get_vocabulary)
    data = pd.DataFrame(
        {
            "diagnosis": ["A20X", "A20X", "A20X", "A20X"],
            "vocabulary": ["I", "i", "S", pd.NA],
        }
    )

    result = strip_invalid_ICDs(
        data,
        diagnosis_column="diagnosis",
        vocabulary_column="vocabulary",
        feedback=False,
    )

    assert result["diagnosis"].tolist() == ["A20", "A20", "A20X", "A20X"]
    assert data["diagnosis"].tolist() == ["A20X", "A20X", "A20X", "A20X"]


def test_strip_invalid_icds_can_modify_data_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get_vocabulary(name: str) -> pd.DataFrame:
        return pd.DataFrame({"concept_code": ["A20"]})

    monkeypatch.setattr(helpers_module, "get_vocabulary", fake_get_vocabulary)
    data = pd.DataFrame({"diagnosis": ["A20X"]})

    result = strip_invalid_ICDs(
        data,
        diagnosis_column="diagnosis",
        feedback=False,
        inplace=True,
    )

    assert result is data
    assert data["diagnosis"].tolist() == ["A20"]


def test_vocabulary_union_accepts_listed_vocabularies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _write_vocabulary(tmp_path / "first.csv", ["F"])
    second = _write_vocabulary(tmp_path / "second.csv", ["M"])
    _set_gender_vocabulary_map(monkeypatch, First=first, Second=second)
    dataset = _create_dataset(["F", "M"])
    dataset[0].table_dictionary.get_column("gender").vocabulary = ["First", "Second"]

    assert len(validate_vocabulary(dataset[0])) == 0


def test_vocabulary_union_accepts_codes_and_nulls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _write_vocabulary(tmp_path / "first.csv", ["F", None])
    second = _write_vocabulary(tmp_path / "second.csv", ["M"])
    _set_gender_vocabulary_map(monkeypatch, First=first, Second=second)
    dataset = _create_dataset(["F", "M", None, pd.NA])
    column = dataset[0].table_dictionary.get_column("gender")
    column.vocabulary = ["First", "Second"]

    issues = validate_vocabulary(dataset[0])

    assert len(issues) == 0


def test_invalid_vocabulary_value_reports_global_chunk_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _write_vocabulary(tmp_path / "codes.csv", ["F", "M"])
    _set_gender_vocabulary_map(monkeypatch, Gender=reference)
    dataset = _create_dataset([])
    item = dataset[0]
    item.table_dictionary.get_column("gender").vocabulary = ["Gender"]
    data_path = tmp_path / "demographics.csv"
    pd.DataFrame({"GENDER": ["F", "M", "BAD", "F"]}).to_csv(
        data_path,
        index=False,
    )
    item.data = data_path

    issues = validate_vocabulary(item, chunk_size=2)

    issue = next(iter(issues))
    assert issue.type is ConnectDIssueType.VOCABULARY_MISMATCH
    assert issue.table == "demographics"
    assert issue.column == "GENDER"
    assert issue.ranges == [Range(start=2, end=2)]


def test_vocabulary_mismatches_on_multiple_columns_are_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _write_vocabulary(tmp_path / "codes.csv", ["F", "A"])
    _set_gender_vocabulary_map(monkeypatch, Gender=reference)
    dataset = Dataset.create_from(
        {
            "demographics": pd.DataFrame(
                {"gender": ["BAD_GENDER", "F"], "ethnicity": ["A", "BAD_ETHNICITY"]}
            )
        },
        import_data=False,
        require_all_tables=False,
    )
    item = dataset[0]
    item.table_dictionary.get_column("gender").vocabulary = ["Gender"]
    item.table_dictionary.get_column("ethnicity").vocabulary = ["Gender"]

    issues = validate_vocabulary(item, chunk_size=1)

    assert {
        issue.column: issue.ranges
        for issue in issues
        if issue.type is ConnectDIssueType.VOCABULARY_MISMATCH
    } == {
        "gender": [Range(start=0, end=0)],
        "ethnicity": [Range(start=1, end=1)],
    }

    item.validated = True
    validation_module.additional_validation(dataset, chunk_size=1, feedback=False)

    dataset_issues = {
        issue.column: issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.VOCABULARY_MISMATCH
    }
    assert set(dataset_issues) == {"gender", "ethnicity"}
    assert dataset_issues["gender"].inspect(print_header=False)["gender"].tolist() == [
        "BAD_GENDER"
    ]
    assert dataset_issues["ethnicity"].inspect(print_header=False)[
        "ethnicity"
    ].tolist() == ["BAD_ETHNICITY"]


def test_vocabulary_fail_fast_processes_only_first_invalid_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _write_vocabulary(tmp_path / "codes.csv", ["F", "M"])
    _set_gender_vocabulary_map(monkeypatch, Gender=reference)
    dataset = _create_dataset([])
    item = dataset[0]
    item.table_dictionary.get_column("gender").vocabulary = ["Gender"]
    data_path = tmp_path / "demographics.csv"
    pd.DataFrame({"gender": ["BAD", "F", "BAD", "M"]}).to_csv(
        data_path,
        index=False,
    )
    item.data = data_path
    seen_chunks: list[tuple[int, int]] = []

    issues = validate_vocabulary(
        item,
        chunk_size=2,
        fail_fast=True,
        progress_callback=lambda chunk: seen_chunks.append((chunk.start, chunk.end)),
    )

    issue = next(iter(issues))
    assert issue.ranges == [Range(start=0, end=0)]
    assert seen_chunks == [(0, 1)]


def test_unknown_vocabulary_names_are_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gender_vocabulary_map(monkeypatch)
    dataset = _create_dataset(["F"])
    dataset[0].table_dictionary.get_column("gender").vocabulary = ["Unknown"]

    with pytest.raises(ValueError, match="Unknown.*Unknown.*demographics.gender"):
        validate_vocabulary(dataset[0])


def test_enumerations_take_precedence_over_vocabulary_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gender_vocabulary_map(monkeypatch)
    dataset = _create_dataset(["F"])
    column = dataset[0].table_dictionary.get_column("gender")
    column.vocabulary = ["Unknown"]
    column.enumerations = {"F": "Female"}

    issues = validate_vocabulary(dataset[0])

    assert len(issues) == 0


def test_missing_vocabulary_file_is_actionable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.csv"
    _set_gender_vocabulary_map(monkeypatch, Gender=missing)
    dataset = _create_dataset(["F"])
    dataset[0].table_dictionary.get_column("gender").vocabulary = ["Gender"]

    with pytest.raises(FileNotFoundError, match="Gender.*demographics.gender"):
        validate_vocabulary(dataset[0])


def test_vocabulary_without_concept_code_is_actionable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    malformed = tmp_path / "malformed.csv"
    pd.DataFrame({"code": ["F"]}).to_csv(malformed, index=False)
    _set_gender_vocabulary_map(monkeypatch, Gender=malformed)
    dataset = _create_dataset(["F"])
    dataset[0].table_dictionary.get_column("gender").vocabulary = ["Gender"]

    with pytest.raises(VocabularyIntegrityError, match="concept_code"):
        validate_vocabulary(dataset[0])


def test_vocabulary_files_sharing_a_path_are_loaded_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _write_vocabulary(tmp_path / "shared.csv", ["F", "M"])
    _set_gender_vocabulary_map(monkeypatch, First=reference, Second=reference)
    dataset = _create_dataset(["F"])
    column = dataset[0].table_dictionary.get_column("gender")
    column.vocabulary = ["First", "Second"]
    cache: dict[Path, frozenset[str]] = {}
    read_vocabulary = support_module.read_vocabulary
    reads: list[Path] = []

    def track_read_vocabulary(
        resource: VocabularyResource, **kwargs: Any
    ) -> pd.DataFrame:
        reads.append(resource.path)
        return read_vocabulary(resource, **kwargs)

    monkeypatch.setattr(support_module, "read_vocabulary", track_read_vocabulary)

    issues = validate_vocabulary(dataset[0], vocabulary_cache=cache)

    assert len(issues) == 0
    assert reads == [reference]
    assert cache == {reference.resolve(): frozenset({"F", "M"})}


def test_additional_validation_iterates_each_source_table_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = _write_vocabulary(tmp_path / "codes.csv", ["F", "M"])
    _set_gender_vocabulary_map(monkeypatch, Gender=reference)
    dataset = Dataset.create_from(
        {"demographics": pd.DataFrame({"gender": ["F"], "sde": ["WSX"]})},
        import_data=False,
        require_all_tables=False,
    )
    item: DatasetItem = dataset[0]
    item.table_dictionary.get_column("gender").vocabulary = ["Gender"]
    item.validated = True
    original_iterate = item.iterate_data_chunks
    iterations = 0

    def count_iterations(chunk_size: int = 10_000_000, **kwargs: Any) -> Any:
        nonlocal iterations
        iterations += 1
        yield from original_iterate(chunk_size=chunk_size, **kwargs)

    monkeypatch.setattr(item, "iterate_data_chunks", count_iterations)

    validation_module.additional_validation(dataset, feedback=False)

    assert iterations == 1


def test_vocabulary_membership_preserves_literals_and_separates_cache(
    tmp_path, monkeypatch
):
    source = standardise_vocabulary(
        pd.DataFrame(
            {
                "concept_code": ["001", "NA", "NULL", "001", "old"],
                "invalid_reason": ["", "", "", "", "D"],
            }
        )
    )
    target = standardise_vocabulary(
        pd.DataFrame(
            {
                "concept_code": ["A", "B", "C", "A", "retired"],
            },
        )
    )
    source_path = tmp_path / "source.csv"
    target_path = tmp_path / "target.csv"
    source.to_csv(source_path, index=False)
    target.to_csv(target_path, index=False)
    monkeypatch.setattr(
        support_module,
        "VOCABULARY_MAP",
        {
            "Source": VocabularyResource(source_path),
            "Target": VocabularyResource(target_path),
        },
    )
    dataset = Dataset.create_from(
        {
            "demographics": pd.DataFrame(
                {
                    "gender": ["001", "NA", "NULL", "old", "A", None],
                    "ethnicity": ["A", "B", "C", "retired", "001", None],
                }
            )
        },
        import_data=False,
        require_all_tables=False,
    )
    item = dataset[0]
    item.table_dictionary.get_column("gender").vocabulary = ["Source"]
    item.table_dictionary.get_column("ethnicity").vocabulary = ["Target"]
    cache = {}
    issues = validate_vocabulary(item, chunk_size=2, vocabulary_cache=cache)
    assert {issue.column: issue.ranges for issue in issues} == {
        "gender": [Range(4, 4)],
        "ethnicity": [Range(4, 4)],
    }
    assert cache == {
        source_path.resolve(): frozenset({"001", "NA", "NULL", "old"}),
        target_path.resolve(): frozenset({"A", "B", "C", "retired"}),
    }
    broken_path = tmp_path / "broken.csv"
    pd.DataFrame({"source_concept_code": ["A"]}).to_csv(broken_path, index=False)
    with pytest.raises(VocabularyIntegrityError, match="unprefixed"):
        monkeypatch.setitem(
            support_module.VOCABULARY_MAP,
            "Source",
            VocabularyResource(broken_path),
        )
        validate_vocabulary(item, vocabulary_cache=cache)


def test_dataset_validate_accepts_all_listed_codes_without_loading_resolver(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame(
        {
            "concept_code": ["1", "2", "9", "3", "4"],
            "concept_name": ["active", "inactive", "expired", "future", "unmapped"],
            "invalid_reason": ["", "D", "", "", ""],
            "valid_start_date": ["20000101", "20000101", "20000101", "20900101", ""],
            "valid_end_date": ["20991231", "20991231", "20200101", "20991231", ""],
        }
    )
    path = tmp_path / "gender.csv"
    standardise_vocabulary(frame).to_csv(path, index=False)
    registry = {
        name: VocabularyResource(path) for name in support_module.VOCABULARY_MAP
    }
    for name in ("NHS: Person Gender Stated Code", "NHS: Person Phenotypic Sex"):
        registry[name] = VocabularyResource(path)
    monkeypatch.setattr(support_module, "VOCABULARY_MAP", registry)

    def forbidden(*args, **kwargs):
        pytest.fail("Membership validation must not load a mapping resolver.")

    monkeypatch.setattr(VocabularyResolver, "load", forbidden)
    dataset = Dataset.create_from(PATH_SYNTHETIC, import_data=True)
    dataset["demographics"].data.loc[:4, "GENDER"] = ["1", "2", "9", "3", "4"]
    issues = validate_vocabulary(dataset["demographics"], chunk_size=3, feedback=False)
    assert not issues.get(
        "demographics", "GENDER", ConnectDIssueType.VOCABULARY_MISMATCH
    )


def test_get_vocabulary_loads_registered_and_discovered_flat_files(
    tmp_path, monkeypatch
):
    source = standardise_vocabulary(pd.DataFrame({"concept_code": ["001", "NA"]}))
    path = tmp_path / "PAIR.csv"
    source.to_csv(path, index=False)
    monkeypatch.setattr(helpers_module, "PATH_VOCABULARIES", tmp_path)
    monkeypatch.setattr(
        helpers_module, "VOCABULARY_MAP", {"Example": VocabularyResource(path)}
    )
    selected = helpers_module.get_vocabulary("eXaMpLe.CSV")
    assert selected["concept_code"].tolist() == ["001", "NA"]
    assert helpers_module.get_vocabulary("pair")["concept_code"].tolist() == [
        "001",
        "NA",
    ]


def test_grouped_membership_rejects_malformed_csv_records(tmp_path, monkeypatch):
    path = _write_vocabulary(tmp_path / "bad.csv", ["1"])
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write("2,too,few,fields\n")
    _set_gender_vocabulary_map(monkeypatch, Gender=path)
    dataset = _create_dataset(["1"])
    dataset[0].table_dictionary.get_column("gender").vocabulary = ["Gender"]
    with pytest.raises(VocabularyIntegrityError, match="malformed CSV record"):
        validate_vocabulary(dataset[0])
