from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from valediction.dictionary.importing import import_dictionary
from valediction.exceptions import DataIntegrityError
from valediction.validation.helpers import Range

from connectd import validation as validation_module
from connectd.config import PATH_CURRENT_DICTIONARY
from connectd.dataset import Dataset
from connectd.issues import ConnectDIssueType
from connectd.validation import additional_validation


def _create_dataset(
    target_patient_ids: list[object],
    target_sde: list[str],
    source_patient_ids: list[object],
    source_sde: list[object] | None = None,
) -> Dataset:
    target_frame = pd.DataFrame({"PATIENT_ID": target_patient_ids, "SDE": target_sde})
    source_data: dict[str, list[object]] = {"PATIENT_ID": source_patient_ids}
    if source_sde is not None:
        source_data["ED_VISIT_ID"] = source_sde
    dataset = Dataset.create_from(
        {
            "ed_visits": pd.DataFrame(source_data),
            "demographics": target_frame,
        },
        import_data=False,
        require_all_tables=False,
    )
    source_item = dataset["ed_visits"]
    source_item.table_dictionary.get_column("patient_id").foreign_key = [
        "demographics.PATIENT_ID"
    ]
    if source_sde is not None:
        source_item.table_dictionary.get_column("ed_visit_id").foreign_key = [
            "demographics.SDE"
        ]
    for item in dataset:
        item.validated = True
    return dataset


def test_foreign_key_composite_uses_paired_columns() -> None:
    dataset = _create_dataset(
        ["p1", "p2"],
        ["WSX", "TVS"],
        ["p1"],
        ["TVS"],
    )

    additional_validation(dataset, feedback=False)

    mismatches = [
        issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    ]
    assert {issue.column for issue in mismatches} == {"PATIENT_ID", "ED_VISIT_ID"}
    assert all(issue.ranges == [Range(start=0, end=0)] for issue in mismatches)


def test_foreign_key_path_chunks_report_global_ranges(tmp_path: Path) -> None:
    dataset = _create_dataset(["p1", "p2"], ["WSX", "TVS"], ["p1"])
    source = dataset["ed_visits"]
    csv_path = tmp_path / "ed_visits.csv"
    pd.DataFrame({"PATIENT_ID": ["p1", "p2", "missing"]}).to_csv(csv_path, index=False)
    source.data = csv_path

    additional_validation(dataset, chunk_size=2, feedback=False)

    issue = next(
        issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    )
    assert issue.column == "PATIENT_ID"
    assert issue.ranges == [Range(start=2, end=2)]


def test_unvalidated_path_fk_check_suppresses_warning_and_preserves_ranges(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"])
    source = dataset["ed_visits"]
    csv_path = tmp_path / "ed_visits.csv"
    pd.DataFrame({"PATIENT_ID": ["p1", "missing"]}).to_csv(csv_path, index=False)
    source.data = csv_path
    source.validated = False

    additional_validation(dataset, chunk_size=1, feedback=False)

    output = capsys.readouterr().out
    assert "WARNING: DatasetItem 'ed_visits' has not been validated" not in output
    assert not source.validated
    issue = next(
        issue
        for issue in source.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    )
    assert issue.ranges == [Range(start=1, end=1)]


def test_unvalidated_dataframe_fk_check_suppresses_warning_and_preserves_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["missing"])
    source = dataset["ed_visits"]
    source.validated = False

    additional_validation(dataset, feedback=False)

    output = capsys.readouterr().out
    assert "WARNING: DatasetItem 'ed_visits' has not been validated" not in output
    assert not source.validated
    issue = next(
        issue
        for issue in source.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    )
    assert issue.ranges == [Range(start=0, end=0)]


def test_validated_fk_source_keeps_valediction_iterator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"])
    source = dataset["ed_visits"]
    original_iterate = source.iterate_data_chunks
    calls: list[dict[str, Any]] = []

    def count_iterations(chunk_size: int = 10_000_000, **kwargs: Any) -> Any:
        calls.append(kwargs)
        yield from original_iterate(chunk_size=chunk_size, **kwargs)

    monkeypatch.setattr(source, "iterate_data_chunks", count_iterations)

    additional_validation(dataset, feedback=False)

    assert calls == [{"warn": False, "apply_dtypes": False}]


def test_foreign_key_groups_use_independent_target_tables() -> None:
    dataset = Dataset.create_from(
        {
            "demographics": pd.DataFrame({"PATIENT_ID": ["p1"]}),
            "ed_visits": pd.DataFrame(
                {"PATIENT_ID": ["p1"], "ED_VISIT_ID": ["missing"]}
            ),
            "inpatient_spells": pd.DataFrame({"PATIENT_ID": ["i1"]}),
        },
        import_data=False,
        require_all_tables=False,
    )
    source = dataset["ed_visits"]
    source.table_dictionary.get_column("patient_id").foreign_key = [
        "demographics.PATIENT_ID"
    ]
    source.table_dictionary.get_column("ed_visit_id").foreign_key = [
        "inpatient_spells.PATIENT_ID"
    ]
    dataset["inpatient_spells"].table_dictionary.get_column(
        "patient_id"
    ).foreign_key = None
    for item in dataset:
        item.validated = True

    additional_validation(dataset, feedback=False)

    mismatches = [
        issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    ]
    assert len(mismatches) == 1
    assert mismatches[0].table == "ed_visits"
    assert mismatches[0].column == "ED_VISIT_ID"


def _create_alternative_fk_dataset(
    spell_ids: list[str],
    appointment_ids: list[str],
    encounter_ids: list[object],
) -> Dataset:
    dataset = Dataset.create_from(
        {
            "inpatient_spells": pd.DataFrame({"SPELL_ID": spell_ids}),
            "appointments": pd.DataFrame({"APPOINTMENT_ID": appointment_ids}),
            "diagnoses": pd.DataFrame({"ENCOUNTER_ID": encounter_ids}),
        },
        import_data=False,
        require_all_tables=False,
    )
    dataset["diagnoses"].table_dictionary.get_column("encounter_id").foreign_key = [
        "inpatient_spells.spell_id",
        "appointments.appointment_id",
    ]
    for item in dataset:
        item.validated = True
    return dataset


def test_foreign_key_alternatives_accept_matches_in_either_target() -> None:
    dataset = _create_alternative_fk_dataset(
        ["spell-1"], ["appointment-1"], ["spell-1", "appointment-1"]
    )

    additional_validation(dataset, feedback=False)

    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in dataset.issues
    )


def test_foreign_key_alternatives_report_only_rows_matching_neither_target() -> None:
    dataset = _create_alternative_fk_dataset(
        ["spell-1"], ["appointment-1"], ["spell-1", "missing", "appointment-1"]
    )

    additional_validation(dataset, chunk_size=2, feedback=False)

    issue = next(
        issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    )
    assert issue.table == "diagnoses"
    assert issue.column == "ENCOUNTER_ID"
    assert issue.ranges == [Range(start=1, end=1)]


def test_composite_fk_alternatives_match_as_paired_groups() -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1", "p2"], ["WSX", "TVS"])
    inpatient_item = Dataset.create_from(
        {"inpatient_spells": pd.DataFrame({"PATIENT_ID": ["p2"], "SDE": ["TVS"]})},
        import_data=False,
        require_all_tables=False,
    )[0]
    for column in inpatient_item.table_dictionary:
        column.foreign_key = None
    dataset.append(inpatient_item)
    source = dataset["ed_visits"]
    source.table_dictionary.get_column("patient_id").foreign_key = [
        "demographics.PATIENT_ID",
        "inpatient_spells.PATIENT_ID",
    ]
    source.table_dictionary.get_column("ed_visit_id").foreign_key = [
        "demographics.SDE",
        "inpatient_spells.SDE",
    ]
    for item in dataset:
        item.validated = True

    additional_validation(dataset, feedback=False)

    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in dataset.issues
    )


def test_target_keys_are_cached_during_existing_table_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"])
    target = dataset["demographics"]
    original_iterate = target.iterate_data_chunks
    iterations = 0

    def count_iterations(chunk_size: int = 10_000_000, **kwargs: Any) -> Any:
        nonlocal iterations
        iterations += 1
        yield from original_iterate(chunk_size=chunk_size, **kwargs)

    monkeypatch.setattr(target, "iterate_data_chunks", count_iterations)

    additional_validation(dataset, feedback=False)

    assert iterations == 1


def test_path_target_hashes_accumulate_across_chunks(tmp_path: Path) -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p2"])
    target = dataset["demographics"]
    target_path = tmp_path / "demographics.csv"
    pd.DataFrame({"PATIENT_ID": ["p1", "p2"], "SDE": ["WSX", "TVS"]}).to_csv(
        target_path, index=False
    )
    target.data = target_path

    additional_validation(dataset, chunk_size=1, feedback=False)

    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in dataset.issues
    )


def test_foreign_key_accepts_all_null_optional_relationships() -> None:
    single_key_dataset = _create_dataset(["p1"], ["WSX"], [pd.NA])
    additional_validation(single_key_dataset, feedback=False)
    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
        for issue in single_key_dataset.issues
    )

    composite_key_dataset = _create_dataset(["p1"], ["WSX"], [pd.NA], [pd.NA])
    additional_validation(composite_key_dataset, feedback=False)
    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
        for issue in composite_key_dataset.issues
    )


def test_foreign_key_rejects_partially_null_composite_relationships() -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"], [pd.NA])

    additional_validation(dataset, feedback=False)

    assert any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in dataset.issues
    )


def test_foreign_key_rejects_values_when_target_is_empty() -> None:

    empty_target_dataset = _create_dataset([], [], ["p1"])
    additional_validation(empty_target_dataset, feedback=False)
    empty_issue = next(
        issue
        for issue in empty_target_dataset.issues
        if issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    )
    assert empty_issue.ranges == [Range(start=0, end=0)]


def test_circular_foreign_keys_validate_independent_of_item_order() -> None:
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"])
    dataset["demographics"].table_dictionary.get_column("patient_id").foreign_key = [
        "ed_visits.PATIENT_ID"
    ]

    additional_validation(dataset, feedback=False)

    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in dataset.issues
    )


def test_foreign_key_progress_runs_after_table_checks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    progress_records: list[dict[str, Any]] = []

    class RecordingProgress:
        def __init__(self, **kwargs: Any) -> None:
            self.record = {**kwargs, "steps": [], "completed": 0}
            progress_records.append(self.record)
            self.full_start = None

        def begin_step(self, step: str) -> None:
            self.record["steps"].append(step)

        def complete_step(self) -> None:
            self.record["completed"] += 1

        def retarget_total(self, total: int) -> None:
            self.record["est_total"] = total

        def finish(self, **kwargs: Any) -> None:
            self.record["finish"] = kwargs

        def close(self) -> None:
            self.record["closed"] = True

    monkeypatch.setattr(validation_module, "Progress", RecordingProgress)
    monkeypatch.setattr(
        validation_module,
        "calculate_runtime",
        lambda start: type("Runtime", (), {"message": "0.0s"})(),
    )
    dataset = _create_dataset(["p1"], ["WSX"], ["p1"], ["WSX"])
    unrelated_item = Dataset.create_from(
        {"lab_tests": pd.DataFrame({"TEST_CODE": ["WSX"]})},
        import_data=False,
        require_all_tables=False,
    )[0]
    for column in unrelated_item.table_dictionary:
        column.foreign_key = None
    dataset.append(unrelated_item)
    dataset["ed_visits"].table_dictionary.get_column("ed_visit_id").foreign_key = [
        "lab_tests.TEST_CODE"
    ]

    additional_validation(dataset, feedback=True)

    assert (
        "\nValidating 2 foreign keys across 1 source table" in capsys.readouterr().out
    )
    assert progress_records[-1]["desc"] == "Validating foreign keys: "
    assert progress_records[-1]["est_total"] == 1
    assert progress_records[-1]["starting_step"] == "Checking 'ed_visits'"
    assert progress_records[-1]["steps"] == ["Checking 'ed_visits'"]
    assert progress_records[-1]["finish"]["postfix"] == "Completed (0.0s)"
    assert all(record["closed"] for record in progress_records)


def test_fail_fast_enum_issue_stops_before_final_foreign_key_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records: list[dict[str, Any]] = []

    class RecordingProgress:
        def __init__(self, **kwargs: Any) -> None:
            self.record = {**kwargs, "steps": []}
            progress_records.append(self.record)
            self.full_start = None

        def begin_step(self, step: str) -> None:
            self.record["steps"].append(step)

        def complete_step(self) -> None:
            pass

        def retarget_total(self, total: int) -> None:
            pass

        def finish(self, **kwargs: Any) -> None:
            self.record["finish"] = kwargs

        def close(self) -> None:
            self.record["closed"] = True

    monkeypatch.setattr(validation_module, "Progress", RecordingProgress)
    monkeypatch.setattr(
        validation_module,
        "calculate_runtime",
        lambda start: type("Runtime", (), {"message": "0.0s"})(),
    )
    dataset = _create_dataset(["p1"], ["BAD"], ["p1"])

    with pytest.raises(DataIntegrityError):
        additional_validation(dataset, feedback=True, fail_fast=True)

    assert all(
        record["desc"] != "Validating foreign keys: " for record in progress_records
    )


def test_missing_target_table_is_reported_as_table_level_issue() -> None:
    dataset = Dataset.create_from(
        {"ed_visits": pd.DataFrame({"PATIENT_ID": ["p1"]})},
        import_data=False,
        require_all_tables=False,
    )
    item = dataset["ed_visits"]
    item.table_dictionary.get_column("patient_id").foreign_key = [
        "demographics.PATIENT_ID"
    ]
    item.validated = True

    additional_validation(dataset, feedback=False)

    issue = next(iter(dataset.issues))
    assert issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
    assert issue.table == "demographics"
    assert issue.column is None


def test_create_from_requires_all_dictionary_tables_but_allows_empty_tables() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)
    empty_tables = {
        table.name: pd.DataFrame(columns=[column.name for column in table])
        for table in dictionary
    }

    dataset = Dataset.create_from(empty_tables, import_data=False)

    assert len(dataset) == len(dictionary)
    with pytest.raises(ValueError, match="missing required table"):
        Dataset.create_from(
            {"demographics": empty_tables["demographics"]}, import_data=False
        )


def test_create_from_requires_a_folder_path(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "demographics.csv"
    pd.DataFrame({"PATIENT_ID": ["p1"]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="not a valid directory"):
        Dataset.create_from(
            csv_path,
            import_data=False,
            require_all_tables=False,
        )
