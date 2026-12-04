import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import valediction.datasets.datasets as valediction_datasets
from valediction.datasets.datasets import DatasetItem
from valediction.exceptions import DataIntegrityError
from valediction.validation.helpers import Range

from connectd import dataset as dataset_module
from connectd import validation as validation_module
from connectd.dataset import ConnectDDatasetItem, Dataset
from connectd.issues import ConnectDIssueType
from connectd.validation import additional_validation, validate_enumerations


# Helpers
def helper_xxx() -> None:
    pass


# Fixtures
@pytest.fixture(params=[None, "xxx"], ids=["test_none", "test_xxx"])
def arg_name_xxx(request: pytest.FixtureRequest) -> Any:
    return request.param


### ====================== ###
### ---------TESTS---------###
### ====================== ###


def _create_dataset(values: list[object]) -> Dataset:
    return Dataset.create_from(
        {"demographics": pd.DataFrame({"sde": values})},
        import_data=False,
        require_all_tables=False,
    )


def _get_item(dataset: Dataset) -> DatasetItem:
    return dataset[0]


def test_dataset_factories_create_owned_connectd_items(tmp_path: Path) -> None:
    dataframe_dataset = Dataset.create_from(
        {"demographics": pd.DataFrame({"sde": ["WSX"]})},
        import_data=False,
        require_all_tables=False,
    )
    csv_directory = tmp_path / "path-backed"
    csv_directory.mkdir()
    pd.DataFrame({"ed_visit_id": []}).to_csv(
        csv_directory / "ed_visits.csv",
        index=False,
    )
    path_dataset = Dataset.create_from(
        csv_directory,
        import_data=False,
        require_all_tables=False,
    )

    assert isinstance(dataframe_dataset[0], ConnectDDatasetItem)
    assert dataframe_dataset[0]._dataset_owner is dataframe_dataset
    assert isinstance(path_dataset[0], ConnectDDatasetItem)
    assert path_dataset[0]._dataset_owner is path_dataset


def _record_progress(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    class RecordingProgress:
        def __init__(self, **kwargs: Any) -> None:
            self.full_start = None
            self.record = {
                **kwargs,
                "steps": [],
                "completed": 0,
                "retargets": [],
                "finish": None,
                "closed": False,
            }
            records.append(self.record)

        def begin_step(self, step: str) -> None:
            self.record["steps"].append(step)

        def complete_step(self) -> None:
            self.record["completed"] += 1

        def retarget_total(self, new_total: int) -> None:
            self.record["est_total"] = new_total
            self.record["retargets"].append(new_total)

        def finish(self, **kwargs: Any) -> None:
            self.record["finish"] = kwargs

        def close(self) -> None:
            self.record["closed"] = True

    monkeypatch.setattr(validation_module, "Progress", RecordingProgress)
    monkeypatch.setattr(
        validation_module,
        "calculate_runtime",
        lambda start: SimpleNamespace(message="0.0s"),
    )
    return records


def test_progress_formats_unknown_remaining_time_consistently() -> None:
    known_total = validation_module.Progress(
        desc="Known total",
        est_total=10,
        starting_step="Starting",
    )
    unknown_total = validation_module.Progress(
        desc="Unknown total",
        est_total=None,
        starting_step="Starting",
    )
    try:
        assert "[00:00<??:??," in str(known_total.bar)
        assert "[00:00<??:??," in str(unknown_total.bar)
    finally:
        known_total.close()
        unknown_total.close()


def _prepare_synthetic_dataset(
    tmp_path: Path,
    name: str,
    invalid_enumeration: bool = False,
    remove_required_column: bool = False,
) -> Path:
    source_path = Path(__file__).parents[1] / "src" / "connectd" / "synthetic"
    data_path = tmp_path / name
    shutil.copytree(source_path, data_path)

    if remove_required_column:
        lab_tests_path = data_path / "lab_tests.csv"
        lab_tests = pd.read_csv(lab_tests_path)
        lab_tests = lab_tests.drop(columns=["TEST_CODE"])
        lab_tests.to_csv(lab_tests_path, index=False)

    if invalid_enumeration:
        demographics_path = data_path / "demographics.csv"
        demographics = pd.read_csv(demographics_path)
        demographics.loc[0, "SDE"] = "BAD"
        demographics.to_csv(demographics_path, index=False)

    return data_path


def test_valid_enumerations_and_nulls_are_accepted() -> None:
    dataset = _create_dataset(["WSX", "TVS", "KMS", None, pd.NA])

    issues = validate_enumerations(_get_item(dataset))

    assert len(issues) == 0


def test_invalid_enumeration_reports_global_row_range() -> None:
    dataset = _create_dataset(["WSX", "TVS", "BAD", "KMS"])

    issues = validate_enumerations(_get_item(dataset), chunk_size=2)

    assert len(issues) == 1
    issue = next(iter(issues))
    assert issue.type is ConnectDIssueType.ENUMERATION_MISMATCH
    assert issue.table == "demographics"
    assert issue.column == "sde"
    assert issue.ranges == [Range(start=2, end=2)]


def test_enumeration_issue_uses_actual_csv_column_for_inspection() -> None:
    dataset = Dataset.create_from(
        {"demographics": pd.DataFrame({"SDE": ["BAD"]})},
        import_data=False,
        require_all_tables=False,
    )

    issue = next(iter(validate_enumerations(_get_item(dataset))))
    inspected = issue.inspect(print_header=False)

    assert issue.column == "SDE"
    assert inspected["SDE"].tolist() == ["BAD"]


def test_csv_chunking_preserves_global_row_offsets(tmp_path: Path) -> None:
    dataset = _create_dataset([])
    item = _get_item(dataset)
    csv_path = tmp_path / "demographics.csv"
    pd.DataFrame({"sde": ["WSX", "TVS", "KMS", "BAD"]}).to_csv(
        csv_path,
        index=False,
    )
    item.data = csv_path

    issues = validate_enumerations(item, chunk_size=2)

    issue = next(iter(issues))
    assert issue.ranges == [Range(start=3, end=3)]


def test_additional_validation_aggregates_issues_and_honors_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)
    dataset = _create_dataset(["WSX", "BAD"])

    additional_validation(dataset, feedback=False)

    assert len(dataset.issues) == 1
    assert len(_get_item(dataset).issues) == 1
    assert not dataset.validated

    fail_fast_dataset = _create_dataset(["WSX", "BAD"])
    with pytest.raises(DataIntegrityError):
        additional_validation(fail_fast_dataset, feedback=False, fail_fast=True)

    assert len(fail_fast_dataset.issues) == 1
    assert len(_get_item(fail_fast_dataset).issues) == 1
    fail_fast_progress = progress_records[1]
    assert fail_fast_progress["completed"] == 1
    assert fail_fast_progress["finish"] == {
        "postfix": "Additional Validation Interrupted (0.0s)",
        "good": False,
        "complete": False,
    }
    assert fail_fast_progress["closed"]


def test_additional_validation_reports_one_progress_step_per_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)
    dataset = Dataset.create_from(
        {
            "demographics": pd.DataFrame({"sde": ["WSX"]}),
            "ed_visits": pd.DataFrame({"ed_visit_id": []}),
        },
        import_data=False,
        require_all_tables=False,
    )
    for item in dataset:
        item.validated = True

    additional_validation(dataset, feedback=True, apply_dtypes=True)

    assert len(progress_records) == len(dataset)
    max_name_length = max(len(item.name) for item in dataset)
    for progress, item in zip(progress_records, dataset, strict=True):
        padding = " " * (max_name_length - len(item.name))
        assert progress["desc"] == f"Validating {item.name}: {padding}"
        assert progress["enabled"] is True
        assert progress["starting_step"] == "Preparing validation checks"
        assert set(progress["steps"]).issubset(
            {
                "Loading data chunk",
                "Preparing data chunk",
                "Checking enumerations",
                "Checking vocabularies",
                "Caching foreign keys",
                "Caching foreign keys (skipped)",
                "Applying 'demographics'",
                "Applying 'ed_visits'",
                "Applying Data Types (skipped): 'demographics'",
                "Applying Data Types (skipped): 'ed_visits'",
            }
        )
        cache_steps = {
            step
            for step in progress["steps"]
            if step.startswith("Caching foreign keys")
        }
        assert len(cache_steps) == 1
        assert progress["steps"][-1].startswith("Applying")
        counted_steps = [
            step
            for step in progress["steps"]
            if step not in {"Loading data chunk", "Preparing data chunk"}
        ]
        assert progress["completed"] == len(counted_steps)
        assert progress["est_total"] == progress["completed"]
        assert progress["retargets"][0] == progress["completed"]
        assert progress["finish"] == {
            "postfix": "Completed (0.0s)",
            "good": True,
        }
        assert progress["closed"]
    assert len({len(progress["desc"]) for progress in progress_records}) == 1
    assert any(
        "Caching foreign keys (skipped)" in progress["steps"]
        for progress in progress_records
    )


def test_dataset_validate_progress_has_clear_round_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    progress_records = _record_progress(monkeypatch)
    data_path = _prepare_synthetic_dataset(tmp_path, "dataset-progress-startup")
    dataset = Dataset.create_from(data_path)

    assert dataset.validate(feedback=False)

    assert (
        f"Validating {len(dataset)} table (extended checks)" in capsys.readouterr().out
    )
    item_progress = [
        record
        for record in progress_records
        if record["desc"].startswith("Validating ")
        and not record["desc"].startswith("Validating foreign keys:")
    ]
    assert len(item_progress) == len(dataset)
    for record in item_progress:
        assert record["starting_step"] == "Preparing validation checks"
        assert record["steps"][-1].startswith("Applying")
        assert record["completed"] == record["est_total"]
        assert record["closed"]

    foreign_key_progress = next(
        record
        for record in progress_records
        if record["desc"].startswith("Validating foreign keys:")
    )
    assert foreign_key_progress["starting_step"].startswith("Checking '")
    assert foreign_key_progress["completed"] == foreign_key_progress["est_total"]
    assert foreign_key_progress["closed"]


@pytest.mark.parametrize(
    ("has_issues", "status", "color"),
    [
        (False, "Dataset Validation Completed (", "\033[1;92m"),
        (True, "Dataset Validation Completed with Issues (", "\033[1;31m"),
    ],
)
def test_dataset_validate_prints_colored_completion_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    has_issues: bool,
    status: str,
    color: str,
) -> None:
    dataset = _create_dataset(["WSX"])

    def validate_base(dataset: Dataset, **kwargs: Any) -> None:
        for item in dataset:
            item._base_validated = True
            item._additionally_validated = True
            item._sync_validation_state()

    def validate_connectd(dataset: Dataset, **kwargs: Any) -> None:
        for item in dataset:
            item._additionally_validated = not has_issues
            item._sync_validation_state()

    monkeypatch.setattr(dataset_module.ValeDataset, "validate", validate_base)
    monkeypatch.setattr(dataset_module, "additional_validation", validate_connectd)

    dataset.validate(feedback=True)

    output = capsys.readouterr().out
    assert any(
        line.startswith(f"{color}{status}") and line.endswith("s)\033[0m")
        for line in output.splitlines()
    )
    assert output.endswith("\n\n")


def test_additional_validation_suppresses_progress_when_feedback_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)

    additional_validation(_create_dataset(["WSX"]), feedback=False)

    assert progress_records[0]["enabled"] is False


def test_dtype_progress_includes_skipped_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)

    class DtypeItem:
        def __init__(
            self,
            name: str,
            *,
            eligible: bool,
            is_dataframe: bool,
        ) -> None:
            self.name = name
            self.eligible = eligible
            self.is_dataframe = is_dataframe
            self.applied = False

        def _dtypes_eligible(self) -> bool:
            return self.eligible

        def apply_dictionary(self) -> None:
            self.applied = True

    items = [
        DtypeItem("demographics", eligible=True, is_dataframe=True),
        DtypeItem("ed_visits", eligible=False, is_dataframe=True),
        DtypeItem("diagnoses", eligible=True, is_dataframe=False),
    ]

    progress = validation_module.Progress(
        desc="Validating test_table: ",
        est_total=len(items),
        enabled=True,
    )
    for item in items:
        validation_module._apply_dictionary_for_item(item, progress)
    progress.finish(postfix="Completed (0.0s)", good=True)
    progress.close()

    record = progress_records[0]
    assert record["desc"] == "Validating test_table: "
    assert record["est_total"] == len(items)
    assert record["steps"] == [
        "Applying 'demographics'",
        "Applying Data Types (skipped): 'ed_visits'",
        "Applying Data Types (skipped): 'diagnoses'",
    ]
    assert record["completed"] == len(items)
    assert record["finish"] == {
        "postfix": "Completed (0.0s)",
        "good": True,
    }
    assert record["closed"]
    assert items[0].applied
    assert not items[1].applied
    assert not items[2].applied


def test_additional_validation_retargets_progress_for_csv_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)
    dataset = _create_dataset([])
    item = _get_item(dataset)
    csv_path = tmp_path / "demographics.csv"
    pd.DataFrame({"sde": ["WSX"] * 2000}).to_csv(csv_path, index=False)
    item.data = csv_path
    item.validated = True

    additional_validation(dataset, chunk_size=200)

    progress = progress_records[0]
    assert progress["est_total"] > 3
    assert progress["retargets"]
    assert progress["completed"] > 3
    assert progress["starting_step"] == "Preparing validation checks"
    assert "Loading data chunk" in progress["steps"]
    assert progress["closed"]


def test_synthetic_dataset_validates_and_returns_true(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "synthetic-valid")
    dataset = Dataset.create_from(data_path)
    assert all(item.is_dataframe for item in dataset)

    def reject_csv_reread(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Imported data must not be reread from CSV")

    monkeypatch.setattr(valediction_datasets, "iter_csv_chunks", reject_csv_reread)

    assert dataset.validate(feedback=False)
    assert all(item.validated for item in dataset)
    assert "has not been validated" not in capsys.readouterr().out


def test_item_validation_hooks_run_base_then_additional_checks(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "item-validation-hooks")
    dataset = Dataset.create_from(data_path)
    item = dataset["demographics"]

    assert ConnectDDatasetItem.validate is not DatasetItem.validate
    item._base_validate(feedback=False, apply_dtypes=False)
    assert item.validated
    assert not item._dtypes_applied

    item._additionally_validate()
    assert item.validated
    assert item._base_validated
    assert item._additionally_validated
    assert item._foreign_keys_validated
    assert len(item.issues) == 0


def test_direct_item_validation_runs_connectd_checks(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "direct-item-enumeration",
        invalid_enumeration=True,
    )
    dataset = Dataset.create_from(data_path)
    item = dataset["demographics"]

    item.validate(feedback=False)

    assert not item.validated
    assert any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in item.issues
    )
    assert any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in dataset.issues
    )
    assert not dataset.validated


def test_direct_item_validation_reports_connectd_and_fk_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    progress_records = _record_progress(monkeypatch)
    data_path = _prepare_synthetic_dataset(tmp_path, "direct-item-progress")
    dataset = Dataset.create_from(data_path)
    capsys.readouterr()
    item = dataset["lab_tests"]

    item.validate(feedback=True)

    captured = capsys.readouterr()
    assert captured.out == "Validating lab_tests:\n\n"
    assert item.validator.progress.desc == "Validating (base checks):"
    connectd_progress = next(
        record
        for record in progress_records
        if record["desc"] == "Validating (vocabularies):"
    )
    assert connectd_progress["starting_step"] == "Preparing validation checks"
    assert any(
        step in {"Checking enumerations", "Checking vocabularies"}
        for step in connectd_progress["steps"]
    )
    assert connectd_progress["steps"][-1] == "Applying 'lab_tests'"
    assert connectd_progress["completed"] == connectd_progress["est_total"]
    assert connectd_progress["closed"]

    foreign_key_progress = next(
        record
        for record in progress_records
        if record["desc"] == "Validating (foreign_keys):"
    )
    assert foreign_key_progress["starting_step"].startswith("Caching '")
    assert any(step.startswith("Caching '") for step in foreign_key_progress["steps"])
    assert any(step == "Checking 'lab_tests'" for step in foreign_key_progress["steps"])
    assert foreign_key_progress["completed"] == foreign_key_progress["est_total"]
    assert foreign_key_progress["closed"]


def test_direct_item_validation_honours_fail_fast(tmp_path: Path) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "direct-item-fail-fast",
        invalid_enumeration=True,
    )
    dataset = Dataset.create_from(data_path)
    item = dataset["demographics"]

    with pytest.raises(DataIntegrityError):
        item.validate(feedback=False, fail_fast=True)

    assert not item.validated
    assert any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in item.issues
    )
    assert any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in dataset.issues
    )


def test_detached_item_cannot_run_connectd_validation() -> None:
    dataset = _create_dataset(["WSX"])
    item = dataset[0]
    dataset.remove(item)

    with pytest.raises(ValueError, match="must belong to a Dataset"):
        item.validate(feedback=False)


def test_direct_item_validation_applies_dtypes_before_fk_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "direct-item-dtype-order")
    dataset = Dataset.create_from(data_path)
    item = dataset["diagnoses"]
    events: list[str] = []
    original_validate_additional = validation_module.validate_item_additional
    original_validate_foreign_keys = validation_module.validate_foreign_keys
    original_apply_dictionary = DatasetItem.apply_dictionary

    def record_additional(*args: Any, **kwargs: Any) -> Any:
        events.append("connectd")
        return original_validate_additional(*args, **kwargs)

    def record_apply_dictionary(target: DatasetItem) -> Any:
        events.append("dtypes")
        return original_apply_dictionary(target)

    def record_foreign_keys(*args: Any, **kwargs: Any) -> Any:
        events.append("foreign-keys")
        return original_validate_foreign_keys(*args, **kwargs)

    monkeypatch.setattr(dataset_module, "validate_item_additional", record_additional)
    monkeypatch.setattr(validation_module, "validate_foreign_keys", record_foreign_keys)
    monkeypatch.setattr(DatasetItem, "apply_dictionary", record_apply_dictionary)

    item.validate(feedback=False)

    assert events == ["connectd", "dtypes", "foreign-keys"]
    assert item._dtypes_applied


def test_direct_item_validation_rebuilds_outgoing_fk_targets(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "direct-item-fresh-fk")
    dataset = Dataset.create_from(data_path)
    diagnoses = dataset["diagnoses"]

    diagnoses.validate(feedback=False)
    assert diagnoses.validated
    assert diagnoses._base_validated
    assert diagnoses._additionally_validated
    assert diagnoses._foreign_keys_validated
    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
        for issue in diagnoses.issues
    )

    target = dataset["inpatient_spells"]
    target.data.loc[0, "SPELL_ID"] = "missing-spell-target"
    diagnoses.validate(feedback=False)

    assert not diagnoses.validated
    assert diagnoses._base_validated
    assert diagnoses._additionally_validated
    assert not diagnoses._foreign_keys_validated
    assert diagnoses._dtypes_applied
    assert any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
        for issue in diagnoses.issues
    )


def test_path_item_applies_dtypes_after_first_two_rounds_despite_fk_failure(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "path-item-fk-dtype")
    target_path = data_path / "inpatient_spells.csv"
    target_frame = pd.read_csv(target_path)
    target_frame.loc[0, "SPELL_ID"] = "changed-spell-id"
    target_frame.to_csv(target_path, index=False)
    dataset = Dataset.create_from(data_path, import_data=False)

    assert not dataset.validate(feedback=False)
    diagnoses = dataset["diagnoses"]
    assert diagnoses._base_validated
    assert diagnoses._additionally_validated
    assert not diagnoses._foreign_keys_validated
    assert not diagnoses.validated
    assert diagnoses.is_path
    assert not diagnoses._dtypes_applied

    dataset.import_data()

    assert diagnoses.is_dataframe
    assert diagnoses._dtypes_applied
    assert not diagnoses.validated


def test_direct_item_validation_does_not_check_incoming_fks(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "direct-item-incoming-fk")
    dataset = Dataset.create_from(data_path)
    target = dataset["inpatient_spells"]
    target.data.loc[0, "SPELL_ID"] = "changed-spell-id"

    target.validate(feedback=False)

    assert target.validated
    assert not any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH for issue in target.issues
    )
    assert not dataset.validated

    assert not dataset.validate(feedback=False)
    diagnoses = dataset["diagnoses"]
    assert not diagnoses.validated
    assert diagnoses._dtypes_applied
    assert any(
        issue.type is ConnectDIssueType.FOREIGN_KEY_MISMATCH
        and issue.table == "diagnoses"
        for issue in dataset.issues
    )


def test_direct_item_validation_cannot_certify_dataset(
    tmp_path: Path,
) -> None:
    data_path = _prepare_synthetic_dataset(tmp_path, "direct-item-completion")
    dataset = Dataset.create_from(data_path)

    for item in dataset:
        item.validate(feedback=False)

    assert all(item.validated for item in dataset)
    assert not dataset.validated
    assert dataset.validate(feedback=False)
    assert dataset.validated
    assert all(
        item._base_validated
        and item._additionally_validated
        and item._foreign_keys_validated
        for item in dataset
    )


def test_dataset_applies_dtypes_before_foreign_key_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    original_validate = DatasetItem.validate
    original_apply_dictionary = DatasetItem.apply_dictionary
    original_fk_phase = validation_module._validate_foreign_key_phase

    def record_validate(item: DatasetItem, *args: Any, **kwargs: Any) -> Any:
        events.append(("base-validation", kwargs.get("apply_dtypes")))
        return original_validate(item, *args, **kwargs)

    def record_apply_dictionary(item: DatasetItem) -> Any:
        events.append(("apply-dictionary", item.name))
        return original_apply_dictionary(item)

    def record_fk_phase(*args: Any, **kwargs: Any) -> Any:
        events.append(("foreign-key-validation", None))
        result = original_fk_phase(*args, **kwargs)
        return result

    monkeypatch.setattr(DatasetItem, "validate", record_validate)
    monkeypatch.setattr(DatasetItem, "apply_dictionary", record_apply_dictionary)
    monkeypatch.setattr(
        validation_module, "_validate_foreign_key_phase", record_fk_phase
    )

    data_path = _prepare_synthetic_dataset(tmp_path, "deferred-dictionary")
    dataset = Dataset.create_from(data_path)

    assert not any(event[0] == "apply-dictionary" for event in events)
    assert dataset.validate(feedback=False)

    assert all(value is False for event, value in events if event == "base-validation")
    foreign_key_index = events.index(("foreign-key-validation", None))
    application_events = [
        (index, name)
        for index, (event, name) in enumerate(events)
        if event == "apply-dictionary"
    ]
    assert len(application_events) == len(dataset)
    assert all(index < foreign_key_index for index, _ in application_events)
    assert all(
        index
        > max(
            event_index
            for event_index, (event, _) in enumerate(events)
            if event == "base-validation"
        )
        for index, _ in application_events
    )
    assert {name for _, name in application_events} == {item.name for item in dataset}


def test_invalid_extended_validation_does_not_apply_dictionary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    applied_items: list[str] = []
    original_apply_dictionary = DatasetItem.apply_dictionary

    def record_apply_dictionary(item: DatasetItem) -> Any:
        applied_items.append(item.name)
        return original_apply_dictionary(item)

    monkeypatch.setattr(DatasetItem, "apply_dictionary", record_apply_dictionary)
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "invalid-extended-dictionary",
        invalid_enumeration=True,
    )
    dataset = Dataset.create_from(data_path)

    assert not dataset.validate(feedback=False)

    demographics = next(item for item in dataset if item.name == "demographics")
    assert not demographics.validated
    assert demographics.name not in applied_items
    assert set(applied_items) == {
        item.name for item in dataset if item.name != demographics.name
    }


def test_path_data_applies_dictionary_when_imported_after_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    applied_items: list[str] = []
    original_apply_dictionary = DatasetItem.apply_dictionary

    def record_apply_dictionary(item: DatasetItem) -> Any:
        applied_items.append(item.name)
        return original_apply_dictionary(item)

    monkeypatch.setattr(DatasetItem, "apply_dictionary", record_apply_dictionary)
    data_path = _prepare_synthetic_dataset(tmp_path, "post-validation-import")
    dataset = Dataset.create_from(data_path, import_data=False)

    assert dataset.validate(feedback=False)
    assert all(item.is_path and item.validated for item in dataset)
    assert applied_items == []

    dataset.import_data()

    assert all(item.is_dataframe and item.validated for item in dataset)
    assert set(applied_items) == {item.name for item in dataset}
    assert len(applied_items) == len(dataset)


def test_dataset_validate_returns_false_for_enumeration_issue(tmp_path: Path) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "invalid-enumeration",
        invalid_enumeration=True,
    )
    dataset = Dataset.create_from(data_path)

    assert not dataset.validate(feedback=False)
    issue = next(
        issue
        for issue in dataset.issues
        if issue.type is ConnectDIssueType.ENUMERATION_MISMATCH
    )
    assert issue.table == "demographics"
    assert issue.column == "SDE"
    assert issue.ranges == [Range(start=0, end=0)]


def test_dataset_validate_preserves_valediction_failures(tmp_path: Path) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "valediction-failure",
        remove_required_column=True,
    )
    dataset = Dataset.create_from(data_path)

    assert not dataset.validate(feedback=False)
    lab_tests = next(item for item in dataset if item.name == "lab_tests")
    assert not lab_tests.validated
    assert len(lab_tests.issues) > 0


def test_unchecked_items_remain_unvalidated_if_additional_validation_interrupts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_records = _record_progress(monkeypatch)
    data_path = _prepare_synthetic_dataset(tmp_path, "interrupted-additional")
    dataset = Dataset.create_from(data_path)
    original_check_vocabulary_chunk = validation_module._check_vocabulary_chunk
    calls = 0
    completed_when_interrupted: int | None = None

    def interrupt_on_second_item(item: DatasetItem, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls, completed_when_interrupted
        calls += 1
        if calls == 2:
            completed_when_interrupted = progress_records[-1]["completed"]
            raise RuntimeError("Interrupted additional validation")
        return original_check_vocabulary_chunk(item, *args, **kwargs)

    monkeypatch.setattr(
        validation_module, "_check_vocabulary_chunk", interrupt_on_second_item
    )

    with pytest.raises(RuntimeError, match="Interrupted additional validation"):
        dataset.validate(feedback=False)

    items = list(dataset)
    assert calls == 2
    assert items[0]._base_validated
    assert items[0]._additionally_validated
    assert not items[0]._foreign_keys_validated
    assert items[0]._dtypes_applied
    assert not items[0].validated
    assert all(not item.validated for item in items[1:])
    assert completed_when_interrupted is not None
    progress = next(
        record
        for record in progress_records
        if record["finish"]
        and record["finish"]["postfix"].startswith("Additional Validation Interrupted")
    )
    assert progress["completed"] == completed_when_interrupted
    assert progress["finish"] == {
        "postfix": "Additional Validation Interrupted (0.0s)",
        "good": False,
        "complete": False,
    }
    assert progress["closed"]
    first_item_progress = next(
        record
        for record in progress_records
        if record["desc"].startswith(f"Validating {items[0].name}:")
        and any(step.startswith("Applying") for step in record["steps"])
    )
    assert first_item_progress["steps"][-1] == f"Applying '{items[0].name}'"
    counted_steps = [
        step
        for step in first_item_progress["steps"]
        if step not in {"Loading data chunk", "Preparing data chunk"}
    ]
    assert first_item_progress["completed"] == len(counted_steps)


def test_dataset_validate_fail_fast_raises_for_enumeration_issue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "fail-fast-enumeration",
        invalid_enumeration=True,
    )
    dataset = Dataset.create_from(data_path)
    original_vocabulary_check = validation_module._check_vocabulary_chunk

    def reject_vocabulary_check(item: DatasetItem, *args: Any, **kwargs: Any) -> Any:
        if item.name == "demographics":
            raise AssertionError("Fail-fast must stop before vocabulary checks")
        return original_vocabulary_check(item, *args, **kwargs)

    monkeypatch.setattr(
        validation_module, "_check_vocabulary_chunk", reject_vocabulary_check
    )

    with pytest.raises(DataIntegrityError):
        dataset.validate(feedback=False, fail_fast=True)

    assert any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in dataset.issues
    )


def test_valediction_fail_fast_precedes_connectd_checks(tmp_path: Path) -> None:
    data_path = _prepare_synthetic_dataset(
        tmp_path,
        "base-validation-failure",
        invalid_enumeration=True,
        remove_required_column=True,
    )
    dataset = Dataset.create_from(data_path)

    with pytest.raises(DataIntegrityError):
        dataset.validate(feedback=False, fail_fast=True)

    assert not any(
        issue.type is ConnectDIssueType.ENUMERATION_MISMATCH for issue in dataset.issues
    )


# Run
if __name__ == "__main__":
    pytest.main([__file__])
