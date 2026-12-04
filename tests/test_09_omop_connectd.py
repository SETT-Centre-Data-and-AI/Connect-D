from types import SimpleNamespace

import pytest
from valediction.validation.issues import Issues, IssueType, Range

from connectd import transformation as transformation_module
from connectd.exceptions import OMOPError, TransformationInstructionError
from connectd.omop.builder import Builder
from connectd.omop.results import OutputIssue
from connectd.synthetic import create_synthetic_dataset


@pytest.fixture(scope="module")
def validated_synthetic_dataset():
    dataset = create_synthetic_dataset()
    assert dataset.validate(feedback=False)
    return dataset


def _record_progress(monkeypatch):
    records = []
    messages = []

    class RecordingProgress:
        def __init__(self, **kwargs):
            self.full_start = None
            self.record = {
                **kwargs,
                "steps": [],
                "completed": 0,
                "finish": None,
                "closed": False,
            }
            records.append(self.record)

        def begin_step(self, step):
            self.record["steps"].append(step)

        def complete_step(self):
            self.record["completed"] += 1

        def finish(self, **kwargs):
            self.record["finish"] = kwargs

        def close(self):
            self.record["closed"] = True

    monkeypatch.setattr(transformation_module, "Progress", RecordingProgress)
    monkeypatch.setattr("connectd.omop.builder.Progress", RecordingProgress)
    monkeypatch.setattr(
        transformation_module,
        "calculate_runtime",
        lambda start: SimpleNamespace(message="0.0s"),
    )
    monkeypatch.setattr(
        "connectd.omop.builder.calculate_runtime",
        lambda start: SimpleNamespace(message="0.0s"),
    )
    monkeypatch.setattr(
        transformation_module,
        "print_bold_green",
        lambda message: messages.append(("green", message)),
    )
    monkeypatch.setattr(
        transformation_module,
        "print_bold_red",
        lambda message: messages.append(("bold_red", message)),
    )
    monkeypatch.setattr(
        transformation_module,
        "print_red",
        lambda message: messages.append(("red", message)),
    )
    return records, messages


def test_transformation_progress_ticks_once_per_logged_transformation(
    monkeypatch, capsys, validated_synthetic_dataset
):
    progress_records, messages = _record_progress(monkeypatch)
    reported_issues = []
    report_issues = transformation_module._report_transformation_issues

    def record_issues(issues, output_issues):
        found_issues = report_issues(issues, output_issues)
        reported_issues.append(found_issues)
        return found_issues

    monkeypatch.setattr(
        transformation_module, "_report_transformation_issues", record_issues
    )
    dataset = validated_synthetic_dataset

    successful = dataset.transform_to_omop(feedback=True)
    builder = dataset.omop
    assert successful is (not reported_issues[0])
    assert builder is not None
    assert builder.dataset is dataset
    assert builder._assembled
    assert not builder.person.data.empty
    log = builder.transformation_log
    max_name_length = max(map(len, transformation_module.TABLE_NAMES))

    assert len(progress_records) == transformation_module.TABLE_COUNT + 1
    for progress, table_name in zip(
        progress_records[:-1], transformation_module.TABLE_NAMES, strict=True
    ):
        transformation_count = int((log["target_table"] == table_name).sum())
        name_padding = " " * (max_name_length - len(table_name))
        assert progress["desc"] == f"Building {table_name}: {name_padding}"
        assert progress["est_total"] == transformation_count
        assert progress["enabled"] is True
        assert len(progress["steps"]) == progress["completed"] == transformation_count
        expected_steps = [
            f"Building {row.target_column} ({row.function})"
            for row in log.loc[log["target_table"] == table_name].itertuples()
        ]
        assert progress["steps"] == expected_steps
        table_has_issues = bool(builder[table_name].issues)
        assert progress["finish"]["good"] == (not table_has_issues)
        assert progress["finish"]["postfix"].startswith(
            "Completed with issues" if table_has_issues else "Completed"
        )
        assert progress["closed"]
    assert sum(record["completed"] for record in progress_records[:-1]) == len(log)
    finalisation_progress = progress_records[-1]
    assert finalisation_progress["desc"] == transformation_module.FINALISING_LABEL
    assert (
        len(finalisation_progress["desc"])
        == transformation_module.MAX_BUILD_LABEL_LENGTH
    )
    assert finalisation_progress["est_total"] == 2
    assert finalisation_progress["enabled"] is True
    assert finalisation_progress["steps"] == [
        "Assembling tables and locking Builder",
        "Collecting output issues",
    ]
    assert finalisation_progress["completed"] == 2
    assert finalisation_progress["closed"]
    assert len(log) == 88
    output = capsys.readouterr().out
    assert "Building 9 OMOP tables" in output
    assert "\n\n" in output
    found_issues = finalisation_progress["finish"]["postfix"].startswith(
        "Completed with issues"
    )
    message_kind = "bold_red" if found_issues else "green"
    message_text = (
        "OMOP Transformation Completed with Issues (0.0s)"
        if found_issues
        else "OMOP Transformation Completed (0.0s)"
    )
    assert (message_kind, message_text) in messages


@pytest.mark.parametrize("has_issues", [False, True])
def test_transform_reports_success_according_to_issue_state(monkeypatch, has_issues):
    _, messages = _record_progress(monkeypatch)
    issues = Issues()
    if has_issues:
        issues.add(
            IssueType.REQUIRED_NULL,
            "person",
            "gender_concept_id",
            [Range(0, 0)],
        )
    build_feedback = []
    finalisation_options = {}

    def build(builder, *, feedback, max_table_name_length):
        build_feedback.append(feedback)

    def finalise(**kwargs):
        finalisation_options.update(kwargs)
        return ()

    builder = SimpleNamespace(issues=issues, finalise=finalise)
    monkeypatch.setattr(
        transformation_module, "Builder", lambda *args, **kwargs: builder
    )
    for name in (
        "_build_location",
        "_build_care_site",
        "_build_person",
        "_build_visit_occurrence",
        "_build_condition",
        "_build_observation",
        "_build_measurement",
        "_build_drug_exposure",
        "_build_death",
    ):
        monkeypatch.setattr(transformation_module, name, build)

    actual_builder, successful = transformation_module.transform_to_omop(
        SimpleNamespace(), feedback=False
    )

    assert actual_builder is builder
    assert successful is (not has_issues)
    assert build_feedback == [False] * transformation_module.TABLE_COUNT
    assert finalisation_options["feedback"] is False
    assert not any(
        "OMOP Transformation Completed" in message for _, message in messages
    )


@pytest.mark.parametrize("feedback", [True, False])
def test_table_progress_finishes_red_for_issues(
    monkeypatch, validated_synthetic_dataset, feedback
):
    progress_records, _ = _record_progress(monkeypatch)
    builder = Builder(validated_synthetic_dataset)

    @transformation_module._with_table_progress("person", total_steps=1)
    def build_with_issue(builder):
        builder.person.year_of_birth._issues.add(
            IssueType.TYPE_MISMATCH, "person", "year_of_birth"
        )

    build_with_issue(
        builder,
        feedback=feedback,
        max_table_name_length=transformation_module.MAX_TABLE_NAME_LENGTH,
    )

    assert progress_records[0]["finish"]["good"] is False
    assert progress_records[0]["enabled"] is feedback
    assert progress_records[0]["finish"]["postfix"].startswith("Completed with issues")


def test_transformation_issue_warning_matches_validation_format(monkeypatch):
    _, messages = _record_progress(monkeypatch)
    issues = Issues()
    issues.add(
        IssueType.REQUIRED_NULL,
        "drug_exposure",
        "drug_concept_id",
        [Range(0, 9)],
    )
    output_issues = (
        OutputIssue(
            "required",
            "drug_exposure",
            "drug_concept_id",
            tuple(range(10)),
            "Required field or primary-key component is null.",
        ),
        OutputIssue(
            "required_table",
            "observation_period",
            None,
            (),
            "Required table contains no rows.",
        ),
    )

    assert (
        transformation_module._report_transformation_issues(issues, output_issues)
        is True
    )
    expected_issues = (
        "Issues(\n"
        " - Issue(type='MissingRequiredValues', table='drug_exposure', "
        "column='drug_concept_id', total=10)\n"
        " - Issue(type='MissingRequiredTable', table='observation_period', "
        "message='Required table contains no rows.')\n)"
    )
    assert messages == [
        (
            "bold_red",
            "WARNING: Unvalidated tables or issues detected in "
            "drug_exposure, observation_period:",
        ),
        ("red", expected_issues),
    ]


@pytest.mark.parametrize(
    ("code", "display_type"),
    [
        ("required_table", "MissingRequiredTable"),
        ("columns", "ColumnSchemaMismatch"),
        ("dtype", "TypeMismatch"),
        ("required", "MissingRequiredValues"),
        ("range", "IntegerOutOfRange"),
        ("length", "TextTooLong"),
        ("date_only", "InconsistentDate"),
        ("foreign_key", "ForeignKeyMismatch"),
        ("primary_key", "PrimaryKeyCollision"),
        ("crosswalk", "CrosswalkMismatch"),
        ("lineage_duplicate", "LineageDuplicate"),
        ("lineage_target", "InvalidLineageTarget"),
        ("lineage_source_conflict", "LineageSourceConflict"),
        ("lineage_source", "InvalidLineageSource"),
        ("vocabulary", "VocabularyMismatch"),
    ],
)
def test_output_issue_types_are_displayed_in_pascal_case(
    monkeypatch, code, display_type
):
    _, messages = _record_progress(monkeypatch)
    issue = OutputIssue(code, "person", None, (), "Example output issue.")

    assert transformation_module._report_transformation_issues(Issues(), (issue,))
    assert messages[-1][1] == (
        "Issues(\n"
        f" - Issue(type='{display_type}', table='person', "
        "message='Example output issue.')\n)"
    )


def test_unmapped_output_issue_display_type_raises_guided_omop_error():
    issue = OutputIssue("unregistered", "person", None, (), "Example output issue.")

    with pytest.raises(OMOPError, match="add a PascalCase label") as raised:
        _ = issue.display_type

    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_table_progress_closes_and_ticks_failed_transformation(
    monkeypatch, validated_synthetic_dataset
):
    progress_records, _ = _record_progress(monkeypatch)
    builder = Builder(validated_synthetic_dataset)

    @transformation_module._with_table_progress("person", total_steps=1)
    def fail_build(builder):
        builder.person.year_of_birth.copy_from("demographics.missing")

    with pytest.raises(TransformationInstructionError):
        fail_build(
            builder,
            feedback=True,
            max_table_name_length=transformation_module.MAX_TABLE_NAME_LENGTH,
        )

    assert progress_records[0]["completed"] == 1
    assert progress_records[0]["finish"]["good"] is False
    assert progress_records[0]["finish"]["complete"] is False
    assert progress_records[0]["closed"]
    assert builder._progress is None


def test_transform_to_omop_does_not_accept_a_vocabulary_resolver():
    import inspect

    from connectd.dataset import Dataset

    assert "vocabulary" not in inspect.signature(Dataset.transform_to_omop).parameters
    assert not hasattr(Dataset, "translate_to_omop")
