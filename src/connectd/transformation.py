from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from functools import wraps
from typing import TYPE_CHECKING

from valediction.support import (
    calculate_runtime,
    print_bold_green,
    print_bold_red,
    print_red,
)
from valediction.validation.issues import Issues

from connectd.config import PATH_MAPPINGS
from connectd.omop.builder import Builder
from connectd.omop.results import OutputIssue
from connectd.progress import Progress

if TYPE_CHECKING:
    from connectd.dataset import Dataset

TABLE_NAMES = (
    "location",
    "care_site",
    "person",
    "visit_occurrence",
    "condition_occurrence",
    "observation",
    "measurement",
    "drug_exposure",
    "death",
)
TABLE_COUNT = len(TABLE_NAMES)
MAX_TABLE_NAME_LENGTH = max(map(len, TABLE_NAMES))
MAX_BUILD_LABEL_LENGTH = max(len(f"Building {name}: ") for name in TABLE_NAMES)
FINALISING_LABEL = "Finalising:" + " " * (MAX_BUILD_LABEL_LENGTH - len("Finalising:"))

# TODO:
# [ ] Build OBSERVATION_PERIOD
# [ ] Build CDM_SOURCE
# [ ] Finish vocabularies and activate mappings
# [ ] Wire in accepted vocabularies when accepted non-standard vs enforcing standards


def _with_table_progress(table_name: str, *, total_steps: int):
    def decorate(function: Callable[[Builder], None]) -> Callable[..., None]:
        @wraps(function)
        def wrapped(
            builder: Builder,
            *,
            feedback: bool,
            max_table_name_length: int,
        ) -> None:
            name_padding = " " * (max_table_name_length - len(table_name))
            progress = Progress(
                desc=f"Building {table_name}: {name_padding}",
                est_total=total_steps,
                unit="transformation",
                starting_step=f"Preparing '{table_name}'",
                enabled=feedback,
            )
            previous_progress = builder._progress
            builder._progress = progress
            try:
                function(builder)
                issues = builder[table_name].issues
            except BaseException:
                runtime = calculate_runtime(start=progress.full_start).message
                progress.finish(
                    postfix=f"Building interrupted ({runtime})",
                    good=False,
                    complete=False,
                )
                raise
            else:
                runtime = calculate_runtime(start=progress.full_start).message
                progress.finish(
                    postfix=(
                        f"Completed with issues ({runtime})"
                        if issues
                        else f"Completed ({runtime})"
                    ),
                    good=not issues,
                )
            finally:
                builder._progress = previous_progress
                progress.close()

        return wrapped

    return decorate


@_with_table_progress("location", total_steps=2)
def _build_location(builder: Builder) -> None:
    ### Build Location
    builder.location.restart()
    builder.location.zip.copy_from(source_columns="demographics.lsoa", unique_only=True)
    builder.location.location_id.save_decode(source_keys="demographics.lsoa")
    _ = builder.location.data


@_with_table_progress("care_site", total_steps=3)
def _build_care_site(builder: Builder) -> None:
    ### Build Care Site
    builder.care_site.restart()
    builder.care_site.care_site_name.copy_from("demographics.sde", unique_only=True)
    builder.care_site.care_site_source_value.copy_from("demographics.sde")
    builder.care_site.care_site_id.save_decode(source_keys="demographics.sde")
    _ = builder.care_site.data


@_with_table_progress("person", total_steps=17)
def _build_person(builder: Builder) -> None:
    ### Build Person
    builder.person.restart()
    builder.person.person_source_value.copy_from("demographics.patient_id")
    builder.person.person_id.save_decode(source_keys="demographics.patient_id")

    builder.person.location_id.decode_from(
        "demographics.lsoa", table="location", allow_nulls=True
    )
    builder.person.care_site_id.decode_from("demographics.sde", table="care_site")

    builder.person.year_of_birth.copy_from("demographics.year_of_birth")
    builder.person.month_of_birth.copy_from("demographics.month_of_birth")
    builder.person.day_of_birth.copy_from("demographics.day_of_birth")
    builder.person.birth_datetime.construct_datetime_from(
        year_column="demographics.year_of_birth",
        month_column="demographics.month_of_birth",
        day_column="demographics.day_of_birth",
        month_fallback=1,
        day_fallback=1,
    )

    builder.person.gender_source_value.copy_from(source_columns="demographics.gender")
    builder.person.gender_concept_id.map_from(
        "demographics.gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )
    builder.person.gender_source_concept_id.fill_with(value=0)

    builder.person.race_source_value.copy_from(source_columns="demographics.ethnicity")
    builder.person.race_concept_id.map_from(
        "demographics.ethnicity",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies="nhs",
        target_vocabularies="race",
        target_column="concept_id",
    )
    builder.person.race_source_concept_id.map_from(
        "demographics.ethnicity",
        vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
        source_vocabularies="nhs",
        target_vocabularies="nhs",
        target_column="concept_id",
    )

    builder.person.ethnicity_concept_id.fill_with(value=0)
    builder.person.ethnicity_source_value.copy_from(
        source_columns="demographics.ethnicity"
    )
    builder.person.ethnicity_source_concept_id.fill_with(value=0)
    _ = builder.person.data


@_with_table_progress("visit_occurrence", total_steps=32)
def _build_visit_occurrence(builder: Builder) -> None:
    ### Build Visit Occurrence

    # Inpatient
    builder.visit_occurrence.restart()
    builder.visit_occurrence.person_id.decode_from(
        "inpatient_spells.patient_id", table="person"
    )
    builder.visit_occurrence.visit_concept_id.fill_with(
        9201, where_source_table="inpatient_spells"
    )
    builder.visit_occurrence.visit_start_date.copy_from(
        "inpatient_spells.date_of_admission", strip_time=True
    )
    builder.visit_occurrence.visit_start_datetime.copy_from(
        "inpatient_spells.date_of_admission"
    )
    builder.visit_occurrence.visit_end_date.copy_from(
        "inpatient_spells.date_of_discharge", strip_time=True
    )
    builder.visit_occurrence.visit_end_datetime.copy_from(
        "inpatient_spells.date_of_discharge"
    )
    builder.visit_occurrence.care_site_id.decode_from(
        "inpatient_spells.sde", table="care_site"
    )
    builder.visit_occurrence.visit_source_value.fill_with(
        "IP", where_source_table="inpatient_spells"
    )
    builder.visit_occurrence.admitted_from_concept_id.map_from(
        "inpatient_spells.admission_source",
        vocabulary_maps=PATH_MAPPINGS / "ADMISSION_SOURCE.csv",
        source_vocabularies="nhs",
        target_vocabularies="admitted_from",
    )
    builder.visit_occurrence.admitted_from_source_value.copy_from(
        "inpatient_spells.admission_source"
    )
    # builder.visit_occurrence.discharged_to_concept_id # mapping work in progress
    builder.visit_occurrence.discharged_to_source_value.copy_from(
        "inpatient_spells.discharge_destination"
    )

    # ED
    builder.visit_occurrence.person_id.decode_from(
        "ed_visits.patient_id", table="person"
    )
    builder.visit_occurrence.visit_concept_id.fill_with(
        9203, where_source_table="ed_visits"
    )
    builder.visit_occurrence.visit_source_value.fill_with(
        "ER", where_source_table="ed_visits"
    )
    builder.visit_occurrence.visit_start_date.copy_from(
        "ed_visits.arrival_datetime", strip_time=True
    )
    builder.visit_occurrence.visit_start_datetime.copy_from(
        "ed_visits.arrival_datetime"
    )
    builder.visit_occurrence.visit_end_date.copy_from(
        "ed_visits.departure_datetime", strip_time=True
    )
    builder.visit_occurrence.visit_end_datetime.copy_from(
        "ed_visits.departure_datetime"
    )
    # builder.visit_occurrence.visit_type_concept_id # mapping work in progress
    builder.visit_occurrence.care_site_id.decode_from(
        "ed_visits.sde", table="care_site"
    )
    builder.visit_occurrence.discharged_to_source_value.copy_from(
        "ed_visits.discharge_destination"
    )
    # builder.visit_occurrence.discharged_to_concept_id # mapping work in progress

    # Appointments - include all appointments; attendance is not supplied
    builder.visit_occurrence.person_id.decode_from(
        "appointments.patient_id", table="person"
    )
    builder.visit_occurrence.visit_concept_id.fill_with(
        9202, where_source_table="appointments"
    )
    builder.visit_occurrence.visit_start_date.copy_from(
        "appointments.appointment_datetime", strip_time=True
    )
    builder.visit_occurrence.visit_start_datetime.copy_from(
        "appointments.appointment_datetime"
    )
    builder.visit_occurrence.visit_end_date.copy_from(
        "appointments.appointment_datetime", strip_time=True
    )
    builder.visit_occurrence.visit_end_datetime.copy_from(
        "appointments.appointment_datetime"
    )
    # builder.visit_occurrence.visit_type_concept_id # mapping work in progress
    builder.visit_occurrence.care_site_id.decode_from(
        "appointments.sde", table="care_site"
    )
    builder.visit_occurrence.visit_source_value.fill_with(
        "AP", where_source_table="appointments"
    )

    # All
    builder.visit_occurrence.visit_type_concept_id.fill_with(32817)

    builder.visit_occurrence.visit_occurrence_id.save_decode(
        source_keys="inpatient_spells.spell_id"
    )
    builder.visit_occurrence.visit_occurrence_id.save_decode(
        source_keys="ed_visits.ed_visit_id"
    )
    builder.visit_occurrence.visit_occurrence_id.save_decode(
        source_keys="appointments.appointment_id"
    )

    _ = builder.visit_occurrence.data


@_with_table_progress("condition_occurrence", total_steps=9)
def _build_condition(builder: Builder) -> None:
    ### Build Condition
    builder.condition_occurrence.restart()
    builder.condition_occurrence.condition_concept_id.map_from(
        "diagnoses.diagnosis_code",
        vocabulary_maps=[
            PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
            PATH_MAPPINGS / "DIAGNOSIS_ICD10CM_SNOMED.csv",
        ],
        source_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
        target_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
        target_column="concept_id",
        where_mapping="domain_id = 'Condition'",
    )
    builder.condition_occurrence.person_id.decode_from(
        "diagnoses.patient_id", table="person"
    )
    builder.condition_occurrence.condition_start_date.copy_from(
        source_columns="diagnoses.date_of_diagnosis", strip_time=True
    )
    builder.condition_occurrence.condition_start_datetime.copy_from(
        source_columns="diagnoses.date_of_diagnosis"
    )
    builder.condition_occurrence.condition_type_concept_id.map_from(
        "diagnoses.diagnosis_provenance",
        vocabulary_maps=PATH_MAPPINGS / "DIAGNOSIS_PROVENANCE.csv",
        source_vocabularies=["diagnosis_provenance"],
        target_vocabularies=["condition_type"],
        target_column="concept_id",
    )
    builder.condition_occurrence.condition_source_value.copy_from(
        source_columns="diagnoses.diagnosis_code"
    )
    builder.condition_occurrence.condition_source_concept_id.map_from(
        "diagnoses.diagnosis_code",
        vocabulary_maps=PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
        source_vocabularies=["ICD10", "SNOMED"],
        target_vocabularies=["ICD10", "SNOMED"],
        target_column="concept_id",
        where_mapping="domain_id = 'Condition'",
    )
    builder.condition_occurrence.condition_status_source_value.copy_from(
        source_columns="diagnoses.diagnosis_provenance"
    )
    builder.condition_occurrence.visit_occurrence_id.decode_from(
        "diagnoses.encounter_id", table="visit_occurrence"
    )

    _ = builder.condition_occurrence.data


@_with_table_progress("observation", total_steps=6)
def _build_observation(builder: Builder) -> None:
    ### Build Observation
    builder.observation.restart()
    # Select Observation-domain diagnoses before establishing the remaining columns
    builder.observation.observation_concept_id.map_from(
        "diagnoses.diagnosis_code",
        vocabulary_maps=PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
        source_vocabularies=["ICD10", "SNOMED"],
        target_vocabularies=["ICD10", "SNOMED"],
        target_column="concept_id",
        where_mapping="domain_id = 'Observation'",
    )
    builder.observation.person_id.decode_from("diagnoses.patient_id", table="person")
    builder.observation.observation_date.copy_from(
        source_columns="diagnoses.date_of_diagnosis", strip_time=True
    )
    builder.observation.observation_datetime.copy_from(
        source_columns="diagnoses.date_of_diagnosis"
    )
    # builder.observation.observation_type_concept_id # mapping work in progress
    # builder.observation.visit_occurrence_id # encounter crosswalk mapping work in progress
    builder.observation.observation_source_value.copy_from(
        source_columns="diagnoses.diagnosis_code"
    )
    builder.observation.observation_source_concept_id.map_from(
        "diagnoses.diagnosis_code",
        vocabulary_maps=PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
        source_vocabularies=["ICD10", "SNOMED"],
        target_vocabularies=["ICD10", "SNOMED"],
        target_column="concept_id",
        where_mapping="domain_id = 'Observation'",
    )
    # Diagnoses do not supply a separate observation result value, qualifier or unit
    _ = builder.observation.data


@_with_table_progress("measurement", total_steps=9)
def _build_measurement(builder: Builder) -> None:
    ### Build Measurement
    builder.measurement.restart()
    builder.measurement.person_id.decode_from("lab_tests.patient_id", table="person")
    # builder.measurement.measurement_concept_id # LOINC/test-code mapping work in progress
    builder.measurement.measurement_date.copy_from(
        source_columns="lab_tests.date_of_sample", strip_time=True
    )
    builder.measurement.measurement_datetime.copy_from(
        source_columns="lab_tests.date_of_sample"
    )
    # builder.measurement.measurement_type_concept_id # mapping work in progress
    # builder.measurement.operator_concept_id # operator mapping work in progress
    builder.measurement.value_as_number.copy_from(
        source_columns="lab_tests.result_numeric"
    )
    # builder.measurement.value_as_concept_id # result-class mapping work in progress
    # builder.measurement.unit_concept_id # unit mapping work in progress
    builder.measurement.range_low.copy_from(source_columns="lab_tests.range_lower")
    builder.measurement.range_high.copy_from(source_columns="lab_tests.range_upper")
    builder.measurement.measurement_source_value.copy_from(
        source_columns="lab_tests.test_code_raw"
    )
    # builder.measurement.measurement_source_concept_id # source LOINC/test-code mapping work in progress
    builder.measurement.unit_source_value.copy_from(source_columns="lab_tests.unit_raw")
    # builder.measurement.unit_source_concept_id # source unit mapping work in progress
    builder.measurement.value_source_value.copy_from(
        source_columns="lab_tests.result_raw"
    )
    # builder.measurement.value_as_source_concept_id # source result mapping work in progress
    # No explicit lab encounter link is supplied; result-release time is not sample time
    _ = builder.measurement.data


@_with_table_progress("drug_exposure", total_steps=8)
def _build_drug_exposure(builder: Builder) -> None:
    ### Build Drug Exposure
    builder.drug_exposure.restart()
    builder.drug_exposure.person_id.decode_from(
        "prescriptions.patient_id", table="person"
    )
    # builder.drug_exposure.drug_concept_id # BNF/dm+d/SNOMED drug mapping work in progress
    builder.drug_exposure.drug_exposure_start_date.copy_from(
        source_columns="prescriptions.medication_start_date", strip_time=True
    )
    builder.drug_exposure.drug_exposure_end_date.copy_from(
        source_columns="prescriptions.medication_end_date", strip_time=True
    )
    builder.drug_exposure.verbatim_end_date.copy_from(
        source_columns="prescriptions.medication_end_date", strip_time=True
    )
    # Missing start/end dates remain null; issue-date fallback and duration-derived end dates need an explicit policy
    # Drug exposure times are not supplied; do not infer administration from prescriptions
    # builder.drug_exposure.drug_type_concept_id # prescription-type mapping work in progress
    builder.drug_exposure.quantity.copy_from(source_columns="prescriptions.quantity")
    builder.drug_exposure.days_supply.copy_from(
        source_columns="prescriptions.duration_in_days"
    )
    builder.drug_exposure.sig.copy_from(source_columns="prescriptions.dosage")
    builder.drug_exposure.drug_source_value.copy_from(
        source_columns="prescriptions.medication_code"
    )
    # builder.drug_exposure.drug_source_concept_id # source medication mapping work in progress
    # Repeat-prescription flags are not refill counts; quantity units are not necessarily dose units
    # No structured route or explicit encounter link is supplied
    _ = builder.drug_exposure.data


@_with_table_progress("death", total_steps=2)
def _build_death(builder: Builder) -> None:
    ### Build Death
    # Internal row identity is separate from the decoded PERSON foreign key
    builder.death.restart()
    builder.death.person_id.decode_from(
        "demographics.patient_id",
        table="person",
        where_source="year_of_death IS NOT NULL",
    )
    builder.death.death_date.construct_datetime_from(
        year_column="demographics.year_of_death",
        month_column="demographics.month_of_death",
        day_column="demographics.day_of_death",
        month_fallback=1,
        day_fallback=1,
    )
    # First-of-month/year fallbacks are the chosen policy for recorded partial death dates
    # builder.death.death_type_concept_id # mapping work in progress
    # Death time and cause are not supplied; do not infer them
    _ = builder.death.data


def _report_transformation_issues(
    issues: Issues, output_issues: tuple[OutputIssue, ...]
) -> bool:
    represented = {
        (
            issue.table,
            issue.column,
            tuple(
                row for span in issue.ranges for row in range(span.start, span.end + 1)
            ),
        )
        for issue in issues
    }
    data_issue_codes = {
        "required",
        "dtype",
        "range",
        "length",
        "date_only",
        "vocabulary",
    }
    additional_output_issues = tuple(
        issue
        for issue in output_issues
        if not (
            issue.code in data_issue_codes
            and (issue.table, issue.column, issue.rows) in represented
        )
    )
    tables_with_issues = sorted(
        {issue.table for issue in issues}
        | {issue.table for issue in additional_output_issues}
    )
    if tables_with_issues:
        print_bold_red(
            "WARNING: Unvalidated tables or issues detected in "
            f"{', '.join(tables_with_issues)}:"
        )
        formatted = [
            " - "
            + repr(issue).replace(
                "type='RequiredColumnNull'",
                "type='MissingRequiredValues'",
                1,
            )
            for issue in issues
        ]
        for issue in additional_output_issues:
            fields = [f"type={issue.display_type!r}", f"table={issue.table!r}"]
            if issue.column is not None:
                fields.append(f"column={issue.column!r}")
            if issue.rows:
                fields.append(f"total={len(issue.rows)}")
            fields.append(f"message={issue.message!r}")
            formatted.append(f" - Issue({', '.join(fields)})")
        print_red("Issues(\n" + "\n".join(formatted) + "\n)")

    return bool(issues or output_issues)


def transform_to_omop(
    dataset: Dataset,
    *,
    chunk_size: int = 10_000_000,
    enforce_standard_vocabularies: bool = False,
    feedback: bool = True,
) -> tuple[Builder, bool]:
    transformation_start = datetime.now()
    print(f"Building {TABLE_COUNT} OMOP tables")
    builder = Builder(
        dataset,
        chunk_size=chunk_size,
        enforce_standard_vocabularies=enforce_standard_vocabularies,
    )
    for build_table in (
        _build_location,
        _build_care_site,
        _build_person,
        _build_visit_occurrence,
        _build_condition,
        _build_observation,
        _build_measurement,
        _build_drug_exposure,
        _build_death,
    ):
        build_table(
            builder,
            feedback=feedback,
            max_table_name_length=MAX_TABLE_NAME_LENGTH,
        )

    if feedback:
        print()
    finalisation_issues = builder.finalise(
        feedback=feedback,
        progress_description=FINALISING_LABEL,
    )
    if feedback:
        print()
    found_issues = _report_transformation_issues(builder.issues, finalisation_issues)

    if feedback:
        runtime = calculate_runtime(start=transformation_start).message
        message = (
            f"OMOP Transformation Completed with Issues ({runtime})"
            if found_issues
            else f"OMOP Transformation Completed ({runtime})"
        )
        printer = print_bold_red if found_issues else print_bold_green
        printer(message)
        print()

    return builder, not found_issues
