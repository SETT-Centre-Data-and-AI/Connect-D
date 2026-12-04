import shutil
from pathlib import Path
from typing import Any  # noqa

import pandas as pd
import pytest
from support import create_synthetic_dataset
from valediction.dictionary.importing import import_dictionary

from connectd.config import PATH_CURRENT_DICTIONARY, PATH_SYNTHETIC, VOCABULARY_MAP
from connectd.dataset import Dataset
from connectd.vocabulary import read_vocabulary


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


@pytest.mark.parametrize("import_data", [False, True], ids=["path", "imported"])
def test_synthetic_baseline_passes_current_validation(import_data: bool) -> None:
    dataset = create_synthetic_dataset(import_data=import_data)

    assert dataset.validate(chunk_size=3, feedback=False)


def test_synthetic_baseline_has_twenty_fabricated_patients() -> None:
    demographics = pd.read_csv(PATH_SYNTHETIC / "demographics.csv")

    assert len(demographics) == 20
    assert demographics["PATIENT_ID"].nunique() == 20
    assert demographics["PATIENT_ID"].str.fullmatch(r"[0-9a-f]{32}").all()


def test_synthetic_locations_include_non_adjacent_shared_lsoas() -> None:
    demographics = pd.read_csv(PATH_SYNTHETIC / "demographics.csv")

    assert demographics["LSOA"].nunique() == 15
    assert (
        demographics["LSOA"].iloc[10:15].tolist()
        == demographics["LSOA"].iloc[:5].tolist()
    )
    assert demographics.groupby("LSOA")["IMD"].nunique().eq(1).all()


def test_synthetic_patient_ids_fit_v1_dictionary_and_omop_source_value() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)
    demographics = pd.read_csv(PATH_SYNTHETIC / "demographics.csv", dtype="string")
    patients = set(
        demographics[["SDE", "PATIENT_ID"]].itertuples(index=False, name=None)
    )
    for table in dictionary:
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv", dtype="string")
        assert frame["PATIENT_ID"].str.fullmatch(r"[0-9a-f]{32}").all(), table.name
        assert frame["SDE"].str.len().le(3).all(), table.name
        assert set(
            frame[["SDE", "PATIENT_ID"]].itertuples(index=False, name=None)
        ).issubset(patients), table.name
    source_values = demographics["SDE"] + "-" + demographics["PATIENT_ID"]
    assert source_values.is_unique
    assert source_values.str.len().eq(36).all()
    assert source_values.str.len().le(50).all()


def test_synthetic_sha256_identifiers_are_32_character_hex() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)

    for table in dictionary:
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv", dtype="string")
        for column in table:
            if "sha256" not in column.description.casefold():
                continue
            values = frame[column.name.upper()]
            assert values.str.fullmatch(r"[0-9a-f]{32}").fillna(False).all(), (
                table.name,
                column.name,
            )


def test_synthetic_diagnoses_and_ed_dates_match_linked_spells() -> None:
    spells = pd.read_csv(PATH_SYNTHETIC / "inpatient_spells.csv", dtype="string")
    diagnoses = pd.read_csv(PATH_SYNTHETIC / "diagnoses.csv", dtype="string")
    assert diagnoses["ENCOUNTER_TYPE"].eq("IS").all()
    linked = diagnoses.merge(
        spells,
        left_on=["SDE", "PATIENT_ID", "ENCOUNTER_ID"],
        right_on=["SDE", "PATIENT_ID", "SPELL_ID"],
        validate="many_to_one",
    )
    assert len(linked) == len(diagnoses)
    diagnosis_dates = pd.to_datetime(linked["DATE_OF_DIAGNOSIS"])
    assert diagnosis_dates.ge(pd.to_datetime(linked["DATE_OF_ADMISSION"])).all()
    assert diagnosis_dates.le(pd.to_datetime(linked["DATE_OF_DISCHARGE"])).all()

    initial = pd.read_csv(PATH_SYNTHETIC / "dementia_diagnoses.csv", dtype="string")
    linked_initial = diagnoses.merge(
        initial[["SDE", "PATIENT_ID", "DATE_OF_INITIAL_DIAGNOSIS"]],
        on=["SDE", "PATIENT_ID"],
        validate="many_to_one",
    )
    assert len(linked_initial) == len(diagnoses)
    assert (
        pd.to_datetime(linked_initial["DATE_OF_INITIAL_DIAGNOSIS"])
        .le(pd.to_datetime(linked_initial["DATE_OF_DIAGNOSIS"]))
        .all()
    )

    ed = pd.read_csv(PATH_SYNTHETIC / "ed_visits.csv", dtype="string")
    linked_ed = ed.merge(
        spells,
        left_on=["SDE", "PATIENT_ID", "ADMISSION_SPELL_ID"],
        right_on=["SDE", "PATIENT_ID", "SPELL_ID"],
        validate="many_to_one",
    )
    assert len(linked_ed) == len(ed)
    assert (
        pd.to_datetime(linked_ed["ARRIVAL_DATETIME"])
        .lt(pd.to_datetime(linked_ed["DEPARTURE_DATETIME"]))
        .all()
    )
    assert (
        pd.to_datetime(linked_ed["DEPARTURE_DATETIME"])
        .eq(pd.to_datetime(linked_ed["DATE_OF_ADMISSION"]))
        .all()
    )
    assert (
        pd.to_datetime(spells["DATE_OF_ADMISSION"])
        .lt(pd.to_datetime(spells["DATE_OF_DISCHARGE"]))
        .all()
    )


def test_synthetic_tables_match_dictionary_headers() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)

    for table in dictionary:
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv")
        expected = {column.name.upper() for column in table}
        assert set(frame.columns) == expected


def test_imported_metadata_is_none_or_a_list() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)

    for table in dictionary:
        for column in table:
            assert column.vocabulary is None or isinstance(column.vocabulary, list)
            assert column.foreign_key is None or isinstance(column.foreign_key, list)

    assert any(
        len(column.foreign_key) > 1
        for table in dictionary
        for column in table
        if column.foreign_key
    )


def test_synthetic_vocabulary_values_are_complete_and_mapped() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)
    vocabularies = {
        name: set(read_vocabulary(resource, codes_only=True)["concept_code"])
        for name, resource in VOCABULARY_MAP.items()
    }

    for table in dictionary:
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv", dtype="string")
        for column in table:
            names = column.vocabulary or []
            if not names or column.enumerations:
                continue

            values = frame[column.name.upper()]
            valid_codes = set().union(*(vocabularies[name] for name in names))
            optional_values = pd.Series(False, index=frame.index)
            if table.name == "lab_tests" and column.name == "unit":
                optional_values = frame["TEST_CODE"].isin({"HIVAB", "SYPHAB"})
            assert (
                values[~optional_values].notna().all()
            ), f"Missing {table.name}.{column.name} values"
            assert set(values.dropna()).issubset(
                valid_codes
            ), f"Unmapped {table.name}.{column.name} values"


def test_synthetic_code_selectors_match_their_vocabularies() -> None:
    icd_codes = set(
        read_vocabulary(VOCABULARY_MAP["ICD10"], codes_only=True)["concept_code"]
    )
    assert all("." not in code for code in icd_codes)
    snomed_codes = set(
        read_vocabulary(VOCABULARY_MAP["SNOMED"], codes_only=True)["concept_code"]
    )
    for table_name, selector_column, code_column in (
        ("dementia_diagnoses", "DIAGNOSIS_VOCABULARY", "DIAGNOSIS_CODE"),
        ("diagnoses", "DIAGNOSIS_VOCABULARY", "DIAGNOSIS_CODE"),
    ):
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table_name}.csv", dtype="string")
        for selector, code in zip(
            frame[selector_column], frame[code_column], strict=True
        ):
            valid_codes = icd_codes if selector == "I" else snomed_codes
            assert code in valid_codes, f"Invalid {table_name} code for {selector}"
            if selector == "I":
                assert "." not in code
                assert len(code) > 3, f"ICD category heading used in {table_name}"

        if table_name == "diagnoses":
            assert set(frame[selector_column]) == {"I", "S"}

    bnf = read_vocabulary(VOCABULARY_MAP["BNF"]).set_index("concept_code")
    dmd = read_vocabulary(VOCABULARY_MAP["dm+d"]).set_index("concept_code")
    prescriptions = pd.read_csv(PATH_SYNTHETIC / "prescriptions.csv", dtype="string")
    for row in prescriptions.itertuples(index=False):
        if row.MEDICATION_VOCABULARY == "B":
            code = bnf.loc[row.MEDICATION_CODE]
            expected_level = {
                "chemical_substance": "I",
                "product": "P",
                "presentation": "P",
            }[code["code_level"]]
        else:
            code = dmd.loc[row.MEDICATION_CODE]
            assert code["domain_id"] == "Drug"
            expected_level = "I" if code["concept_class_id"] == "Ingredient" else "P"

        assert row.MEDICATION_LEVEL == expected_level


def test_synthetic_lab_results_match_test_units_and_reference_ranges() -> None:
    expected_profiles = {
        "ALB": ("1751-7", "g/L", 35, 50),
        "HB": ("718-7", "g/L", 120, 170),
        "CRP": ("1988-5", "mg/L", 0, 5),
        "TSH": ("3016-3", "10*-3.[iU]/L", 0.4, 4.0),
        "B12": ("2132-9", "pg/mL", 180, 900),
    }
    qualitative_profiles = {
        "HIVAB": ("95523-7", "Detected", "POS"),
        "SYPHAB": ("47236-5", "Not detected", "NEG"),
    }
    labs = pd.read_csv(PATH_SYNTHETIC / "lab_tests.csv")

    for row in labs.itertuples(index=False):
        if row.TEST_CODE in qualitative_profiles:
            loinc, raw_result, result_class = qualitative_profiles[row.TEST_CODE]
            assert row.TEST_CODE_LOINC == loinc
            assert row.RESULT_RAW == raw_result
            assert row.RESULT_CLASS == result_class
            assert pd.isna(row.RESULT_NUMERIC)
            assert pd.isna(row.OPERATOR)
            assert pd.isna(row.UNIT)
            assert pd.isna(row.RANGE_LOWER)
            assert pd.isna(row.RANGE_UPPER)
            continue

        if row.TEST_CODE == "EGFR":
            assert row.TEST_CODE_LOINC == "77147-7"
            assert row.RESULT_RAW == "> 90"
            assert row.RESULT_NUMERIC == 90
            assert row.OPERATOR == ">"
            assert pd.isna(row.RANGE_LOWER)
            assert pd.isna(row.RANGE_UPPER)
            continue

        loinc, unit, lower, upper = expected_profiles[row.TEST_CODE]
        assert row.TEST_CODE_LOINC == loinc
        assert row.UNIT == unit
        assert row.RESULT_NUMERIC == float(row.RESULT_RAW)
        assert row.RANGE_LOWER == lower
        assert row.RANGE_UPPER == upper
        assert pd.isna(row.RESULT_CLASS)
        assert pd.isna(row.OPERATOR)


def test_synthetic_deaths_follow_all_patient_events_and_lsoas_are_valid() -> None:
    demographics = pd.read_csv(PATH_SYNTHETIC / "demographics.csv", dtype="string")
    lsoas = demographics["LSOA"].dropna()
    assert lsoas.str.fullmatch(r"E\d{8}").sum() >= 2
    assert lsoas[lsoas.str.fullmatch(r"E\d{8}")].nunique() >= 2

    deceased = demographics.dropna(subset=["YEAR_OF_DEATH"])
    death_dates = pd.to_datetime(
        deceased["YEAR_OF_DEATH"]
        + "-"
        + deceased["MONTH_OF_DEATH"].str.zfill(2)
        + "-"
        + deceased["DAY_OF_DEATH"].str.zfill(2)
    ).dt.normalize()
    death_by_patient = dict(zip(deceased["PATIENT_ID"], death_dates, strict=True))
    event_dates = {
        "appointments": "APPOINTMENT_DATETIME",
        "ed_visits": "DEPARTURE_DATETIME",
        "inpatient_spells": "DATE_OF_DISCHARGE",
        "prescriptions": "MEDICATION_END_DATE",
    }

    for table_name, date_column in event_dates.items():
        events = pd.read_csv(PATH_SYNTHETIC / f"{table_name}.csv", dtype="string")
        events[date_column] = pd.to_datetime(events[date_column]).dt.normalize()
        events = events[events["PATIENT_ID"].isin(death_by_patient)]
        for patient_id, event_date in (
            events.groupby("PATIENT_ID")[date_column].max().items()
        ):
            assert event_date <= death_by_patient[patient_id]


def test_synthetic_foreign_keys_are_consistent() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)
    frames = {
        table.name: pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv", dtype="string")
        for table in dictionary
    }

    for source_table in dictionary:
        groups: dict[tuple[str, ...], dict[str, list[tuple[str, str]]]] = {}
        for column in source_table:
            if not column.foreign_key:
                continue
            candidates: dict[str, list[tuple[str, str]]] = {}
            for reference in column.foreign_key or []:
                target_table, target_column = reference.split(".", maxsplit=1)
                candidates.setdefault(target_table, []).append(
                    (column.name, target_column)
                )
            candidate_key = tuple(sorted(table.casefold() for table in candidates))
            group = groups.setdefault(candidate_key, {})
            for target_table, pairs in candidates.items():
                group.setdefault(target_table, []).extend(pairs)

        source_frame = frames[source_table.name]
        for candidate_groups in groups.values():
            source_columns = list(
                dict.fromkeys(
                    source.upper()
                    for pairs in candidate_groups.values()
                    for source, _ in pairs
                )
            )
            candidate_keys = []
            for target_table, pairs in candidate_groups.items():
                target_frame = frames[target_table]
                target_columns = [target.upper() for _, target in pairs]
                candidate_keys.append(
                    set(target_frame[target_columns].itertuples(index=False, name=None))
                )
            source_keys = source_frame[source_columns].itertuples(
                index=False,
                name=None,
            )
            assert all(
                all(pd.isna(value) for value in key)
                or (
                    not any(pd.isna(value) for value in key)
                    and any(key in target_keys for target_keys in candidate_keys)
                )
                for key in source_keys
            ), f"Invalid synthetic FK group: {source_table.name} -> {candidate_groups}"


def test_synthetic_primary_keys_are_unique() -> None:
    dictionary = import_dictionary(PATH_CURRENT_DICTIONARY)

    for table in dictionary:
        key_columns = sorted(
            (column for column in table if column.primary_key),
            key=lambda column: column.primary_key,
        )
        frame = pd.read_csv(PATH_SYNTHETIC / f"{table.name}.csv")
        primary_key = [column.name.upper() for column in key_columns]

        assert not frame.duplicated(primary_key).any(), table.name


def test_mutation_tests_can_change_temporary_copy_only(tmp_path: Path) -> None:
    temporary_data = tmp_path / "synthetic-invalid"
    shutil.copytree(PATH_SYNTHETIC, temporary_data)
    demographics_path = temporary_data / "demographics.csv"
    demographics = pd.read_csv(demographics_path)
    demographics.loc[0, "SDE"] = "INVALID"
    demographics.to_csv(demographics_path, index=False)

    invalid_dataset = Dataset.create_from(temporary_data)
    baseline_dataset = create_synthetic_dataset()

    assert not invalid_dataset.validate(feedback=False)
    assert baseline_dataset.validate(feedback=False)


# Run
if __name__ == "__main__":
    pytest.main([__file__])
