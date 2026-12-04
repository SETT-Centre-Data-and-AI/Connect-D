import csv
import json
from dataclasses import replace
from zipfile import ZipFile

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk
from valediction.validation.issues import IssueType

from connectd import config
from connectd.config import PATH_MAPPINGS, PATH_SYNTHETIC
from connectd.dataset import Dataset
from connectd.exceptions import (
    DatasetNotValidatedError,
    VocabularyDomainError,
    VocabularyIntegrityError,
    VocabularySelectionError,
    VocabularyStandardError,
)
from connectd.issues import ConnectDIssueType
from connectd.omop import Builder, integrity
from connectd.omop.terminology import VocabularyResolver
from connectd.vocabulary import CONCEPT_FIELDS, standardise_vocabulary


def _write(path, headers):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerow(headers)


def _single_vocabulary(path, updates=None):
    rows = []
    for code, identifier in (("001-0", "1001"), ("0", "0"), ("missing-id", "")):
        row = dict.fromkeys(CONCEPT_FIELDS, "")
        row.update(
            concept_code=code,
            concept_name=f"Fixture measurement {code}",
            concept_id=identifier,
        )
        if identifier == "1001":
            row.update(
                vocabulary_id="LOINC",
                domain_id="Measurement",
                standard_concept="S",
                valid_start_date="20000101",
                valid_end_date="20991231",
            )
            row.update(updates or {})
        rows.append(row)
    standardise_vocabulary(pd.DataFrame(rows)).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def dataset():
    source = Dataset.create_from(
        {
            "demographics": pd.DataFrame(),
            "lab_tests": pd.DataFrame(),
        },
        import_data=False,
        require_all_tables=False,
    )
    for item in source:
        item.validated = True
    source._connectd_validation_complete = True
    assert source.validated
    return source


def test_vocabulary_paths_use_the_unified_root():
    from connectd.omop import terminology

    assert terminology.CONCEPT_FIELDS is CONCEPT_FIELDS
    assert config.PATH_MAPPINGS == PATH_MAPPINGS
    assert PATH_MAPPINGS.name == "mappings"
    assert PATH_MAPPINGS.parent == config.PATH_PACKAGE
    assert config.PATH_MAPPING_REGISTRY == config.PATH_VOCABULARY_LOG
    assert config.PATH_MAPPING_REGISTRY.name == "vocabulary_log.json"
    assert config.VOCABULARY_MAP["ICD10"].path.name == "DIAGNOSIS_ICD10.csv"
    assert config.VOCABULARY_MAP["ICD10CM"].path.name == "DIAGNOSIS_ICD10CM.csv"
    assert config.VOCABULARY_MAP["SNOMED"].path.name == "DIAGNOSIS_SNOMED.csv"
    assert config.VOCABULARY_MAP["RxNorm"].path.name == "RXNORM.csv"
    assert config.VOCABULARY_MAP["RxNormX"].path.name == "RXNORMX.csv"


def test_requested_single_group_inventories_have_flat_headers():
    filenames = (
        "ACUITY.csv",
        "ADMISSION_METHOD.csv",
        "BNF.csv",
        "DESTINATION_OF_DISCHARGE.csv",
        "DISCHARGE_DESTINATION.csv",
        "DMD.csv",
        "ED_ARRIVAL_MODE.csv",
        "ED_DISCHARGE_DESTINATION.csv",
        "ED_DISCHARGE_STATUS.csv",
        "RXNORM.csv",
        "RXNORMX.csv",
        "SPECIALTY.csv",
        "TREATMENT_FUNCTION.csv",
        "UCUM.csv",
        "DIAGNOSIS_ICD10.csv",
        "DIAGNOSIS_ICD10CM.csv",
        "DIAGNOSIS_SNOMED.csv",
        "LOINC.csv",
    )
    for filename in filenames:
        integrity.check_vocabulary_integrity(config.PATH_VOCABULARIES / filename)


def test_split_vocabularies_resolve_registered_edges_and_unmapped_codes():
    assert (
        config.VOCABULARY_MAP["NHS: Admission Source"].path.name
        == "ADMISSION_SOURCE.csv"
    )
    assert (
        config.VOCABULARY_MAP["NHS: Ethnic Category"].path.name == "ETHNICITY_NHS.csv"
    )
    assert (
        config.VOCABULARY_MAP["NHS: Person Gender Stated Code"].path.name
        == "GENDER_NHS.csv"
    )
    mappings = (
        (
            "ADMISSION_SOURCE.csv",
            "nhs",
            "admitted_from",
        ),
        (
            "DIAGNOSIS_PROVENANCE.csv",
            "diagnosis_provenance",
            "condition_type",
        ),
        ("ETHNICITY.csv", "nhs", "race"),
        ("GENDER.csv", "nhs", "gender"),
    )
    for filename, source_prefix, target_prefix in mappings:
        path = PATH_MAPPINGS / filename
        integrity.check_vocabulary_integrity(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            edge = next(csv.DictReader(stream))
        resolver = VocabularyResolver.from_csv(path, "fixture")
        result = resolver.resolve(
            pd.Series([edge[f"{source_prefix}_concept_code"]]),
            "fixture",
            source_vocabularies=source_prefix,
            target_vocabularies=target_prefix,
            allow_many=True,
        )
        assert edge[f"{target_prefix}_concept_code"] in result["concept_code"].tolist()

    with (config.PATH_VOCABULARIES / "ADMITTED_FROM_OMOP.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        target_vocabularies = {row["vocabulary_id"] for row in csv.DictReader(stream)}
    assert target_vocabularies == {"CMS Place of Service", "NUCC"}

    gender = VocabularyResolver.from_csv(PATH_MAPPINGS / "GENDER.csv", "fixture")
    unmatched = gender.resolve(
        pd.Series(["9"]),
        "fixture",
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )
    assert unmatched["concept_id"].tolist() == [0]
    assert unmatched["outcome"].tolist() == ["mapped_to_zero"]


def test_registered_gender_mapping_works_through_builder(dataset):
    builder = Builder(dataset)
    source = pd.DataFrame({"gender": ["1", "2", "9"]})
    chunk = FrameChunk(source, 0, len(source) - 1, None, None, None, 1, None, 1)
    rows = builder.create_rowset("demographics", chunk, "person")

    rows.table.gender_concept_id.map_from(
        "gender",
        vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
        source_vocabularies="nhs",
        target_vocabularies="gender",
    )

    assert rows.table.gender_concept_id.data.tolist() == [8507, 8532, 0]


def test_inventory_integrity_is_header_only_and_ignores_non_csv(tmp_path):
    path = tmp_path / "custom.CSV"
    _write(path, ["concept_code", "concept_name"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("malformed,data,row\n")
    (tmp_path / "housekeeping.py").write_text("not a CSV")
    integrity.check_vocabulary_integrity(tmp_path)
    with pytest.raises(VocabularyIntegrityError, match="malformed CSV"):
        VocabularyResolver.from_csv(path, "example")


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [" "],
        ["concept_name"],
        ["concept_code", "CONCEPT_CODE"],
        ["concept_code", "native_concept_code"],
        ["concept_code", "reviewer"],
    ],
)
def test_invalid_headers_fail_with_file_context(tmp_path, headers):
    _write(tmp_path / "broken.csv", headers)
    with pytest.raises(VocabularyIntegrityError, match="broken.csv"):
        integrity.check_vocabulary_integrity(tmp_path)


def test_integrity_accepts_flat_vocabulary_inventory(dataset, tmp_path):
    _write(tmp_path / "valid.csv", ["concept_code", "concept_name"])
    integrity.check_vocabulary_integrity(tmp_path)
    assert Builder(dataset)._next_ids == {}


@pytest.mark.parametrize(
    "groups", [("native", "target", "extra"), ("native", "target", "extra", "fourth")]
)
def test_integrity_rejects_more_than_two_groups(tmp_path, groups):
    from connectd.vocabulary import _validate_mapping_columns

    path = tmp_path / "invalid.csv"
    headers = [f"{prefix}_concept_code" for prefix in groups]
    with pytest.raises(VocabularyIntegrityError, match="one or two"):
        _validate_mapping_columns(headers, path)


@pytest.mark.parametrize("resource", ["csv", "configured", "multiple"])
@pytest.mark.parametrize("enforce", [False, True])
def test_single_vocabulary_lookup_builds_native_ids(
    dataset, tmp_path, resource, enforce
):
    path = _single_vocabulary(tmp_path / "loinc.csv")
    integrity.check_vocabulary_integrity(tmp_path)
    target = "measurement.measurement_concept_id"
    resolver = VocabularyResolver.from_csv(path, target, domains=("Measurement",))
    vocabulary = path
    if resource == "configured":
        spec = replace(resolver.mappings[target], standard_groups=("loinc",))
        vocabulary = VocabularyResolver({target: spec})
        vocabulary.validate_standard_targets(target)
    elif resource == "multiple":
        vocabulary = [path, _single_vocabulary(tmp_path / "other_loinc.csv")]
    builder = Builder(dataset)
    source = pd.DataFrame({"code": ["001-0", "0", "missing-id", "unknown", None]})
    chunk = FrameChunk(source, 0, len(source) - 1, None, None, None, 1, None, 1)
    rows = builder.create_rowset("lab_tests", chunk, "measurement")
    rows.table.measurement_source_value.copy_from("code")
    column = rows.table.measurement_concept_id
    resolution = column.map_from(
        "code",
        vocabulary_maps=vocabulary,
        source_vocabularies="LOINC",
        target_vocabularies="LOINC",
        enforce_standard_vocabularies=enforce,
        allow_many=True,
    )
    expected = pd.Series([1001, 0, None, None, None], dtype="Int64")
    pd.testing.assert_series_equal(column.data, expected, check_names=False)
    pd.testing.assert_series_equal(
        resolution["source_concept_id"], expected, check_names=False
    )
    assert rows.table.measurement_source_value.data.iloc[0] == "001-0"
    assert resolution["outcome"].tolist() == [
        "standard",
        "mapped_to_zero",
        "unmapped",
        "unmapped",
        "missing",
    ]
    assert not resolution["provisional"].any()
    mismatch = column.issues.get(
        "measurement", column.name, ConnectDIssueType.VOCABULARY_MISMATCH
    )
    assert len(mismatch) == 1
    assert [(span.start, span.end) for span in mismatch[0].ranges] == [(2, 3)]
    required = column.issues.get("measurement", column.name, IssueType.REQUIRED_NULL)
    assert [(span.start, span.end) for span in required[0].ranges] == [(2, 4)]
    unknowns = resolver.resolve(
        source["code"],
        target,
        source_vocabularies="loinc",
        target_vocabularies="loinc",
        where_mapping="concept_id IS NULL",
    )
    assert unknowns["input_row"].tolist() == [2, 3, 4]
    with pytest.raises(VocabularySelectionError, match="available:.*loinc"):
        resolver.resolve(
            source["code"],
            target,
            source_vocabularies="missing",
            target_vocabularies="loinc",
        )
    builder.add_rowset(rows)
    pd.testing.assert_series_equal(
        builder.to_result().tables["measurement"][column.name],
        expected,
        check_names=False,
    )


@pytest.mark.parametrize(
    "updates,error",
    [
        ({"domain_id": "Condition"}, VocabularyDomainError),
        ({"standard_concept": "C"}, VocabularyStandardError),
        ({"valid_end_date": "19900101"}, VocabularyIntegrityError),
        ({"invalid_reason": "X"}, VocabularyIntegrityError),
        ({"concept_name": ""}, VocabularyIntegrityError),
    ],
)
def test_single_vocabulary_preserves_concept_validation(tmp_path, updates, error):
    path = _single_vocabulary(tmp_path / "invalid.csv", updates)
    with pytest.raises(error):
        VocabularyResolver.from_csv(path, "example", domains=("Measurement",)).resolve(
            pd.Series(["001-0"]),
            "example",
            source_vocabularies="invalid",
            target_vocabularies="invalid",
            enforce_standard_vocabularies=True,
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"valid_end_date": "20010101"},
        {"valid_start_date": "20900101"},
        {"invalid_reason": "D"},
    ],
)
def test_single_group_ineligible_concepts_are_unmapped_but_other_rows_work(
    tmp_path, updates
):
    path = _single_vocabulary(tmp_path / "mixed.csv", updates)
    result = VocabularyResolver.from_csv(
        path, "example", domains=("Measurement",)
    ).resolve(
        pd.Series(["001-0", "0"]),
        "example",
        source_vocabularies="mixed",
        target_vocabularies="mixed",
        enforce_standard_vocabularies=True,
    )
    assert result["concept_id"].fillna(-1).tolist() == [-1, 0]
    assert result["outcome"].tolist() == ["unmapped", "mapped_to_zero"]


def test_missing_directory_fails(tmp_path):
    with pytest.raises(NotADirectoryError, match="Vocabulary directory"):
        integrity.check_vocabulary_integrity(tmp_path / "missing")


def test_invalid_encoding_has_file_context(tmp_path):
    (tmp_path / "broken.csv").write_bytes(b"header,\xff\n")
    with pytest.raises(VocabularyIntegrityError, match="broken.csv"):
        integrity.check_vocabulary_integrity(tmp_path)


def test_builder_does_not_eagerly_validate_unselected_vocabularies(
    dataset, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Builder initialization must not scan unselected vocabularies.")

    monkeypatch.setattr(integrity, "check_vocabulary_integrity", forbidden)
    assert Builder(dataset)._next_ids == {}


def test_builder_requires_dataset_validation(tmp_path):
    source = Dataset.create_from(PATH_SYNTHETIC, import_data=False)
    with pytest.raises(DatasetNotValidatedError):
        Builder(source)


def test_resolver_uses_shared_header_contract(tmp_path):
    path = tmp_path / "broken.csv"
    _write(path, ["concept_name"])
    with pytest.raises(VocabularyIntegrityError, match="concept_code"):
        VocabularyResolver.from_csv(path, "example")


def test_mapping_registry_has_expected_root_shape():
    registry = json.loads(config.PATH_MAPPING_REGISTRY.read_text(encoding="utf-8"))
    assert set(registry) == {
        "version_date",
        "vocabulary_files",
        "mapping_files",
        "mappings",
    }
    assert registry["version_date"] == "20261125"
    assert all(type(flag) is bool for flag in registry["vocabulary_files"].values())
    assert all(type(flag) is bool for flag in registry["mapping_files"].values())
    assert set(registry["mappings"]) == {
        "ADMISSION_SOURCE.csv",
        "DIAGNOSIS_PROVENANCE.csv",
        "DIAGNOSIS_ICD10_SNOMED.csv",
        "DIAGNOSIS_ICD10CM_SNOMED.csv",
        "ETHNICITY.csv",
        "GENDER.csv",
        "DMD_RXNORM.csv",
        "DMD_RXNORMX.csv",
    }
    assert all(
        set(entry) == {"vocabularies"}
        and len(entry["vocabularies"]) == 2
        and all(
            set(endpoint) == {"vocabulary", "prefix"}
            for endpoint in entry["vocabularies"]
        )
        for entry in registry["mappings"].values()
    )


def test_published_resource_archives_match_vocabulary_log():
    registry = json.loads(config.PATH_VOCABULARY_LOG.read_text(encoding="utf-8"))
    archives = (
        (
            config.PATH_VOCABULARIES / "vocabularies.zip",
            config.PATH_VOCABULARIES,
            registry["vocabulary_files"],
        ),
        (
            PATH_MAPPINGS / "mappings.zip",
            PATH_MAPPINGS,
            registry["mapping_files"],
        ),
    )
    for archive_path, resource_dir, entries in archives:
        publishable = {name for name, allowed in entries.items() if allowed}
        assert all((resource_dir / name).is_file() for name in publishable)
        with ZipFile(archive_path) as archive:
            assert set(archive.namelist()) == publishable


def test_condition_mapping_combines_supported_diagnosis_vocabularies(
    tmp_path, monkeypatch
):
    vocabulary_dir = tmp_path / "vocabularies"
    mappings_dir = tmp_path / "mappings"
    vocabulary_dir.mkdir()
    mappings_dir.mkdir()
    vocabulary_rows = {
        "ICD10.csv": ("ICD10", "TEST-ICD10-001", "1001"),
        "ICD10CM.csv": ("ICD10CM", "TEST-ICD10CM-001", "1002"),
        "SNOMED.csv": ("SNOMED", "TEST-SNOMED-001", "1003"),
    }
    for filename, (vocabulary_id, code, concept_id) in vocabulary_rows.items():
        row = dict.fromkeys(CONCEPT_FIELDS, "")
        row.update(
            concept_code=code,
            concept_name=f"Synthetic {vocabulary_id} concept",
            concept_id=concept_id,
            vocabulary_id=vocabulary_id,
            domain_id="Condition",
            standard_concept="S",
            valid_start_date="20000101",
            valid_end_date="20991231",
        )
        pd.DataFrame([row]).to_csv(vocabulary_dir / filename, index=False)

    mappings = {
        "DIAGNOSIS_ICD10_SNOMED.csv": {
            "prefixes": ("icd10", "snomed"),
            "source": "TEST-ICD10-001",
            "target": "TEST-SNOMED-001",
        },
        "DIAGNOSIS_ICD10CM_SNOMED.csv": {
            "prefixes": ("icd10cm", "snomed"),
            "source": "TEST-ICD10CM-001",
            "target": "TEST-SNOMED-001",
        },
    }
    registry = {"mappings": {}}
    for filename, mapping in mappings.items():
        source_prefix, target_prefix = mapping["prefixes"]
        registry["mappings"][filename] = {
            "vocabularies": [
                {
                    "vocabulary": (
                        vocabulary_rows[
                            "ICD10CM.csv" if source_prefix == "icd10cm" else "ICD10.csv"
                        ][0]
                        + ".csv"
                    ),
                    "prefix": source_prefix,
                },
                {"vocabulary": "SNOMED.csv", "prefix": target_prefix},
            ]
        }
        with (mappings_dir / filename).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    f"{source_prefix}_concept_code",
                    f"{target_prefix}_concept_code",
                    "mapping_status",
                ]
            )
            writer.writerow([mapping["source"], mapping["target"], "ready"])
    registry_path = tmp_path / "vocabulary_log.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    monkeypatch.setattr(config, "PATH_VOCABULARIES", vocabulary_dir)
    monkeypatch.setattr(config, "PATH_MAPPINGS", mappings_dir)
    monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", registry_path)

    target = "condition_occurrence.condition_concept_id"
    resolver = VocabularyResolver.from_csv(
        [
            mappings_dir / "DIAGNOSIS_ICD10_SNOMED.csv",
            mappings_dir / "DIAGNOSIS_ICD10CM_SNOMED.csv",
        ],
        target,
        domains=("Condition",),
    )
    result = resolver.resolve(
        pd.Series(["TEST-ICD10-001", "TEST-ICD10CM-001", "TEST-SNOMED-001"]),
        target,
        source_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
        target_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
        allow_many=True,
        where_mapping="domain_id = 'Condition'",
    )

    assert result["vocabulary_id"].tolist() == ["ICD10", "ICD10CM", "SNOMED"]


def test_mapping_headers_reject_case_insensitive_duplicates(tmp_path, monkeypatch):
    path = tmp_path / "ambiguous.csv"
    _write(
        path,
        ["source_concept_code", "target_concept_code", "SOURCE_concept_code"],
    )
    monkeypatch.setattr(integrity, "PATH_MAPPINGS", tmp_path)
    with pytest.raises(VocabularyIntegrityError, match="duplicate mapping headers"):
        integrity.check_vocabulary_integrity(path)


def test_registered_mapping_combines_flat_inventories(tmp_path, monkeypatch):
    vocabulary_dir = tmp_path / "vocabularies"
    mapping_dir = vocabulary_dir / "mappings"
    mapping_dir.mkdir(parents=True)
    source_path = vocabulary_dir / "source.csv"
    target_path = vocabulary_dir / "target.csv"
    pd.DataFrame(
        {
            "concept_code": ["A", "X"],
            "concept_name": ["Source A", "Source X"],
            "concept_id": [101, 102],
            "vocabulary_id": ["SRC", "SRC"],
            "domain_id": ["Condition", "Condition"],
            "standard_concept": ["S", ""],
            "valid_start_date": ["20000101", "20000101"],
            "valid_end_date": ["20991231", "20991231"],
            "invalid_reason": ["", ""],
        }
    ).to_csv(source_path, index=False)
    pd.DataFrame(
        {
            "concept_code": ["B", "Y"],
            "concept_name": ["Target B", "Target Y"],
            "concept_id": [201, 202],
            "vocabulary_id": ["TGT", "TGT"],
            "domain_id": ["Condition", "Condition"],
            "standard_concept": ["S", "S"],
            "valid_start_date": ["20000101", "20000101"],
            "valid_end_date": ["20991231", "20991231"],
            "invalid_reason": ["", ""],
        }
    ).to_csv(target_path, index=False)
    mapping_path = mapping_dir / "source_target.csv"
    pd.DataFrame({"src_concept_code": ["A"], "tgt_concept_code": ["B"]}).to_csv(
        mapping_path, index=False
    )
    registry_path = vocabulary_dir / "mappings.json"
    registry_path.write_text(
        """{
  "mappings": {
    "source_target.csv": {
      "source": {"vocabulary": "source.csv", "prefix": "src"},
      "target": {"vocabulary": "target.csv", "prefix": "tgt"}
    }
  }
}""",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PATH_VOCABULARIES", vocabulary_dir)
    monkeypatch.setattr(config, "PATH_MAPPINGS", mapping_dir)
    monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", registry_path)

    resolver = VocabularyResolver.from_csv(mapping_path, "condition")
    result = resolver.resolve(
        pd.Series(["A", "X", "Y"]),
        "condition",
        source_vocabularies=["src", "tgt"],
        target_vocabularies="tgt",
    )
    assert result["concept_code"].tolist() == ["B", pd.NA, "Y"]
    assert result["outcome"].tolist() == ["standard", "unmapped", "standard"]
