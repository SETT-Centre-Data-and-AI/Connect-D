import csv
import json
from pathlib import Path
from typing import Any  # noqa
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

from connectd import housekeeping
from connectd.config import BNF_API, BNF_LEVELS, BNF_PACKAGES
from connectd.exceptions import VocabularyIntegrityError
from connectd.housekeeping import housekeeping as _housekeeping
from connectd.housekeeping import housekeeping_support as _updates
from connectd.vocabulary import CONCEPT_FIELDS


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


def _bnf_record(presentation_code: str, presentation_name: str) -> dict[str, str]:
    record = {}
    for code_column, name_column, level in BNF_LEVELS:
        record[code_column] = f"{level}_01"
        record[name_column] = f"{level} name"
    record["BNF_PRESENTATION_CODE"] = presentation_code
    record["BNF_PRESENTATION"] = presentation_name
    return record


def _bnf_change(
    presentation_code: str,
    month: str,
    change_type: str,
) -> dict[str, str]:
    record = {code_column: "" for code_column, _, _ in BNF_LEVELS}
    record.update(
        {
            "YEAR_MONTH_APPLICABLE": month,
            "CHANGE_TYPE": change_type,
            "BNF_PRESENTATION_CODE": presentation_code,
        }
    )
    record.update({name_column: "" for _, name_column, _ in BNF_LEVELS})
    return record


class _MockResponse:
    def __init__(self, *, json_data=None, content: bytes = b"") -> None:
        self._json_data = json_data
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._json_data


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_update_vocabulary_detects_delimiter_and_preserves_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delimiter: str,
) -> None:
    source_path = tmp_path / "source.csv"
    rows = [
        ["vocabulary_id", "domain_id", "code", "concept_name"],
        ["ICD", "CONDITION", "A01", "Condition one"],
        ["ICD", "CONDITION_EXT", "A01", "Condition one"],
        ["ICD", "CONDITION", "", "Missing code"],
        ["SNOMED", "CONDITION", "B02", "Other vocabulary"],
    ]
    with source_path.open("w", encoding="utf-8", newline="") as source_file:
        csv.writer(source_file, delimiter=delimiter).writerows(rows)

    output_dir = tmp_path / "vocabularies"
    output_dir.mkdir()
    output_path = output_dir / "ICD.csv"
    output_path.write_text("old contents\n", encoding="utf-8")
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", output_dir)

    result = housekeeping.update_vocabulary(
        source_path,
        "ICD",
        "code",
        filters="vocabulary_id = 'ICD' AND domain_id LIKE 'CONDITION%'",
        keep="concept_name",
    )

    assert result[["concept_code", "concept_name"]].to_dict("records") == [
        {"concept_code": "A01", "concept_name": "Condition one"},
        {"concept_code": "A01", "concept_name": "Condition one"},
        {"concept_code": "", "concept_name": "Missing code"},
    ]
    assert output_path.exists()
    output = pd.read_csv(output_path, dtype="string", keep_default_na=False)
    assert output["vocabulary_id"].tolist() == ["ICD"] * 3
    assert output["domain_id"].tolist() == [
        "CONDITION",
        "CONDITION_EXT",
        "CONDITION",
    ]
    assert output["concept_id"].eq("").all()
    assert set(output) == set(CONCEPT_FIELDS)


def test_update_vocabulary_without_filter_writes_all_columns_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.csv"
    pd.DataFrame({"code": ["001", "002"], "concept_name": ["One", "Two"]}).to_csv(
        source_path,
        index=False,
    )
    output_dir = tmp_path / "vocabularies"
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", output_dir)

    result = housekeeping.update_vocabulary(
        source_path,
        "example",
        "code",
        keep=["concept_name"],
    )

    assert result["concept_code"].tolist() == ["001", "002"]
    assert result["concept_name"].tolist() == ["One", "Two"]
    saved = pd.read_csv(
        output_dir / "example.csv", dtype="string", keep_default_na=False
    )
    pd.testing.assert_frame_equal(saved, result.astype("string"))


def test_update_vocabulary_ucum_filters_athena_concepts_and_keeps_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "CONCEPT.csv"
    pd.DataFrame(
        [
            {
                "concept_code": "m",
                "concept_name": "metre",
                "concept_id": "1",
                "vocabulary_id": "UCUM",
                "domain_id": "Unit",
                "standard_concept": "S",
                "valid_start_date": "19700101",
                "valid_end_date": "20991231",
                "invalid_reason": "",
            },
            {
                "concept_code": "A01",
                "concept_name": "unrelated",
                "concept_id": "2",
                "vocabulary_id": "ICD10",
                "domain_id": "Condition",
                "standard_concept": "",
                "valid_start_date": "19700101",
                "valid_end_date": "20991231",
                "invalid_reason": "",
            },
        ]
    ).to_csv(source_path, sep="\t", index=False)
    output_dir = tmp_path / "vocabularies"
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", output_dir)

    result = housekeeping.update_vocabulary_UCUM(source_path)

    assert result["concept_code"].tolist() == ["m"]
    saved = pd.read_csv(output_dir / "UCUM.csv", dtype="string", keep_default_na=False)
    assert set(saved) == set(CONCEPT_FIELDS)
    assert saved["concept_id"].tolist() == ["1"]
    assert saved["vocabulary_id"].tolist() == ["UCUM"]


def test_update_vocabulary_removes_requested_characters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.csv"
    pd.DataFrame({"code": ["A.01/2"]}).to_csv(source_path, index=False)
    output_dir = tmp_path / "vocabularies"
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", output_dir)

    result = housekeeping.update_vocabulary(
        source_path,
        "example",
        "code",
        remove_characters="./",
    )

    assert result["concept_code"].tolist() == ["A012"]


def test_update_vocabulary_icd_removes_decimal_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "icd.csv"
    pd.DataFrame(
        {
            "concept_code": ["F00.0", "F00"],
            "concept_name": ["Early onset", "Dementia in Alzheimer disease"],
            "vocabulary_id": ["ICD10", "ICD10"],
            "concept_class_id": ["ICD10 code", "ICD10 Hierarchy"],
        }
    ).to_csv(source_path, index=False)
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", tmp_path / "vocabularies")

    result = housekeeping.update_vocabulary_ICD10(source_path)

    assert result["concept_code"].tolist() == ["F000", "F00"]


def test_source_only_athena_update_retains_ids_and_inactive_membership(
    tmp_path, monkeypatch
):
    source = pd.DataFrame(
        {
            "concept_code": ["A01.0", "A02"],
            "concept_name": ["Active fixture", "Inactive fixture"],
            "concept_id": ["101", "102"],
            "vocabulary_id": ["ICD10", "ICD10"],
            "domain_id": ["Condition", "Condition"],
            "standard_concept": ["", ""],
            "valid_start_date": ["20000101", "20000101"],
            "valid_end_date": ["20991231", "20200101"],
            "invalid_reason": ["", "D"],
            "concept_class_id": ["ICD10 code", "ICD10 code"],
        }
    )
    path = tmp_path / "CONCEPT.csv"
    source.to_csv(path, sep="\t", index=False)
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", tmp_path / "vocabularies")
    result = housekeeping.update_vocabulary_ICD10(path)
    assert result["concept_code"].tolist() == ["A010", "A02"]
    assert result["concept_id"].tolist() == ["101", "102"]
    assert result["invalid_reason"].tolist() == ["", "D"]
    assert result["valid_end_date"].tolist() == ["20991231", "20200101"]
    assert result["concept_class_id"].tolist() == ["ICD10 code"] * 2
    assert not list((tmp_path / "mappings").glob("*.tmp"))


def test_update_vocabulary_reports_missing_source_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.csv"
    source_path.write_text("another_column\nvalue\n", encoding="utf-8")
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", tmp_path / "vocabularies")

    with pytest.raises(ValueError, match="Target column"):
        housekeeping.update_vocabulary(source_path, "example", "missing")


def test_update_vocabulary_reports_invalid_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.csv"
    source_path.write_text("code\nA01\n", encoding="utf-8")
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", tmp_path / "vocabularies")

    with pytest.raises(ValueError, match="Invalid vocabulary filter"):
        housekeeping.update_vocabulary(
            source_path,
            "example",
            "code",
            filters="missing_column = 'value'",
        )


def test_update_vocabulary_bnf_harmonizes_snapshots_and_change_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    historic = {
        "name": "BNF_CODE_HISTORIC_2020_VERSION_78",
        "url": "historic.csv",
        "format": "CSV",
        "hash": "historic-hash",
    }
    january = {
        "name": "BNF_CODE_CURRENT_202601_VERSION_90",
        "url": "current-jan.csv",
        "format": "CSV",
        "hash": None,
    }
    february = {
        "name": "BNF_CODE_CURRENT_202602_VERSION_90",
        "url": "current-feb.csv",
        "format": "CSV",
        "hash": "feb-hash",
    }
    old_changes = {
        "name": "BNF_CODE_MONTHLY_CHANGES_202601",
        "url": "changes-jan.csv",
        "format": "CSV",
    }
    latest_changes = {
        "name": "BNF_CODE_MONTHLY_CHANGES_202602",
        "url": "changes-feb.csv",
        "format": "CSV",
    }

    def csv_bytes(rows: list[dict[str, str]]) -> bytes:
        return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    metadata = {
        "bnf-code-information-historic": [historic],
        "bnf-code-information-current-year": [january, february],
        "bnf-code-information-monthly-changes": [old_changes, latest_changes],
    }
    downloads = {
        "historic.csv": csv_bytes([_bnf_record("900", "Historic only")]),
        "current-jan.csv": csv_bytes(
            [
                _bnf_record("001", "January label"),
                _bnf_record("009", "Removed presentation"),
                _bnf_record("002", "Moved presentation"),
            ]
        ),
        "current-feb.csv": csv_bytes([_bnf_record("001", "Latest label")]),
        "changes-jan.csv": csv_bytes([_bnf_change("009", "2026-01", "REMOVE")]),
        "changes-feb.csv": csv_bytes(
            [
                _bnf_change("009", "2026-02", "REMOVE"),
                _bnf_change("002", "2026-02", "REMOVE"),
                _bnf_change("002", "2026-02", "ADD"),
            ]
        ),
    }
    requested_urls: list[str] = []

    def mock_get(url: str, *, params=None, **kwargs):
        if url == BNF_API:
            dataset = params["id"]
            return _MockResponse(
                json_data={"success": True, "result": {"resources": metadata[dataset]}}
            )
        requested_urls.append(url)
        return _MockResponse(content=downloads[url])

    output_dir = tmp_path / "vocabularies"
    monkeypatch.setattr(_housekeeping, "PATH_VOCABULARIES", output_dir)
    monkeypatch.setattr(_housekeeping.requests, "get", mock_get)

    result = housekeeping.update_vocabulary_BNF()

    latest = result.loc[
        (result["code_level"] == "presentation") & (result["concept_code"] == "001")
    ].iloc[0]
    historic_only = result.loc[result["concept_code"] == "900"].iloc[0]
    removed = result.loc[result["concept_code"] == "009"].iloc[0]
    moved = result.loc[result["concept_code"] == "002"].iloc[0]

    assert latest["concept_name"] == "Latest label"
    assert latest["last_updated_month"] == "2026-02"
    assert bool(latest["is_current"])
    assert not bool(historic_only["is_current"])
    assert historic_only["concept_name"] == "Historic only"
    assert removed["retired_month"] == "2026-02"
    assert moved["retired_month"] == ""
    assert set(result["code_level"]) == {
        "chapter",
        "section",
        "paragraph",
        "subparagraph",
        "chemical_substance",
        "product",
        "presentation",
    }
    assert "001" in set(result["concept_code"])
    assert "changes-jan.csv" not in requested_urls
    assert (output_dir / "BNF.csv").is_file()
    saved = pd.read_csv(output_dir / "BNF.csv", dtype="string")
    assert saved.loc[saved["concept_code"] == "001", "concept_code"].iloc[0] == "001"


def test_update_vocabulary_bnf_rejects_unavailable_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_get(url: str, *, params=None, **kwargs):
        return _MockResponse(json_data={"success": False})

    monkeypatch.setattr(_housekeeping.requests, "get", mock_get)

    with pytest.raises(ValueError, match="metadata unavailable"):
        housekeeping.update_vocabulary_BNF()


@pytest.mark.integration
@pytest.mark.parametrize("kind", BNF_PACKAGES)
def test_bnf_api_metadata_contract(kind: str) -> None:
    dataset = BNF_PACKAGES[kind]
    response = requests.get(BNF_API, params={"id": dataset}, timeout=30)
    response.raise_for_status()
    payload = response.json()

    assert payload.get("success") is True, dataset
    metadata = payload["result"]
    assert metadata["name"] == dataset

    resources = _updates._bnf_csv_resources(payload)
    dated_resources = [
        (_updates._bnf_resource_month(resource["name"], kind), resource)
        for resource in resources
    ]
    dated_resources = [item for item in dated_resources if item[0] is not None]
    assert dated_resources, f"No dated CSV resources found for {dataset}"

    latest_resource = max(dated_resources, key=lambda item: item[0])[1]
    assert latest_resource["id"]
    assert latest_resource["url"].startswith("https://")
    assert latest_resource["format"].upper() == "CSV"

    field_names = {
        field["name"] for field in latest_resource.get("schema", {}).get("fields", [])
    }
    expected_fields = {
        column for code, name, _ in BNF_LEVELS for column in (code, name)
    }
    if kind == "current":
        expected_fields.add("YEAR_MONTH")
    elif kind == "changes":
        expected_fields.update({"YEAR_MONTH_APPLICABLE", "CHANGE_TYPE"})
    assert expected_fields.issubset(field_names), (
        f"{dataset} resource {latest_resource['name']} is missing "
        f"{sorted(expected_fields - field_names)}"
    )


def test_vocabulary_archive_round_trip(tmp_path: Path) -> None:
    vocabulary_log = tmp_path / "vocabulary_log.json"
    mappings_dir = tmp_path / "mappings"
    vocabularies_dir = tmp_path / "vocabularies"
    mappings_dir.mkdir()
    vocabularies_dir.mkdir()
    (vocabularies_dir / "LOCAL.csv").write_text("code\nA\n", encoding="utf-8")
    (mappings_dir / "LOCAL_MAP.csv").write_text(
        "source,target\nA,B\n", encoding="utf-8"
    )
    log_data = {
        "version_date": "20261125",
        "vocabulary_files": {"LOCAL.csv": True},
        "mapping_files": {"LOCAL_MAP.csv": False},
        "mappings": {"LOCAL_MAP.csv": {"vocabularies": []}},
    }
    vocabulary_log.write_text(json.dumps(log_data), encoding="utf-8")
    archive_path = tmp_path / "resources.zip"

    assert (
        housekeeping.export_vocabularies_to_zip(
            archive_path, vocabulary_log, mappings_dir, vocabularies_dir
        )
        == archive_path
    )
    with ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "vocabulary_log.json",
            "vocabularies/LOCAL.csv",
            "mappings/LOCAL_MAP.csv",
        }

    (vocabularies_dir / "LOCAL.csv").write_text("replaced\n", encoding="utf-8")
    (mappings_dir / "LOCAL_MAP.csv").write_text("replaced\n", encoding="utf-8")
    vocabulary_log.write_text("{}", encoding="utf-8")
    restored = housekeeping.import_vocabularies_from_zip(
        archive_path, vocabulary_log, mappings_dir, vocabularies_dir
    )

    assert set(restored) == {
        vocabulary_log,
        vocabularies_dir / "LOCAL.csv",
        mappings_dir / "LOCAL_MAP.csv",
    }
    assert (vocabularies_dir / "LOCAL.csv").read_text(encoding="utf-8") == "code\nA\n"
    assert (mappings_dir / "LOCAL_MAP.csv").read_text(encoding="utf-8") == (
        "source,target\nA,B\n"
    )
    assert json.loads(vocabulary_log.read_text(encoding="utf-8")) == log_data


def test_vocabulary_archive_rejects_unsafe_paths_before_writing(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "unsafe.zip"
    vocabulary_log = tmp_path / "vocabulary_log.json"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "vocabulary_log.json",
            json.dumps(
                {
                    "version_date": "20261125",
                    "vocabulary_files": {"../escape.csv": False},
                    "mapping_files": {},
                    "mappings": {},
                }
            ),
        )

    with pytest.raises(VocabularyIntegrityError, match="invalid vocabulary_files"):
        housekeeping.import_vocabularies_from_zip(archive_path, vocabulary_log)
    assert not vocabulary_log.exists()
    assert not (tmp_path / "escape.csv").exists()


def test_vocabulary_export_does_not_overwrite_a_resource(tmp_path: Path) -> None:
    vocabulary_log = tmp_path / "vocabulary_log.zip"
    vocabulary_file = tmp_path / "LOCAL.csv"
    vocabulary_file.write_text("code\nA\n", encoding="utf-8")
    vocabulary_log.write_text(
        json.dumps(
            {
                "version_date": "20261125",
                "vocabulary_files": {"LOCAL.csv": True},
                "mapping_files": {},
                "mappings": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(VocabularyIntegrityError, match="must not replace"):
        housekeeping.export_vocabularies_to_zip(
            vocabulary_log, vocabulary_log, tmp_path, tmp_path
        )
    assert vocabulary_file.read_text(encoding="utf-8") == "code\nA\n"


def test_publishable_resource_archives_exclude_non_publishable_files(
    tmp_path: Path,
) -> None:
    vocabulary_log = tmp_path / "vocabulary_log.json"
    mappings_dir = tmp_path / "mappings"
    vocabularies_dir = tmp_path / "vocabularies"
    mappings_dir.mkdir()
    vocabularies_dir.mkdir()
    (vocabularies_dir / "SHARED.csv").write_text(
        "concept_code,concept_name\nA,Allowed\n", encoding="utf-8"
    )
    (mappings_dir / "SHARED_MAP.csv").write_text(
        "source_concept_code,target_concept_code\nA,B\n", encoding="utf-8"
    )
    vocabulary_log.write_text(
        json.dumps(
            {
                "version_date": "20261204",
                "vocabulary_files": {
                    "SHARED.csv": True,
                    "RESTRICTED.csv": False,
                },
                "mapping_files": {
                    "SHARED_MAP.csv": True,
                    "RESTRICTED_MAP.csv": False,
                },
                "mappings": {
                    "SHARED_MAP.csv": {
                        "vocabularies": [
                            {"vocabulary": "SHARED.csv", "prefix": "source"},
                            {"vocabulary": "SHARED.csv", "prefix": "target"},
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    vocabulary_archive = vocabularies_dir / "vocabularies.zip"
    mapping_archive = mappings_dir / "mappings.zip"

    written = housekeeping.rebuild_published_vocabularies(
        vocabulary_archive=vocabulary_archive,
        mapping_archive=mapping_archive,
        vocabulary_log=vocabulary_log,
        mappings_dir=mappings_dir,
        vocabularies_dir=vocabularies_dir,
    )

    assert written == (vocabulary_archive, mapping_archive)
    with ZipFile(vocabulary_archive) as archive:
        assert archive.namelist() == ["SHARED.csv"]
    with ZipFile(mapping_archive) as archive:
        assert archive.namelist() == ["SHARED_MAP.csv"]


def test_resource_archive_helpers_are_only_exported_from_housekeeping() -> None:
    import connectd

    root_exports = {
        "export_vocabularies_to_zip",
        "import_vocabularies_from_zip",
        "export_publishable_resource_archives",
        "rebuild_published_vocabularies",
    }

    assert root_exports.isdisjoint(connectd.__all__)
    assert not any(hasattr(connectd, name) for name in root_exports)
    assert callable(housekeeping.rebuild_published_vocabularies)
    assert not hasattr(housekeeping, "export_publishable_resource_archives")


# Run
if __name__ == "__main__":
    pytest.main([__file__])
