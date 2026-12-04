from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

import connectd.resource_archives as resource_archive_module
from connectd.exceptions import VocabularyIntegrityError
from connectd.resource_archives import resource_directories


def _write_package(package_root: Path) -> None:
    vocabularies_dir = package_root / "vocabularies"
    mappings_dir = package_root / "mappings"
    vocabularies_dir.mkdir(parents=True)
    mappings_dir.mkdir()
    with ZipFile(vocabularies_dir / "vocabularies.zip", "w") as archive:
        archive.writestr("SHARED.csv", "concept_code\nA\n")
    with ZipFile(mappings_dir / "mappings.zip", "w") as archive:
        archive.writestr(
            "SHARED_MAP.csv", "source_concept_code,target_concept_code\nA,B\n"
        )
    (package_root / "vocabulary_log.json").write_text(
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
            }
        ),
        encoding="utf-8",
    )


def test_resource_directories_install_only_bundled_resources(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "package"
    _write_package(package_root)
    (package_root / "vocabularies" / "LOCAL_ONLY.csv").write_text(
        "concept_code\nLOCAL\n", encoding="utf-8"
    )
    vocabulary_dir, mapping_dir = resource_directories(
        package_root, package_root / "vocabulary_log.json"
    )

    assert vocabulary_dir == package_root / "vocabularies"
    assert mapping_dir == package_root / "mappings"
    assert (vocabulary_dir / "SHARED.csv").read_text(encoding="utf-8") == (
        "concept_code\nA\n"
    )
    assert not (vocabulary_dir / "RESTRICTED.csv").exists()
    assert (vocabulary_dir / "LOCAL_ONLY.csv").read_text(encoding="utf-8") == (
        "concept_code\nLOCAL\n"
    )
    assert (mapping_dir / "SHARED_MAP.csv").is_file()
    assert not (mapping_dir / "RESTRICTED_MAP.csv").exists()


def test_resource_directories_reject_archives_with_restricted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_root = tmp_path / "package"
    _write_package(package_root)
    vocabulary_archive = package_root / "vocabularies" / "vocabularies.zip"
    with ZipFile(vocabulary_archive, "a") as archive:
        archive.writestr("RESTRICTED.csv", "concept_code\nPRIVATE\n")

    with pytest.raises(VocabularyIntegrityError, match="members must exactly match"):
        resource_directories(package_root, package_root / "vocabulary_log.json")


def test_resource_directories_explain_manual_extraction_when_package_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_root = tmp_path / "package"
    _write_package(package_root)

    def deny_package_write(
        package_root: Path, archives: dict[str, tuple[Path, Path, set[str]]]
    ) -> None:
        raise PermissionError(f"read-only package directory: {package_root}")

    monkeypatch.setattr(
        resource_archive_module, "_install_archives", deny_package_write
    )
    with pytest.raises(
        VocabularyIntegrityError, match="manually extract the archives there"
    ):
        resource_directories(package_root, package_root / "vocabulary_log.json")


def test_resource_directories_accept_manually_extracted_archives_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_root = tmp_path / "package"
    _write_package(package_root)
    with ZipFile(package_root / "vocabularies" / "vocabularies.zip") as archive:
        archive.extractall(package_root / "vocabularies")
    with ZipFile(package_root / "mappings" / "mappings.zip") as archive:
        archive.extractall(package_root / "mappings")

    def reject_write(
        package_root: Path, archives: dict[str, tuple[Path, Path, set[str]]]
    ) -> None:
        pytest.fail("manual extraction should not require package writes")

    monkeypatch.setattr(resource_archive_module, "_install_archives", reject_write)

    assert resource_directories(package_root, package_root / "vocabulary_log.json") == (
        package_root / "vocabularies",
        package_root / "mappings",
    )
