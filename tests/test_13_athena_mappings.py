import csv
import io
import json
from datetime import date
from zipfile import ZipFile

import pandas as pd
import pytest

from connectd import config
from connectd.exceptions import AthenaImportError
from connectd.housekeeping import (
    housekeeping,
    load_athena_mapping,
    update_athena_resources,
)
from connectd.omop.terminology import VocabularyResolver

AS_OF = date(2026, 11, 12)


def _concept(identifier, code, vocabulary, domain="Condition", **overrides):
    return {
        "concept_id": str(identifier),
        "concept_code": code,
        "concept_name": f"Invented fixture {identifier}",
        "vocabulary_id": vocabulary,
        "domain_id": domain,
        "concept_class_id": "code",
        "standard_concept": "S" if vocabulary == "DST" else "",
        "valid_start_date": "20200101",
        "valid_end_date": "20991231",
        "invalid_reason": "",
        **overrides,
    }


def _relationship(source, target, relationship="Maps to", **overrides):
    return {
        "concept_id_1": str(source),
        "concept_id_2": str(target),
        "relationship_id": relationship,
        "valid_start_date": "20200101",
        "valid_end_date": "20991231",
        "invalid_reason": "",
        **overrides,
    }


def _tables():
    return {
        "CONCEPT.csv": [
            _concept(1001, "001.0", "SRC"),
            _concept(1002, "A02", "SRC"),
            _concept(1003, "unknown", "SRC"),
            _concept(2001, "T.01", "DST"),
            _concept(2002, "T.02", "DST", domain="Observation"),
            _concept(2003, "T.03", "DST", invalid_reason="D"),
            _concept(2004, "T.04", "DST"),
        ],
        "CONCEPT_RELATIONSHIP.csv": [
            _relationship(1001, 2002),
            _relationship(1001, 2001),
            _relationship(1001, 2002),
            _relationship(1002, 2001),
            _relationship(1002, 2003),
            _relationship(1003, 9999),
        ],
        "VOCABULARY.csv": [
            {"vocabulary_id": "SRC", "vocabulary_version": "Invented source release"},
            {"vocabulary_id": "DST", "vocabulary_version": "Invented target release"},
        ],
    }


def _export(path, *, zipped=False):
    contents = {}
    for name, rows in _tables().items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
        contents[name] = stream.getvalue().encode("utf-8-sig")
    if zipped:
        with ZipFile(path, "w") as archive:
            for name, data in contents.items():
                archive.writestr(f"athena/{name}", data)
    else:
        path.mkdir()
        for name, data in contents.items():
            (path / name).write_bytes(data)
    return path


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _install_paths(monkeypatch, root):
    vocabularies = root / "vocabularies"
    mappings = vocabularies / "mappings"
    mappings.mkdir(parents=True)
    registry = vocabularies / "mappings.json"
    registry.write_text('{"mappings": {}}\n', encoding="utf-8")
    monkeypatch.setattr(config, "PATH_VOCABULARIES", vocabularies)
    monkeypatch.setattr(config, "PATH_MAPPINGS", mappings)
    monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", registry)
    monkeypatch.setattr(housekeeping, "PATH_VOCABULARIES", vocabularies)
    monkeypatch.setattr(housekeeping, "PATH_MAPPINGS", mappings)
    monkeypatch.setattr(housekeeping, "PATH_MAPPING_REGISTRY", registry)
    return vocabularies, mappings, registry


def _athena_resource_export(path):
    concepts = [
        _concept(1001, "A01.0", "ICD10"),
        _concept(1002, "B02.0", "ICD10CM"),
        _concept(2001, "S100", "SNOMED"),
        _concept(
            3001,
            "DMD001",
            "dm+d",
            domain="Drug",
            concept_class_id="Clinical Drug",
        ),
        _concept(4001, "RX001", "RxNorm", domain="Drug"),
        _concept(5001, "RXE001", "RxNorm Extension", domain="Drug"),
        _concept(
            6001,
            "L001",
            "LOINC",
            domain="Measurement",
            concept_class_id="Lab Test",
        ),
        _concept(7001, "mL", "UCUM", domain="Unit"),
    ]
    relationships = [
        _relationship(1001, 2001),
        _relationship(1002, 2001),
        _relationship(3001, 4001),
        _relationship(3001, 5001),
    ]
    vocabularies = [
        {"vocabulary_id": vocabulary, "vocabulary_version": "Test release"}
        for vocabulary in (
            "ICD10",
            "ICD10CM",
            "SNOMED",
            "dm+d",
            "LOINC",
            "RxNorm",
            "RxNorm Extension",
            "UCUM",
        )
    ]
    tables = {
        "CONCEPT.csv": concepts,
        "CONCEPT_RELATIONSHIP.csv": relationships,
        "VOCABULARY.csv": vocabularies,
    }
    with ZipFile(path, "w") as archive:
        for name, rows in tables.items():
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(f"athena/{name}", stream.getvalue().encode("utf-8-sig"))
    return path


def test_update_athena_resources_reads_zip_and_builds_inventory_and_mapping_files(
    tmp_path, monkeypatch
):
    vocabularies, mappings, registry = _install_paths(monkeypatch, tmp_path)
    export = _athena_resource_export(tmp_path / "athena.zip")

    updated = update_athena_resources(export)

    assert len(updated) == 12
    assert pd.read_csv(vocabularies / "DIAGNOSIS_ICD10.csv", dtype="string")[
        "concept_code"
    ].tolist() == ["A010"]
    assert _read(mappings / "DIAGNOSIS_ICD10_SNOMED.csv") == [
        {"icd10_concept_code": "A010", "snomed_concept_code": "S100"}
    ]
    assert _read(mappings / "DMD_RXNORM.csv") == [
        {"dmd_concept_code": "DMD001", "rxnorm_concept_code": "RX001"}
    ]
    registered = json.loads(registry.read_text(encoding="utf-8"))
    assert registered["mapping_files"]["DIAGNOSIS_ICD10_SNOMED.csv"] is False
    assert registered["mapping_files"]["DMD_RXNORMX.csv"] is False


def test_update_athena_resources_rejects_incomplete_export_before_writing(
    tmp_path, monkeypatch
):
    vocabularies, mappings, _ = _install_paths(monkeypatch, tmp_path)
    export = _export(tmp_path / "incomplete.zip", zipped=True)

    with pytest.raises(AthenaImportError, match="missing Athena vocabularies"):
        update_athena_resources(export)

    assert list(vocabularies.glob("*.csv")) == []
    assert list(mappings.glob("*.csv")) == []


def test_single_vocabulary_import_is_a_flat_inventory(tmp_path):
    source = _export(tmp_path / "export")
    output = tmp_path / "SRC.csv"

    report = load_athena_mapping(
        source,
        source_vocabulary="SRC",
        output_path=output,
        as_of=AS_OF,
    )

    rows = _read(output)
    assert report.source_concepts == report.output_rows == 3
    assert report.target_vocabulary is None
    assert list(rows[0]) == [
        "concept_code",
        "concept_name",
        "concept_id",
        "vocabulary_id",
        "domain_id",
        "standard_concept",
        "valid_start_date",
        "valid_end_date",
        "invalid_reason",
        "concept_class_id",
    ]
    assert {row["concept_code"] for row in rows} == {"001.0", "A02", "unknown"}
    resolver = VocabularyResolver.from_csv(output, "example")
    result = resolver.resolve(
        pd.Series(["001.0"]),
        "example",
        source_vocabularies="SRC",
        target_vocabularies="SRC",
    )
    assert result["concept_id"].tolist() == [1001]


def test_registered_mapping_can_explicitly_target_zero_without_target_metadata(
    tmp_path, monkeypatch
):
    vocabularies, mappings, registry = _install_paths(monkeypatch, tmp_path)
    inventories = {
        "SRC.csv": [_concept(1001, "A", "SRC", domain="Race")],
        "DST.csv": [_concept(8507, "5", "DST", domain="Race")],
    }
    for filename, rows in inventories.items():
        path = vocabularies / filename
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    mapping_path = mappings / "SRC_DST.csv"
    with mapping_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["src_concept_code", "dst_concept_code"]
        )
        writer.writeheader()
        writer.writerow({"src_concept_code": "A", "dst_concept_code": "0"})
    registry.write_text(
        json.dumps(
            {
                "mappings": {
                    "SRC_DST.csv": {
                        "vocabularies": [
                            {"vocabulary": "SRC.csv", "prefix": "src"},
                            {"vocabulary": "DST.csv", "prefix": "dst"},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    resolver = VocabularyResolver.from_csv(
        mapping_path, "person.race_concept_id", domains=("Race",)
    )
    result = resolver.resolve(
        pd.Series(["A", "B", None]),
        "person.race_concept_id",
        source_vocabularies="src",
        target_vocabularies="dst",
        enforce_standard_vocabularies=True,
    )

    assert result["concept_id"].iloc[0] == 0
    assert result["concept_id"].iloc[1:].isna().all()
    assert result["concept_code"].isna().all()
    assert result["concept_name"].isna().all()
    assert result["outcome"].tolist() == ["mapped_to_zero", "unmapped", "missing"]


def test_ethnicity_mapping_uses_zero_for_unrepresented_race_codes():
    target = "person.race_concept_id"
    resolver = VocabularyResolver.from_csv(
        config.PATH_MAPPINGS / "ETHNICITY.csv", target, domains=("Race",)
    )
    result = resolver.resolve(
        pd.Series(["S", "Z", "99", "A", "X", None]),
        target,
        source_vocabularies="nhs",
        target_vocabularies="race",
        enforce_standard_vocabularies=True,
    )

    assert result["concept_id"].iloc[:3].tolist() == [0, 0, 0]
    assert result["concept_id"].iloc[3] == 8527
    assert result["concept_id"].iloc[4:].isna().all()
    assert result["concept_code"].iloc[:3].isna().all()
    assert result["outcome"].tolist() == [
        "mapped_to_zero",
        "mapped_to_zero",
        "mapped_to_zero",
        "standard",
        "unmapped",
        "missing",
    ]


def test_mapping_import_publishes_code_edges_and_uses_full_inventories(
    tmp_path, monkeypatch
):
    vocabularies, mappings, registry = _install_paths(monkeypatch, tmp_path)
    source = _export(tmp_path / "export.zip", zipped=True)
    source_inventory = vocabularies / "DIAGNOSIS_SRC.csv"
    target_inventory = vocabularies / "DIAGNOSIS_DST.csv"
    for vocabulary, output in (("SRC", source_inventory), ("DST", target_inventory)):
        load_athena_mapping(
            source,
            source_vocabulary=vocabulary,
            output_path=output,
            as_of=AS_OF,
        )

    edge_path = mappings / "SRC_DST.csv"
    report = load_athena_mapping(
        source,
        source_vocabulary="SRC",
        target_vocabulary="DST",
        source_prefix="src",
        target_prefix="dst",
        source_inventory=source_inventory.name,
        target_inventory=target_inventory.name,
        output_path=edge_path,
        as_of=AS_OF,
    )

    edges = _read(edge_path)
    assert list(edges[0]) == ["src_concept_code", "dst_concept_code"]
    assert edges == [
        {"src_concept_code": "001.0", "dst_concept_code": "T.02"},
        {"src_concept_code": "001.0", "dst_concept_code": "T.01"},
        {"src_concept_code": "A02", "dst_concept_code": "T.01"},
    ]
    assert report.mapped_rows == 3
    assert report.target_concepts == 4
    assert report.unmapped_targets == 2
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    assert registry_data["mappings"]["SRC_DST.csv"] == {
        "vocabularies": [
            {"vocabulary": "DIAGNOSIS_SRC.csv", "prefix": "src"},
            {"vocabulary": "DIAGNOSIS_DST.csv", "prefix": "dst"},
        ]
    }
    assert registry_data["mapping_files"]["SRC_DST.csv"] is False
    registry_data["mappings"]["SRC_DST.csv"]["vocabularies"].reverse()
    registry.write_text(json.dumps(registry_data), encoding="utf-8")

    resolver = VocabularyResolver.from_csv(edge_path, "condition")
    result = resolver.resolve(
        pd.Series(["001.0", "unknown", "T.04"]),
        "condition",
        source_vocabularies=["src", "dst"],
        target_vocabularies="dst",
        where_mapping="domain_id = 'Condition' OR concept_id IS NULL",
    )
    assert result["concept_code"].iloc[0] == "T.01"
    assert pd.isna(result["concept_code"].iloc[1])
    assert result["concept_code"].iloc[2] == "T.04"
    reverse = resolver.resolve(
        pd.Series(["T.01"]),
        "condition",
        source_vocabularies="dst",
        target_vocabularies="src",
        allow_many=True,
    )
    assert set(reverse["concept_code"]) == {"001.0", "A02"}


def test_mapping_import_requires_endpoint_prefixes(tmp_path):
    source = _export(tmp_path / "export")

    with pytest.raises(AthenaImportError, match="source_prefix is required"):
        load_athena_mapping(
            source,
            source_vocabulary="SRC",
            target_vocabulary="DST",
            target_prefix="dst",
            output_path=tmp_path / "mapping.csv",
        )

    with pytest.raises(AthenaImportError, match="must be distinct"):
        load_athena_mapping(
            source,
            source_vocabulary="SRC",
            target_vocabulary="DST",
            source_prefix="same",
            target_prefix="same",
            output_path=tmp_path / "same.csv",
        )


def test_multiple_mappings_share_target_inventory(tmp_path, monkeypatch):
    vocabularies, mappings, registry = _install_paths(monkeypatch, tmp_path)
    source = _export(tmp_path / "export")
    source_inventory = vocabularies / "SRC.csv"
    target_inventory = vocabularies / "DST.csv"
    for vocabulary, output in (("SRC", source_inventory), ("DST", target_inventory)):
        load_athena_mapping(
            source,
            source_vocabulary=vocabulary,
            output_path=output,
            as_of=AS_OF,
        )

    source2_inventory = vocabularies / "SRC2.csv"
    source2 = dict(_read(source_inventory)[0])
    source2.update(
        concept_id="3001",
        concept_code="B01",
        concept_name="Invented second-source concept",
        vocabulary_id="SRC2",
    )
    with source2_inventory.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(source2))
        writer.writeheader()
        writer.writerow(source2)

    first_mapping = mappings / "SRC_DST.csv"
    load_athena_mapping(
        source,
        source_vocabulary="SRC",
        target_vocabulary="DST",
        source_prefix="src",
        target_prefix="dst",
        output_path=first_mapping,
        as_of=AS_OF,
    )
    second_mapping = mappings / "SRC2_DST.csv"
    with second_mapping.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["src2_concept_code", "dst_concept_code"])
        writer.writerow(["B01", "T.04"])
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    registry_data["mappings"]["SRC2_DST.csv"] = {
        "vocabularies": [
            {"vocabulary": "SRC2.csv", "prefix": "src2"},
            {"vocabulary": "DST.csv", "prefix": "dst"},
        ]
    }
    registry.write_text(json.dumps(registry_data), encoding="utf-8")

    resolver = VocabularyResolver.from_csv([first_mapping, second_mapping], "condition")
    result = resolver.resolve(
        pd.Series(["001.0", "B01", "T.04", "unknown"]),
        "condition",
        source_vocabularies=["src", "src2", "dst"],
        target_vocabularies="dst",
        where_mapping="domain_id = 'Condition' OR concept_id IS NULL",
    )

    assert result["concept_code"].iloc[0] == "T.01"
    assert result["concept_code"].iloc[1] == "T.04"
    assert result["concept_code"].iloc[2] == "T.04"
    assert pd.isna(result["concept_code"].iloc[3])
