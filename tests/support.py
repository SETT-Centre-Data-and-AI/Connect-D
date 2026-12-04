import csv
import json
from pathlib import Path

import pandas as pd
from valediction.dictionary.importing import import_dictionary

from connectd import config
from connectd.dataset import Dataset
from connectd.synthetic import create_synthetic_dataset as _create_synthetic_dataset
from connectd.vocabulary import AUXILIARY_FIELDS, CONCEPT_FIELDS


def create_missing_test_resources() -> tuple[Path, ...]:
    """Create minimal test resources for unbundled vocabularies used by sample data."""
    registry = json.loads(config.PATH_VOCABULARY_LOG.read_text(encoding="utf-8"))
    missing_vocabularies = {
        filename: config.PATH_VOCABULARIES / filename
        for filename, publishable in registry["vocabulary_files"].items()
        if not publishable and not (config.PATH_VOCABULARIES / filename).is_file()
    }
    missing_mappings = {
        filename: config.PATH_MAPPINGS / filename
        for filename, publishable in registry["mapping_files"].items()
        if not publishable and not (config.PATH_MAPPINGS / filename).is_file()
    }
    rows_by_file: dict[str, dict[str, dict[str, str]]] = {
        filename: {} for filename in missing_vocabularies
    }

    for table in import_dictionary(config.PATH_CURRENT_DICTIONARY):
        frame = pd.read_csv(config.PATH_SYNTHETIC / f"{table.name}.csv", dtype="string")
        for column in table:
            if not column.vocabulary or column.enumerations:
                continue
            column_name = column.name.upper()
            for vocabulary_name in column.vocabulary:
                filename = config.VOCABULARY_MAP[vocabulary_name].path.name
                if filename not in missing_vocabularies:
                    continue
                for row in frame.to_dict("records"):
                    code = row[column_name]
                    if pd.isna(code) or not code:
                        continue
                    records = rows_by_file[filename]
                    concept = records.setdefault(
                        str(code),
                        _test_concept(
                            filename,
                            str(code),
                            sum(len(items) for items in rows_by_file.values()) + 1,
                            row,
                        ),
                    )
                    for field, value in _test_concept_metadata(filename, row).items():
                        if concept[field] and concept[field] != value:
                            raise ValueError(
                                f"Conflicting synthetic metadata for "
                                f"{filename} code {code!r}: {field}."
                            )
                        concept[field] = value

    generated: list[Path] = []
    for filename, path in missing_vocabularies.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=(*CONCEPT_FIELDS, *AUXILIARY_FIELDS)
            )
            writer.writeheader()
            writer.writerows(rows_by_file[filename].values())
        generated.append(path)

    for filename, path in missing_mappings.items():
        endpoints = registry["mappings"][filename]["vocabularies"]
        fieldnames = [
            *(f"{endpoint['prefix']}_concept_code" for endpoint in endpoints),
            "mapping_status",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(fieldnames)
        generated.append(path)
    return tuple(generated)


def _test_concept(
    filename: str, code: str, index: int, row: dict[str, object]
) -> dict[str, str]:
    vocabulary_id = Path(filename).stem.removeprefix("DIAGNOSIS_")
    concept = dict.fromkeys((*CONCEPT_FIELDS, *AUXILIARY_FIELDS), "")
    concept.update(
        concept_code=code,
        concept_name=f"Synthetic test concept {index}",
        concept_id=str(1_000_000_000 + index),
        vocabulary_id=vocabulary_id,
        valid_start_date="20000101",
        valid_end_date="20991231",
    )
    concept.update(_test_concept_metadata(filename, row))
    return concept


def _test_concept_metadata(filename: str, row: dict[str, object]) -> dict[str, str]:
    if filename == "BNF.csv":
        level = row.get("MEDICATION_LEVEL")
        code_level = {"I": "chemical_substance", "P": "product"}.get(level)
        if code_level is None:
            raise ValueError(f"Unknown synthetic BNF medication level: {level!r}.")
        return {"domain_id": "Drug", "code_level": code_level}
    if filename == "DMD.csv":
        level = row.get("MEDICATION_LEVEL")
        concept_class = {"I": "Ingredient", "P": "Clinical Drug"}.get(level)
        if concept_class is None:
            raise ValueError(f"Unknown synthetic dm+d medication level: {level!r}.")
        return {"domain_id": "Drug", "concept_class_id": concept_class}
    domain_id = {
        "DIAGNOSIS_ICD10.csv": "Condition",
        "DIAGNOSIS_ICD10CM.csv": "Condition",
        "DIAGNOSIS_SNOMED.csv": "Condition",
        "LOINC.csv": "Measurement",
        "UCUM.csv": "Unit",
    }.get(filename)
    if domain_id is not None:
        return {"domain_id": domain_id}
    return {}


class LocalMappingRegistry:
    def __init__(self, root: Path, monkeypatch) -> None:
        self.mapping_path = root / "mappings"
        self.vocabulary_path = root / "vocabularies"
        self.mapping_path.mkdir()
        self.vocabulary_path.mkdir()
        self.registry_path = self.mapping_path / "mappings.json"
        self._mappings = {}
        self._inventory_paths = {}
        monkeypatch.setattr(config, "PATH_MAPPINGS", self.mapping_path)
        monkeypatch.setattr(config, "PATH_VOCABULARIES", self.vocabulary_path)
        monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", self.registry_path)
        self._write_registry()

    def register(
        self,
        path: str | Path,
        source_prefix: str,
        target_prefix: str,
        rows: list[dict[str, str]],
    ) -> Path:
        inventories = {}
        for prefix in (source_prefix, target_prefix):
            concepts = {}
            vocabulary_id = next(
                (
                    row.get(f"{prefix}_vocabulary_id", "")
                    for row in rows
                    if row.get(f"{prefix}_vocabulary_id", "")
                ),
                prefix.upper(),
            )
            filename = f"{prefix}_{vocabulary_id}.csv"
            inventory_path = self.vocabulary_path / filename
            if inventory_path.exists():
                with inventory_path.open(newline="", encoding="utf-8-sig") as stream:
                    for concept in csv.DictReader(stream):
                        concepts[concept["concept_code"]] = concept
            for row in rows:
                concept = {
                    field: row.get(f"{prefix}_{field}", "") for field in CONCEPT_FIELDS
                }
                code = concept["concept_code"]
                if code and not (
                    prefix == target_prefix and row.get(f"{prefix}_concept_id") == "0"
                ):
                    previous = concepts.get(code)
                    if previous is not None and previous != concept:
                        raise ValueError(
                            f"Conflicting {prefix} vocabulary rows for {code!r}."
                        )
                    concepts[code] = concept
            records = list(concepts.values())
            with inventory_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=CONCEPT_FIELDS)
                writer.writeheader()
                writer.writerows(records)
            inventories[prefix] = filename
            self._inventory_paths[(prefix, vocabulary_id)] = inventory_path

        mapping_path = self.mapping_path / Path(path).name
        edge_fields = (
            f"{source_prefix}_concept_code",
            f"{target_prefix}_concept_code",
            "mapping_status",
        )
        edges = []
        seen_edges = set()
        for row in rows:
            source_code = row.get(f"{source_prefix}_concept_code", "")
            target_id = row.get(f"{target_prefix}_concept_id", "")
            target_code = (
                "0"
                if target_id == "0"
                else row.get(f"{target_prefix}_concept_code", "")
            )
            edge = (source_code, target_code)
            if source_code and target_code and edge not in seen_edges:
                seen_edges.add(edge)
                edges.append(
                    {
                        edge_fields[0]: source_code,
                        edge_fields[1]: target_code,
                        "mapping_status": row.get("mapping_status") or "ready",
                    }
                )
        with mapping_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=edge_fields)
            writer.writeheader()
            writer.writerows(edges)

        self._mappings[mapping_path.name] = {
            "vocabularies": [
                {"prefix": source_prefix, "vocabulary": inventories[source_prefix]},
                {"prefix": target_prefix, "vocabulary": inventories[target_prefix]},
            ]
        }
        self._write_registry()
        return mapping_path

    def inventory(self, prefix: str, vocabulary_id: str) -> Path:
        return self._inventory_paths[(prefix, vocabulary_id)]

    def add_concept(
        self, prefix: str, vocabulary_id: str, concept: dict[str, str]
    ) -> None:
        path = self.inventory(prefix, vocabulary_id)
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        rows = [row for row in rows if row["concept_code"] != concept["concept_code"]]
        rows.append(concept)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CONCEPT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def add_edge(
        path: Path, source_prefix: str, target_prefix: str, source: str, target: str
    ) -> None:
        fields = (
            f"{source_prefix}_concept_code",
            f"{target_prefix}_concept_code",
            "mapping_status",
        )
        with path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(
                dict(zip(fields, (source, target, "ready"), strict=True))
            )

    def _write_registry(self) -> None:
        self.registry_path.write_text(
            json.dumps({"mappings": self._mappings}), encoding="utf-8"
        )


def create_synthetic_dataset(import_data: bool = True) -> Dataset:
    return _create_synthetic_dataset(import_data=import_data)
