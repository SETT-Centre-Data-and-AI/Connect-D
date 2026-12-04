from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from connectd.exceptions import (
    RowAlignmentError,
    TransformationInstructionError,
    VocabularyDomainError,
    VocabularyIntegrityError,
    VocabularySelectionError,
    VocabularyStandardError,
)
from connectd.omop.filtering import _where_positions
from connectd.omop.integrity import (
    _validate_mapping_columns,
)
from connectd.vocabulary import CONCEPT_FIELDS, read_vocabulary


@dataclass(frozen=True)
class ConceptGroup:
    prefix: str
    vocabulary_id: str | None = None


@dataclass(frozen=True)
class VocabularyMapping:
    path: Path
    source_vocabulary: str
    source_group: str
    groups: tuple[ConceptGroup, ...]
    source_faithful_groups: tuple[str, ...]
    standard_groups: tuple[str, ...]
    domain: str
    mapping_version: str
    terminology_version: str
    provenance: str
    vocabulary_paths: Mapping[str, Path] = field(default_factory=dict)
    inventory_only: bool = False
    mapping_edges: tuple[tuple[Path, str, str], ...] = ()


@dataclass(frozen=True)
class Concept:
    concept_id: int | None
    code: str
    name: str
    vocabulary_id: str
    domain: str
    validity_dates_verified: bool
    standard_concept: str

    ### Properties ###

    @property
    def standard(self) -> bool:
        return self.standard_concept == "S"


_NO_MATCHING_CONCEPT = Concept(0, "", "", "", "", False, "")


@dataclass(frozen=True)
class MappingRow:
    concepts: Mapping[str, Concept | None]
    relationship: str
    reason: str
    provisional: bool
    unavailable: frozenset[str] = frozenset()


def _code(value: object) -> str | None:
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Integral):
        return str(value)
    if isinstance(value, Real) and float(value).is_integer():
        return str(int(float(value)))
    return None


def _validity_date(value: str) -> date:
    if "/" in value:
        return datetime.strptime(value, "%d/%m/%Y").date()
    return date.fromisoformat(value)


def _mapping_csv(raw: bytes, path: Path) -> tuple[list[str], Iterator[dict[str, str]]]:
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        headers = reader.fieldnames or []
    except (UnicodeError, csv.Error) as error:
        raise VocabularyIntegrityError(
            f"{path}: invalid mapping CSV header or encoding. "
            "Supply a UTF-8 CSV with complete vocabulary headers."
        ) from error

    def records() -> Iterator[dict[str, str]]:
        try:
            yield from reader
        except csv.Error as error:
            raise VocabularyIntegrityError(
                f"{path}: invalid mapping CSV near line {reader.line_num}. "
                "Check the CSV quoting and field sizes."
            ) from error

    return list(headers), records()


class VocabularyResolver:
    """Resolve configured vocabulary/code pairs using local, reviewed resources."""

    def __init__(
        self,
        mappings: Mapping[str, VocabularyMapping],
        *,
        as_of: date | None = None,
    ) -> None:
        self.mappings = MappingProxyType(dict(mappings))
        self.as_of = date.today() if as_of is None else as_of
        self._rows: dict[str, list[MappingRow]] = {}
        self._hashes: dict[str, str] = {}
        self._concepts: dict[int, Concept] = {}
        self._codes: dict[tuple[str, str], Concept] = {}
        self._domains: dict[str, tuple[str, ...]] = {}
        self._matches: dict[str, dict[str, dict[str, list[MappingRow]]]] = {}

    ### Properties ###

    @property
    def mapping_versions(self) -> dict[str, str]:
        return {
            name: f"{self.mappings[name].mapping_version}; sha256={digest}"
            for name, digest in self._hashes.items()
        }

    @property
    def terminology_versions(self) -> dict[str, str]:
        return {name: self.mappings[name].terminology_version for name in self._rows}

    ### Public ###

    @classmethod
    def from_csv(
        cls,
        path: str | Path | Sequence[str | Path],
        target: str,
        *,
        domains: tuple[str, ...] = (),
    ) -> VocabularyResolver:
        """Bind a vocabulary inventory or registered code-to-code mapping."""
        if not isinstance(path, (str, Path)):
            if (
                not isinstance(path, Sequence)
                or not path
                or any(not isinstance(item, (str, Path)) for item in path)
            ):
                raise TransformationInstructionError(
                    "Provide a mapping path or a non-empty sequence of paths."
                    " Pass one CSV path or a non-empty sequence of CSV paths."
                ) from None
            paths = tuple(Path(item) for item in path)
            if len({item.resolve() for item in paths}) != len(paths):
                raise TransformationInstructionError(
                    "Vocabulary resource paths must be unique."
                    " Remove repeated paths from vocabulary_maps."
                ) from None
            resources = [cls.from_csv(item, target, domains=domains) for item in paths]
            if len(resources) == 1:
                return resources[0]
            specs = [resource.mappings[target] for resource in resources]
            if len({spec.inventory_only for spec in specs}) != 1:
                raise VocabularySelectionError(
                    "Combine vocabulary inventories with inventories or mapping "
                    "resources with mapping resources, not both."
                ) from None
            versions = "; ".join(
                f"{item.name}:sha256={resource._hashes[target]}"
                for item, resource in zip(paths, resources, strict=True)
            )
            digest = hashlib.sha256(
                "".join(resource._hashes[target] for resource in resources).encode()
            ).hexdigest()
            prefixes_by_key: dict[str, ConceptGroup] = {}
            paths_by_prefix: dict[str, Path] = {}
            for spec in specs:
                for group in spec.groups:
                    key = group.prefix.casefold()
                    existing = prefixes_by_key.get(key)
                    path_for_group = spec.vocabulary_paths[group.prefix]
                    if existing is not None and (
                        existing != group
                        or paths_by_prefix[existing.prefix] != path_for_group
                    ):
                        raise VocabularySelectionError(
                            f"Vocabulary prefix {group.prefix!r} refers to "
                            "inconsistent inventories across mapping resources."
                        ) from None
                    prefixes_by_key.setdefault(key, group)
                    paths_by_prefix.setdefault(group.prefix, path_for_group)
            groups = tuple(prefixes_by_key.values())
            mapping_edges = tuple(edge for spec in specs for edge in spec.mapping_edges)
            source_groups = tuple(dict.fromkeys(edge[1] for edge in mapping_edges))
            spec = VocabularyMapping(
                path=paths[0],
                source_vocabulary=(
                    "Vocabulary CSVs"
                    if specs[0].inventory_only
                    else "Registered code mappings"
                ),
                source_group=(
                    groups[0].prefix if specs[0].inventory_only else source_groups[0]
                ),
                groups=groups,
                source_faithful_groups=(
                    tuple(group.prefix for group in groups)
                    if specs[0].inventory_only
                    else source_groups
                ),
                standard_groups=tuple(
                    dict.fromkeys(
                        prefix
                        for mapping in specs
                        for prefix in mapping.standard_groups
                    )
                ),
                domain=domains[0] if len(domains) == 1 else "",
                mapping_version=f"csv-resources:{versions}",
                terminology_version=(
                    "Local vocabulary inventories"
                    if specs[0].inventory_only
                    else "See selected vocabulary inventories"
                ),
                provenance=f"Local vocabulary resources: {versions}",
                vocabulary_paths=paths_by_prefix,
                inventory_only=specs[0].inventory_only,
                mapping_edges=mapping_edges,
            )
            result = cls({target: spec})
            result._domains[target] = domains
            rows, matches = result._inventory_rows(target, spec)
            result._store_rows(
                target,
                rows,
                matches,
                digest if spec.inventory_only else result._inventory_digest(spec),
            )
            return result
        path = Path(path)
        from connectd.config import (
            PATH_MAPPING_REGISTRY,
            PATH_MAPPINGS,
            PATH_VOCABULARIES,
        )

        if not path.is_file():
            raise FileNotFoundError(f"Vocabulary or mapping CSV does not exist: {path}")
        is_mapping = path.parent.resolve() == PATH_MAPPINGS.resolve()
        if is_mapping:
            try:
                registry = json.loads(PATH_MAPPING_REGISTRY.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise VocabularyIntegrityError(
                    f"{PATH_MAPPING_REGISTRY}: invalid JSON mapping registry."
                ) from error
            if not isinstance(registry, dict):
                raise VocabularyIntegrityError(
                    f"{PATH_MAPPING_REGISTRY}: expected a JSON object."
                ) from None
            mappings = registry.get("mappings")
            if not isinstance(mappings, dict):
                raise VocabularyIntegrityError(
                    f"{PATH_MAPPING_REGISTRY}: expected a 'mappings' object."
                ) from None
            key = next(
                (
                    name
                    for name in mappings
                    if isinstance(name, str)
                    and Path(name).stem.casefold() == path.stem.casefold()
                ),
                None,
            )
            if key is None:
                raise VocabularySelectionError(
                    f"{path.name}: no mapping entry in {PATH_MAPPING_REGISTRY}."
                    " Register the endpoint vocabulary files and prefixes first."
                ) from None
            entry = mappings[key]
            if not isinstance(entry, dict):
                raise VocabularyIntegrityError(
                    f"{PATH_MAPPING_REGISTRY}: invalid mapping entry for {key!r}."
                ) from None
            has_vocabulary_list = "vocabularies" in entry
            has_legacy_endpoints = "source" in entry or "target" in entry
            if has_vocabulary_list and has_legacy_endpoints:
                raise VocabularyIntegrityError(
                    f"{PATH_MAPPING_REGISTRY}: mapping {key!r} mixes registry formats."
                ) from None
            if has_vocabulary_list:
                endpoints = entry["vocabularies"]
                if (
                    not isinstance(endpoints, list)
                    or len(endpoints) != 2
                    or any(not isinstance(endpoint, dict) for endpoint in endpoints)
                ):
                    raise VocabularyIntegrityError(
                        f"{PATH_MAPPING_REGISTRY}: mapping {key!r} requires exactly "
                        "two vocabulary endpoints."
                    ) from None
            else:
                endpoints = [entry.get("source"), entry.get("target")]
                if any(not isinstance(endpoint, dict) for endpoint in endpoints):
                    raise VocabularyIntegrityError(
                        f"{PATH_MAPPING_REGISTRY}: mapping {key!r} requires a "
                        "'vocabularies' list of two endpoints."
                    ) from None
            vocabulary_paths = {}
            prefixes = []
            for endpoint in endpoints:
                prefix = endpoint.get("prefix")
                vocabulary = endpoint.get("vocabulary")
                if (
                    not isinstance(prefix, str)
                    or not prefix.isidentifier()
                    or not isinstance(vocabulary, str)
                    or not vocabulary
                    or Path(vocabulary).name != vocabulary
                    or Path(vocabulary).suffix.casefold() != ".csv"
                ):
                    raise VocabularyIntegrityError(
                        f"{PATH_MAPPING_REGISTRY}: invalid endpoint for {key!r}."
                    ) from None
                if prefix.casefold() in {
                    existing.casefold() for existing in vocabulary_paths
                }:
                    raise VocabularyIntegrityError(
                        f"{PATH_MAPPING_REGISTRY}: duplicate mapping prefix {prefix!r}."
                    ) from None
                prefixes.append(prefix)
                vocabulary_path = PATH_VOCABULARIES / vocabulary
                if not vocabulary_path.is_file():
                    raise FileNotFoundError(
                        f"Vocabulary {vocabulary!r} referenced by {key!r} "
                        f"does not exist: {vocabulary_path}"
                    )
                vocabulary_paths[prefix] = vocabulary_path
            raw = path.read_bytes()
            headers, _ = _mapping_csv(raw, path)
            prefixes = _validate_mapping_columns(headers, path, tuple(vocabulary_paths))
            spec = VocabularyMapping(
                path=path,
                source_vocabulary=Path(vocabulary_paths[prefixes[0]]).stem,
                source_group=prefixes[0],
                groups=tuple(
                    ConceptGroup(prefix, Path(vocabulary_paths[prefix]).stem)
                    for prefix in prefixes
                ),
                source_faithful_groups=tuple(prefixes),
                standard_groups=(),
                domain=domains[0] if len(domains) == 1 else "",
                mapping_version=f"csv-sha256:{hashlib.sha256(raw).hexdigest()}",
                terminology_version="See selected vocabulary inventories",
                provenance=f"Local code mapping: {path.name}",
                vocabulary_paths=vocabulary_paths,
                mapping_edges=((path, prefixes[0], prefixes[1]),),
            )
        else:
            prefix = path.stem.casefold()
            raw = path.read_bytes()
            spec = VocabularyMapping(
                path=path,
                source_vocabulary=path.stem,
                source_group=prefix,
                groups=(ConceptGroup(prefix, path.stem),),
                source_faithful_groups=(prefix,),
                standard_groups=(),
                domain=domains[0] if len(domains) == 1 else "",
                mapping_version=f"csv-sha256:{hashlib.sha256(raw).hexdigest()}",
                terminology_version="Local vocabulary inventory",
                provenance=f"Local vocabulary CSV: {path.name}",
                vocabulary_paths={prefix: path},
                inventory_only=True,
            )
        result = cls({target: spec})
        result._domains[target] = domains
        if spec.inventory_only:
            rows, matches = result._inventory_rows(target, spec)
            result._store_rows(target, rows, matches, hashlib.sha256(raw).hexdigest())
        else:
            result.load(target)
        return result

    def load(self, target: str) -> None:
        if target in self._rows:
            return
        spec = self.mappings[target]
        if spec.vocabulary_paths:
            raw = spec.path.read_bytes()
            rows, matches = self._inventory_rows(target, spec)
            self._store_rows(target, rows, matches, hashlib.sha256(raw).hexdigest())
            return
        groups = {group.prefix: group for group in spec.groups}
        if (
            len(groups) != len(spec.groups)
            or spec.source_group not in groups
            or not set(spec.source_faithful_groups + spec.standard_groups)
            <= groups.keys()
        ):
            raise VocabularyIntegrityError(
                f"Invalid concept-group configuration for {target}."
                " Check the mapping headers and concept metadata against the source export."
            ) from None
        raw = spec.path.read_bytes()
        headers, records = _mapping_csv(raw, spec.path)
        _validate_mapping_columns(headers, spec.path, tuple(groups))
        rows: list[MappingRow] = []
        matches: dict[str, dict[str, list[MappingRow]]] = {
            prefix: {} for prefix in groups
        }
        for row in records:
            if None in row or any(value is None for value in row.values()):
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: malformed CSV record."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            target_ids = [
                row[f"{prefix}_concept_id"]
                for prefix in groups
                if prefix != spec.source_group
            ]
            has_target = any(target_ids)
            row.setdefault(
                "mapping_status",
                (
                    "provisional"
                    if any(value not in {"", "0"} for value in target_ids)
                    else (
                        "ready"
                        if has_target or row[f"{spec.source_group}_concept_id"]
                        else "unmapped"
                    )
                ),
            )
            row.setdefault(
                "mapping_relationship", "CSV supplied mapping; review not recorded"
            )
            row.setdefault(
                "mapping_reason",
                "Mapping supplied in CSV without row-level review metadata; validate before clinical use.",
            )
            if row["mapping_status"] == "pending":
                raise VocabularyIntegrityError(
                    f"{spec.path.name} is pending a verified Athena export. "
                    "Supply reviewed concept metadata before building OMOP tables."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            if row["mapping_status"] not in {"ready", "unmapped", "provisional"}:
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: invalid mapping_status."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            concepts = {
                prefix: self._concept(row, group, spec)
                for prefix, group in groups.items()
            }
            if any(
                row[f"{spec.source_group}_{field}"]
                for field in ("concept_id", "concept_code", "concept_name")
            ) and (
                not row[f"{spec.source_group}_concept_code"]
                or not row[f"{spec.source_group}_concept_name"]
            ):
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: source code/name is required."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            if not any(concepts.values()) and not (
                row["mapping_status"] == "unmapped"
                and row[f"{spec.source_group}_concept_code"]
                and row[f"{spec.source_group}_concept_name"]
            ):
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: at least one concept group is required."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            if not row["mapping_reason"] or not row["mapping_relationship"]:
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: mapping review/provenance is required."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            if row["mapping_status"] == "ready" and not any(concepts.values()):
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: ready mapping has no concepts."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            if row["mapping_status"] == "unmapped" and any(
                concept is not None
                for prefix, concept in concepts.items()
                if prefix != spec.source_group
            ):
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: unmapped row contains a target."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
            mapping_row = MappingRow(
                concepts,
                row["mapping_relationship"],
                row["mapping_reason"],
                row["mapping_status"] == "provisional",
                frozenset(
                    prefix for prefix in groups if not self._eligible(row, prefix, spec)
                ),
            )
            rows.append(mapping_row)
            for prefix in groups:
                value = row[f"{prefix}_concept_code"]
                if value:
                    matches[prefix].setdefault(value, []).append(mapping_row)
        if (
            not rows
            or spec.mapping_version in {"", "pending"}
            or spec.terminology_version in {"", "pending"}
            or not spec.provenance
        ):
            raise VocabularyIntegrityError(
                f"{spec.path.name}: pinned versions and provenance are required."
                " Check the mapping headers and concept metadata against the source export."
            ) from None
        self._store_rows(target, rows, matches, hashlib.sha256(raw).hexdigest())

    def validate_standard_targets(self, target: str) -> None:
        """Check the explicitly configured standard-group contract when requested."""
        self.load(target)
        for row in self._rows[target]:
            for prefix in self.mappings[target].standard_groups:
                concept = row.concepts.get(prefix)
                if (
                    concept is not None
                    and prefix not in row.unavailable
                    and concept.concept_id is not None
                    and concept.concept_id != 0
                    and (not concept.standard or not concept.validity_dates_verified)
                ):
                    raise VocabularyIntegrityError(
                        f"{prefix}: configured standard target is not standard "
                        "with verified validity dates."
                        " Check the mapping headers and concept metadata against the source export."
                    ) from None

    def resolve(
        self,
        values: pd.Series,
        target: str,
        *,
        source_vocabularies: str | Sequence[str],
        target_vocabularies: str | Sequence[str],
        enforce_standard_vocabularies: bool = False,
        allow_many: bool = False,
        where_mapping: str | None = None,
        _input_rows: pd.Index | None = None,
    ) -> pd.DataFrame:
        for name, value in (
            ("enforce_standard_vocabularies", enforce_standard_vocabularies),
            ("allow_many", allow_many),
        ):
            if type(value) is not bool:
                raise TransformationInstructionError(
                    f"{name} must be a bool."
                    " Check the helper arguments and source references."
                ) from None
        self.load(target)
        spec = self.mappings[target]
        groups = spec.groups
        sources = self._prefixes(source_vocabularies, groups, "source_vocabularies")
        targets = self._prefixes(target_vocabularies, groups, "target_vocabularies")
        domains = self._domains.get(target, (spec.domain,) if spec.domain else ())
        codes = values.map(_code).reset_index(drop=True)
        invalid_codes = values.notna().reset_index(drop=True) & codes.isna()
        input_rows = pd.RangeIndex(len(codes)) if _input_rows is None else _input_rows
        if (
            len(input_rows) != len(codes)
            or not pd.api.types.is_integer_dtype(input_rows.dtype)
            or input_rows.hasnans
            or input_rows.has_duplicates
            or (input_rows < 0).any()
        ):
            raise RowAlignmentError(
                "Input row positions must be unique non-negative integers."
                " Rebuild the affected rows from an unchanged source with matching lineage."
            ) from None
        resolved: dict[str | None, list[dict[str, object]]] = {}
        for code in codes.unique():
            matches: list[MappingRow | None] = [None]
            source_prefix = sources[0]
            for prefix in sources:
                matched = (
                    self._matches[target][prefix].get(code, [])
                    if code is not None
                    else []
                )
                if matched:
                    matches = list(matched)
                    source_prefix = prefix
                    break
            resolved[code] = []
            for row in matches:
                source_available = (
                    row is not None and source_prefix not in row.unavailable
                )
                source = (
                    row.concepts.get(source_prefix)
                    if row is not None and source_available
                    else None
                )
                selected = None
                priority = 3 * len(targets)
                if (
                    source is not None
                    and source.concept_id is not None
                    and source_prefix in targets
                    and (
                        not enforce_standard_vocabularies
                        or source.standard
                        or source.concept_id == 0
                    )
                ):
                    selected = source
                    priority = -1
                else:
                    for rank, prefix in enumerate(targets):
                        candidate = (
                            row.concepts.get(prefix)
                            if row is not None
                            and source_available
                            and prefix not in row.unavailable
                            else None
                        )
                        if candidate is None:
                            continue
                        # Keep non-standard fallbacks behind every standard candidate,
                        # but ahead of unknowns so failed enforcement remains explicit.
                        if (
                            enforce_standard_vocabularies
                            and candidate.concept_id is not None
                            and not candidate.standard
                            and candidate.concept_id != 0
                        ):
                            rank += len(targets)
                        elif candidate.concept_id is None:
                            rank += 2 * len(targets)
                        if rank < priority:
                            selected = candidate
                            priority = rank
                if selected:
                    outcome = (
                        "unmapped"
                        if selected.concept_id is None
                        else (
                            "mapped_to_zero"
                            if selected.concept_id == 0
                            else (
                                "standard"
                                if selected.standard
                                else "permitted_non_standard"
                            )
                        )
                    )
                elif code is None:
                    outcome = "missing"
                else:
                    outcome = "unmapped"
                resolved[code].append(
                    {
                        "source_value": code,
                        "_target_priority": priority,
                        "source_concept_id": source.concept_id if source else pd.NA,
                        "concept_id": selected.concept_id if selected else pd.NA,
                        "concept_code": (selected.code or pd.NA) if selected else pd.NA,
                        "concept_name": (selected.name or pd.NA) if selected else pd.NA,
                        "domain_id": (selected.domain or pd.NA) if selected else pd.NA,
                        "vocabulary_id": (
                            (selected.vocabulary_id or pd.NA) if selected else pd.NA
                        ),
                        "standard_concept": (
                            selected.standard_concept if selected else pd.NA
                        ),
                        "outcome": outcome,
                        "reason": row.reason if row else "No reviewed source mapping.",
                        "provisional": (
                            row.provisional and (selected is None or selected != source)
                            if row
                            else False
                        ),
                        "source_validity_unverified": (
                            source is not None
                            and source.concept_id is not None
                            and source.concept_id != 0
                            and not source.validity_dates_verified
                        ),
                    }
                )
        result = pd.DataFrame(
            [
                {"input_row": input_rows[position], **mapping}
                for position, code in enumerate(codes)
                for mapping in resolved[code]
            ],
            columns=(
                "input_row",
                "_target_priority",
                "source_value",
                "source_concept_id",
                "concept_id",
                "concept_code",
                "concept_name",
                "domain_id",
                "vocabulary_id",
                "standard_concept",
                "outcome",
                "reason",
                "provisional",
                "source_validity_unverified",
            ),
        )
        if invalid_codes.any():
            invalid_values = {
                input_rows[position]: str(values.iloc[position])
                for position in range(len(values))
                if invalid_codes.iloc[position]
            }
            invalid = result["input_row"].isin(invalid_values)
            result.loc[invalid, "source_value"] = result.loc[invalid, "input_row"].map(
                invalid_values
            )
            result.loc[invalid, "outcome"] = "unmapped"
            result.loc[invalid, "reason"] = (
                "Source value is not a string or integer vocabulary code."
            )
        result = result.astype(
            {
                "input_row": "int64",
                "source_value": "string",
                "source_concept_id": "Int64",
                "concept_id": "Int64",
                "concept_code": "string",
                "concept_name": "string",
                "domain_id": "string",
                "vocabulary_id": "string",
                "standard_concept": "string",
                "outcome": "string",
                "reason": "string",
                "provisional": "bool",
                "source_validity_unverified": "bool",
            }
        )
        result = result.iloc[
            _where_positions(result, where_mapping, context=f"mapping {target}")
        ]
        if not result.empty:
            priority = result.groupby("input_row")["_target_priority"].transform("min")
            result = result.loc[result["_target_priority"].eq(priority)]
        result = result.drop_duplicates(
            ["input_row", "vocabulary_id", "concept_id"], keep="first"
        )
        if not allow_many:
            result = result.drop_duplicates("input_row", keep="first")
        for row in result.itertuples(index=False):
            if pd.isna(row.concept_id) or row.concept_id == 0:
                continue
            if domains and row.domain_id not in domains:
                raise VocabularyDomainError(
                    f"{target}: expected domain in {domains!r}, got {row.domain_id!r}."
                    " Filter with where_mapping using domain_id before establishing rows, or use the correct destination table; filters do not route rows automatically."
                ) from None
            if enforce_standard_vocabularies and row.standard_concept != "S":
                raise VocabularyStandardError(
                    f"{target}: selected concept {row.concept_id} is not standard (S)."
                    " Supply an allowed mapping to a concept whose standard_concept flag is S."
                ) from None
        return result.drop(columns="_target_priority").reset_index(drop=True)

    ### Support ###

    def _concept(
        self, row: dict[str, str], group: ConceptGroup, spec: VocabularyMapping
    ) -> Concept | None:
        values = {field: row[f"{group.prefix}_{field}"] for field in CONCEPT_FIELDS}
        identifier = values["concept_id"]
        self._eligible(row, group.prefix, spec)
        if identifier == "":
            return None
        if not identifier.isdecimal() or not 0 <= int(identifier) <= 2**31 - 1:
            raise VocabularyIntegrityError(
                f"Invalid OMOP concept ID {identifier!r}."
                " Check the mapping headers and concept metadata against the source export."
            ) from None
        is_zero = int(identifier) == 0
        for field_name in (
            "concept_code",
            "concept_name",
            "vocabulary_id",
            "domain_id",
        ):
            if not is_zero and not values[field_name]:
                raise VocabularyIntegrityError(
                    f"{group.prefix}: missing {field_name}."
                    " Check the mapping headers and concept metadata against the source export."
                ) from None
        if (
            not is_zero
            and group.vocabulary_id
            and values["vocabulary_id"] != group.vocabulary_id
        ):
            raise VocabularyIntegrityError(
                f"{group.prefix}: unexpected vocabulary ID."
                " Check the mapping headers and concept metadata against the source export."
            ) from None
        validity_dates_verified = bool(
            values["valid_start_date"] or values["valid_end_date"]
        )
        if (
            not validity_dates_verified
            and group.prefix
            not in (
                {source_prefix for _, source_prefix, _ in spec.mapping_edges}
                or {spec.source_group}
            )
            and not is_zero
        ):
            raise VocabularyIntegrityError(
                f"{group.prefix}: target validity dates are required."
                " Check the mapping headers and concept metadata against the source export."
            ) from None
        concept = Concept(
            int(identifier),
            values["concept_code"],
            values["concept_name"],
            values["vocabulary_id"],
            values["domain_id"],
            validity_dates_verified,
            values["standard_concept"],
        )
        return concept

    def _eligible(
        self, row: dict[str, str], prefix: str, spec: VocabularyMapping
    ) -> bool:
        if row[f"{prefix}_standard_concept"] not in {"", "S", "C"}:
            raise VocabularyIntegrityError(
                f"{prefix}: invalid standard_concept flag."
            ) from None
        reason = row[f"{prefix}_invalid_reason"]
        if reason not in {"", "D", "U"}:
            raise VocabularyIntegrityError(
                f"{prefix}: invalid invalid_reason flag."
            ) from None
        start = row[f"{prefix}_valid_start_date"]
        end = row[f"{prefix}_valid_end_date"]
        eligible = not reason
        if start or end:
            try:
                first, last = _validity_date(start), _validity_date(end)
            except ValueError as error:
                raise VocabularyIntegrityError(
                    f"{spec.path.name}: {prefix} concept {row[f'{prefix}_concept_id']} has "
                    "invalid validity dates. Supply complete ISO, compact Athena "
                    "or DD/MM/YYYY dates."
                ) from error
            if first > last:
                raise VocabularyIntegrityError(
                    f"{prefix}: reversed validity dates."
                ) from None
            eligible = eligible and first <= self.as_of <= last
        return eligible

    def _inventory_rows(
        self, target: str, spec: VocabularyMapping
    ) -> tuple[list[MappingRow], dict[str, dict[str, list[MappingRow]]]]:
        rows: list[MappingRow] = []
        matches: dict[str, dict[str, list[MappingRow]]] = {
            group.prefix: {} for group in spec.groups
        }
        concepts_by_group: dict[str, dict[str, Concept]] = {}
        unavailable_by_group: dict[str, set[str]] = {}
        for group in spec.groups:
            path = spec.vocabulary_paths[group.prefix]
            frame = read_vocabulary(path)
            if frame["concept_code"].eq("").any():
                raise VocabularyIntegrityError(
                    f"{path.name}: concept_code values must not be blank."
                ) from None
            duplicated = frame["concept_code"].duplicated(keep=False)
            if duplicated.any():
                codes = frame.loc[duplicated, "concept_code"].drop_duplicates().tolist()
                raise VocabularyIntegrityError(
                    f"{path.name}: duplicate concept_code values: {codes}."
                ) from None
            concepts = {}
            unavailable = set()
            for record in frame.to_dict("records"):
                values = {
                    field: str(record.get(field, ""))
                    for field in (*CONCEPT_FIELDS, "concept_class_id")
                }
                identifier = values["concept_id"]
                if identifier and (
                    not identifier.isdecimal() or not 0 <= int(identifier) <= 2**31 - 1
                ):
                    raise VocabularyIntegrityError(
                        f"{path.name}: invalid OMOP concept ID {identifier!r}."
                    ) from None
                if identifier and int(identifier) != 0:
                    missing = [
                        field
                        for field in ("concept_name", "vocabulary_id", "domain_id")
                        if not values[field]
                    ]
                    if missing:
                        raise VocabularyIntegrityError(
                            f"{path.name}: concept {identifier} is missing "
                            f"metadata fields {missing}."
                        ) from None
                vocabulary_id = (
                    values["vocabulary_id"] or group.vocabulary_id or group.prefix
                )
                concept = Concept(
                    int(identifier) if identifier else None,
                    values["concept_code"],
                    values["concept_name"],
                    vocabulary_id,
                    values["domain_id"],
                    bool(values["valid_start_date"] or values["valid_end_date"]),
                    values["standard_concept"],
                )
                prefixed = {
                    f"{group.prefix}_{field}": value for field, value in values.items()
                }
                eligibility_spec = (
                    replace(spec, source_group=group.prefix)
                    if spec.inventory_only
                    else spec
                )
                if not self._eligible(prefixed, group.prefix, eligibility_spec):
                    unavailable.add(concept.code)
                concepts[concept.code] = concept
            concepts_by_group[group.prefix] = concepts
            unavailable_by_group[group.prefix] = unavailable

        if spec.inventory_only:
            for group in spec.groups:
                prefix = group.prefix
                for code, concept in concepts_by_group[prefix].items():
                    row = MappingRow(
                        {prefix: concept},
                        "Vocabulary inventory",
                        "Concept loaded from its vocabulary inventory.",
                        False,
                        frozenset(
                            {prefix} if code in unavailable_by_group[prefix] else ()
                        ),
                    )
                    rows.append(row)
                    matches[prefix].setdefault(code, []).append(row)
            return rows, matches

        edge_definitions = spec.mapping_edges or (
            (spec.path, spec.groups[0].prefix, spec.groups[1].prefix)
            if len(spec.groups) == 2
            else ()
        )
        if not edge_definitions:
            raise VocabularyIntegrityError(
                f"{spec.path.name}: a mapping requires source and target vocabularies."
            ) from None
        source_groups = tuple(
            dict.fromkeys(source for _, source, _ in edge_definitions)
        )
        target_groups = tuple(
            dict.fromkeys(target for _, _, target in edge_definitions)
        )
        edges: dict[tuple[str, str], list[tuple[str, str, dict[str, str]]]] = {}
        mapped_targets: dict[str, set[str]] = {
            prefix: set() for prefix in target_groups
        }
        for mapping_path, source_prefix, target_prefix in edge_definitions:
            if (
                source_prefix not in concepts_by_group
                or target_prefix not in concepts_by_group
            ):
                raise VocabularyIntegrityError(
                    f"{mapping_path.name}: mapping endpoints are not registered."
                ) from None
            headers, records = _mapping_csv(mapping_path.read_bytes(), mapping_path)
            _validate_mapping_columns(
                headers, mapping_path, (source_prefix, target_prefix)
            )
            for record in records:
                if None in record or any(value is None for value in record.values()):
                    raise VocabularyIntegrityError(
                        f"{mapping_path.name}: malformed CSV record."
                    ) from None
                source_code = record[f"{source_prefix}_concept_code"]
                target_code = record[f"{target_prefix}_concept_code"]
                if not source_code or not target_code:
                    raise VocabularyIntegrityError(
                        f"{mapping_path.name}: mapping edges require both concept codes."
                    ) from None
                if source_code not in concepts_by_group[source_prefix]:
                    raise VocabularyIntegrityError(
                        f"{mapping_path.name}: source code {source_code!r} is absent "
                        f"from {spec.vocabulary_paths[source_prefix].name}."
                    ) from None
                if (
                    target_code != "0"
                    and target_code not in concepts_by_group[target_prefix]
                ):
                    raise VocabularyIntegrityError(
                        f"{mapping_path.name}: target code {target_code!r} is absent "
                        f"from {spec.vocabulary_paths[target_prefix].name}."
                    ) from None
                edges.setdefault((source_prefix, source_code), []).append(
                    (target_prefix, target_code, record)
                )
                mapped_targets[target_prefix].add(target_code)

        for source_prefix in source_groups:
            for code, source_concept in concepts_by_group[source_prefix].items():
                links = edges.get((source_prefix, code), [])
                if not links:
                    links = [("", "", {})]
                for target_prefix, target_code, record in links:
                    concepts: dict[str, Concept | None] = {
                        source_prefix: source_concept,
                    }
                    if target_prefix and target_code:
                        concepts[target_prefix] = (
                            _NO_MATCHING_CONCEPT
                            if target_code == "0"
                            else concepts_by_group[target_prefix][target_code]
                        )
                    status = record.get("mapping_status", "ready")
                    if status not in {"ready", "unmapped", "provisional"}:
                        raise VocabularyIntegrityError(
                            f"{spec.path.name}: invalid mapping_status {status!r}."
                        ) from None
                    mapping_row = MappingRow(
                        concepts,
                        record.get("mapping_relationship", "Maps to"),
                        record.get(
                            "mapping_reason",
                            "Concept-code mapping supplied in the registered mapping CSV.",
                        ),
                        status == "provisional",
                        frozenset(
                            prefix
                            for prefix, value in (
                                (source_prefix, code),
                                (target_prefix, target_code),
                            )
                            if prefix
                            and value
                            and value in unavailable_by_group[prefix]
                        ),
                    )
                    rows.append(mapping_row)
                    matches[source_prefix].setdefault(code, []).append(mapping_row)
                    if target_prefix and target_code:
                        matches[target_prefix].setdefault(target_code, []).append(
                            mapping_row
                        )

        for target_prefix in target_groups:
            for code, concept in concepts_by_group[target_prefix].items():
                if (
                    code in mapped_targets[target_prefix]
                    or code in matches[target_prefix]
                ):
                    continue
                row = MappingRow(
                    {target_prefix: concept},
                    "Vocabulary inventory",
                    "Concept loaded from its vocabulary inventory; no mapping edge exists.",
                    False,
                    frozenset(
                        {target_prefix}
                        if code in unavailable_by_group[target_prefix]
                        else ()
                    ),
                )
                rows.append(row)
                matches[target_prefix].setdefault(code, []).append(row)
        return rows, matches

    @staticmethod
    def _inventory_digest(spec: VocabularyMapping) -> str:
        digest = hashlib.sha256()
        for prefix, path in sorted(spec.vocabulary_paths.items()):
            digest.update(prefix.casefold().encode("utf-8"))
            digest.update(path.read_bytes())
        for path, source_prefix, target_prefix in spec.mapping_edges:
            digest.update(source_prefix.casefold().encode("utf-8"))
            digest.update(target_prefix.casefold().encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def _store_rows(
        self,
        target: str,
        rows: list[MappingRow],
        matches: dict[str, dict[str, list[MappingRow]]],
        digest: str,
    ) -> None:
        concepts_by_id = self._concepts.copy()
        concepts_by_code = self._codes.copy()
        for mapping_row in rows:
            for prefix, concept in mapping_row.concepts.items():
                if (
                    concept is None
                    or concept.concept_id is None
                    or concept.concept_id == 0
                ):
                    continue
                if (
                    concept.concept_id in concepts_by_id
                    and concepts_by_id[concept.concept_id] != concept
                ):
                    raise VocabularyIntegrityError(
                        f"Inconsistent metadata for concept {concept.concept_id}."
                        " Check the mapping headers and concept metadata against the source export."
                    ) from None
                concepts_by_id[concept.concept_id] = concept
                if prefix in mapping_row.unavailable:
                    continue
                key = (concept.vocabulary_id, concept.code)
                if key in concepts_by_code and concepts_by_code[key] != concept:
                    raise VocabularyIntegrityError(
                        "Vocabulary/code pair has inconsistent concept IDs."
                        " Check the mapping headers and concept metadata against the source export."
                    ) from None
                concepts_by_code[key] = concept
        self._concepts = concepts_by_id
        self._codes = concepts_by_code
        self._rows[target] = rows
        self._hashes[target] = digest
        self._matches[target] = matches

    @staticmethod
    def _prefixes(
        values: str | Sequence[str], groups: tuple[ConceptGroup, ...], option: str
    ) -> tuple[str, ...]:
        available: dict[str, str] = {}
        for group in groups:
            for name in (group.prefix, group.vocabulary_id):
                if name:
                    previous = available.setdefault(name.casefold(), group.prefix)
                    if previous != group.prefix:
                        raise VocabularySelectionError(
                            f"Ambiguous vocabulary selector {name!r}."
                            " Use a mapping prefix instead."
                        ) from None
        if len({group.prefix.casefold() for group in groups}) != len(groups):
            raise VocabularySelectionError(
                f"Ambiguous case-insensitive mapping group prefixes: "
                f"{tuple(group.prefix for group in groups)!r}."
            ) from None
        message = (
            f"{option} must contain unique existing vocabulary names or mapping "
            f"prefixes (case-insensitive); available: "
            f"{tuple(group.prefix for group in groups)!r}."
        )
        if values is None or not isinstance(values, (str, Sequence)):
            raise VocabularySelectionError(message) from None
        prefixes = (values,) if isinstance(values, str) else tuple(values)
        if not prefixes or any(not isinstance(prefix, str) for prefix in prefixes):
            raise VocabularySelectionError(message) from None
        normalized = tuple(prefix.casefold() for prefix in prefixes)
        if (
            len(set(normalized)) != len(normalized)
            or not set(normalized) <= available.keys()
        ):
            raise VocabularySelectionError(message) from None
        return tuple(available[prefix] for prefix in normalized)
