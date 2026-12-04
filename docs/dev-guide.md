# Developer Guide (Draft Placeholder)

This draft preserves detailed implementation and resource-reference material from the former OMOP schema guide. It is not yet a curated developer guide; the user-facing overview is in [Reusable OMOP Transformation Toolkit](omop-transformation-guide.md).

## Column API reference

Call these on `builder.<table>.<column>`. Arguments without defaults are required. `copy_from` options are keyword-only; the other helpers retain their existing positional arguments, with options after `*` passed by keyword.

| Method | Arguments | Purpose |
| --- | --- | --- |
| `save_decode` | `source_keys=None, *, source_table=None` | Establish/return primary-key IDs and optionally register a scalar/composite source-key decode. Repeated calls can register keys from additional sources. Returns a Series. |
| `decode_from` | `source_keys, table, *, allow_nulls=False`, shared filters | Look up existing parent IDs, with source keys first. Null keys require explicit opt-in; unresolved non-null keys raise. |
| `fill_with` | `value`, shared filters | Fill established rows with a string, integer, float or null; no new rows. |
| `construct_datetime_from` | `year_column, month_column=None, day_column=None, *, year_fallback=None, month_fallback=None, day_fallback=None`, shared filters | Construct date/datetime values with explicit missing-component fallbacks. |
| `map_from` | `source_column, *, vocabulary_maps, source_vocabularies, target_vocabularies, target_column="concept_id", enforce_standard_vocabularies=None, allow_many=False, where_mapping=None`, shared filters | Resolve vocabulary concepts; optionally assign code/name or expand mappings. Returns a resolution DataFrame. |
| `copy_from` | `source_columns, *, strip_time=False, unique_only=False, separator=None, null_fallback=None, null_policy="fail"`, shared filters | Copy a string source reference, extract its date, establish unique entities, or combine a sequence of source references. |

Shared filters are `where_source_table=None` (one name or a non-empty list/tuple), `where_source=None` (raw-source SQL) and `where_omop=None` (existing-target SQL). They are keyword-only. `save_decode` has no shared filters. Unique copy mode rejects filters. `where_mapping` is exclusive to vocabulary mapping.

### copy_from modes

`source_columns` accepts a string or a non-empty sequence of strings. A one-element sequence still uses combination mode. `strip_time` and `unique_only` require actual booleans. Invalid option combinations raise `TransformationInstructionError` before source reads or writes, including for empty data. There are no public `transform` or `transforms` callback arguments.

| Input/mode | Allowed options | Restrictions |
| --- | --- | --- |
| String, ordinary copy | `null_fallback`, shared filters | `separator=None`, `null_policy="fail"`; schema conversion remains automatic. |
| String, `strip_time=True` | Shared filters | Date destination only; no `unique_only`, separator, null fallback or non-default null policy. |
| String, `unique_only=True` | None beyond `unique_only` | Initial whole-table entity construction only; no strip-time, separator, null fallback, filters or non-default null policy. |
| Sequence, combine | `separator`, `null_policy`, shared filters | No strip-time, unique-only or null fallback. All references belong to one source table. `separator=None` means `""`. |

```python
builder.person.year_of_birth.copy_from("demographics.year_of_birth")
builder.visit_occurrence.visit_start_date.copy_from(
    "inpatient_spells.date_of_admission", strip_time=True
)
builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
builder.person.person_source_value.copy_from(
    ["demographics.sde", "demographics.patient_id"], separator="-"
)
```

Migration: `build_decode` becomes `save_decode`, `build_from_decode` becomes `decode_from`, `build_by_fill` becomes `fill_with`, `build_from_datetime_parts` becomes `construct_datetime_from`, and `build_from_column_translate` becomes `map_from`. Replace `build_from_column_copy(source_column=...)` with `copy_from(source_columns=...)`; unique and strip-time helpers become its respective flags, and `build_from_columns_combine(columns, sep)` becomes `copy_from(columns, separator=sep)`. Remove callback arguments; custom preprocessing is not part of this public API.

## Guided exceptions

OMOP validation and transformation failures use custom exceptions imported directly from `connectd.exceptions`, never from either package's `__init__.py`. They follow `DatasetNotValidatedError`: a helpful default message, an optional message override, and `.message` matching `str(error)`. `OMOPError` is their common base. They do **not** subclass `ValueError`, `TypeError`, `RuntimeError` or `KeyError`; update handlers that previously caught those built-in types.

| Category | Meaning and recovery |
|---|---|
| `TransformationInstructionError` | Correct helper arguments, source references or unsupported operations. |
| `TransformationStateError` | Fix build order; restart an unfinished table or create a new Builder. Subclass of `TransformationInstructionError`. |
| `RowAlignmentError` | Rebuild inconsistent source/target rows and lineage. Subclass of `TransformationInstructionError`. |
| `DecodeError` | Match the parent decode's key names/order, or declare differing names with `key_aliases` in `decode_from()`. Subclass of `TransformationInstructionError`. |
| `NullDecodeKeyError` | Repair required keys, or opt into `allow_nulls=True` on `decode_from()` for optional links. Subclass of `DecodeError`. |
| `UnresolvedDecodeKeyError` | Build missing parent entities/decodes; null tolerance does not fix non-null unknown keys. Subclass of `DecodeError`. |
| `SQLFilterError` | Correct SQL and available columns: `where_source` uses raw data, `where_omop` uses existing target rows, and `where_mapping` uses mapping metadata such as `domain_id`. Subclass of `TransformationInstructionError`. |
| `ColumnConversionError` | A strict internal conversion or generated-ID range failed; working-cell data errors are Issues instead. |
| `OMOPSchemaError` | Correct the CDM version, schema definition or explicit table/column lookup. |
| `VocabularyError` | Parent for the vocabulary-specific errors below. |
| `VocabularyIntegrityError` | Repair pairwise CSV headers, metadata, validity dates or conflicting concepts. |
| `VocabularySelectionError` | Use unique existing mapping prefixes; selectors are case-insensitive. |
| `VocabularyDomainError` | Select eligible concepts or the correct destination; filters do not route between tables. |
| `VocabularyStandardError` | Supply an allowed mapping to a concept flagged `S`. |
| `AthenaImportError` | Correct Athena import instructions or export table contents. |

```python
from connectd.exceptions import (
    NullDecodeKeyError,
    TransformationStateError,
    VocabularyError,
)

try:
    builder.person.location_id.decode_from(
        "demographics.lsoa", table="location"
    )
except NullDecodeKeyError as error:
    print(error.message)  # opt into nullable links only when appropriate
```

In particular, filtering established whole-table rows raises `TransformationStateError` with instructions to restart and build the filtered concept column **first**, then decode/copy other columns, or to use staged rowsets. No rows or validation rules change as a result of these exception types.

Caught configuration/parser errors are explicitly chained with `raise ... from error`, so `error.__cause__` retains the original SQLite or CSV failure. Direct validation guards use `from None` to suppress unrelated active exceptions. Filesystem/archive errors remain native, including `FileNotFoundError`, `PermissionError`, `NotADirectoryError`, `FileExistsError` and `BadZipFile`. Python call-signature errors remain native too. Dynamic unknown attributes still raise chained `AttributeError`, preserving `hasattr()` and notebook introspection. The existing `DatasetNotValidatedError` remains separate and unchanged.

## Builder objects

```python
from connectd.omop import Builder, OMOPTable, OMOPColumn

builder = Builder(dataset)
person = builder.person                 # also builder["person"]
year = person.year_of_birth              # also person["year_of_birth"]
year.copy_from("demographics.year_of_birth")
assert year.dtype == "Int64"
assert year.builder is builder
assert year.table is person
```

`.definition` exposes immutable schema metadata on tables and columns. `.columns` and `builder.tables` are read-only mappings of runtime objects. Dot access resolves otherwise-missing public attributes; bracket access is canonical when a schema name conflicts with a Python property or method.

### Checked data assignment

`table.data` returns a detached pandas DataFrame; `column.data` returns a detached Series. Editing that snapshot does not edit the target. Assign it back to validate and commit:

```python
values = year.data
values.iloc[0] = 1980
year.data = values
```

All target writes, including table assignment and batch ingestion, retain supplied data. Compatible cells are converted to the specified nullable dtype; incompatible cells keep their original values, and overlong text is never truncated. Columns may temporarily use object dtype when invalid data cannot fit the schema dtype. The column's `.dtype` and schema definition still describe the expected dtype. Correcting all incompatible cells restores it. Series use positional order, not index-label alignment. Wrong schema order, row counts, or attempts to change generated primary keys remain programming errors and raise before publication.

Repeating a column build or assignment overwrites that target column and prints an informational message identifying it and the affected row count. The first write is quiet; failed writes do not print success/overwrite messages. Other columns are unchanged apart from existing explicit row expansion/filtering. Restart clears the column-write history as well as the target data.

### Transformation attempt log

`builder.transformation_log` returns a detached DataFrame recording each attempt at `copy_from`, `decode_from`, `fill_with`, `construct_datetime_from`, `map_from` and `save_decode`. Each public invocation produces one record, regardless of chunk count or mapping expansion. Successful no-ops, invalid arguments and raised exceptions are included; exceptions still propagate unchanged. Direct `.data` assignments, rowset creation/submission, batch operations and restart are not themselves logged.

```python
log = builder.transformation_log
print(log[["attempt_id", "function", "target_table", "target_column", "status"]])
log.to_csv("transformation_log.csv", index=False)
log.to_json("transformation_log.json", orient="records", date_format="iso")
```

| Column | Contents |
| --- | --- |
| `attempt_id` | Increasing Builder-local call sequence, ordered by call entry. |
| `started_at`, `stopped_at` | Timezone-aware UTC timestamps. |
| `duration_seconds` | Monotonic elapsed call duration. |
| `target_table`, `target_column` | Canonical destination names. |
| `source_table` | Source table when determinable from references or existing metadata; `omop.<table>` for same-target reads; null when no single source is identified. |
| `source_columns` | JSON array of supplied column/key/component references, preserving order. |
| `function` | Public helper name. |
| `variables` | JSON object of effective arguments/defaults, including scalar values, predicates and mapping options; mapping resources are represented by paths, not concept contents. |
| `status` | `completed`, `completed_with_issues`, or `exception`. |
| `issue_counts_before`, `issue_counts_after` | JSON objects counting stored destination-column Issue range lengths by Issue type. |
| `exception_type` | Raised exception class name; otherwise null. Raw exception messages are not retained because they can contain source data. |

`completed_with_issues` means the column has stored Issues after a normally returned call, including pre-existing Issues outside a scoped write. These before/after counts are **column state, not per-call failure counts**. Different Issue types may overlap on the same row, so their counts are not distinct failing-row totals. A raised exception always gives `exception` status, even when rollback restores unchanged data and Issues. Argument-binding failures use `positional_arguments`/`keyword_arguments` in `variables`; unsupported objects are described by type without inspecting their data. Deeply nested/cyclic arguments are bounded rather than traversed indefinitely.

Logging only reads existing Issue metadata: it does not revalidate, inspect Issue rows, load source data, hash frames or materialize pending batches. Reading the log assembles a DataFrame from the saved records only. Finalisation leaves the Builder log available; it is not copied into BuildResult. A successful `builder.<table>.restart()` removes all prior attempts for that target, including failed attempts. Other targets keep their order and original attempt IDs; gaps are intentional. A failed restart preserves history.

The log stays in memory until explicitly exported. **Review exported logs for sensitive caller-supplied literals and filters**: fill values, fallbacks and SQL predicates are intentionally recorded. Source row data and full resolver contents are not recorded automatically. The log describes helper calls, not source-row coverage; unique-copy lineage still records first occurrences only.

Valediction's zero-tolerance integer mask is reused alongside OMOP-specific checks. Its bulk dtype converter is not used unchecked: it assumes prior validation and can round integers or normalise timestamps. Required nulls are Issues; relational checks still run at finalisation. Unfinished columns may contain nullable placeholders. Submitted rowsets and assembled Builders reject further target writes.

### Inspecting data Issues

Columns store Valediction `Issues` recorded during construction and assignment. Types, numeric range/precision, text length, invalid dates, date-only violations and required nulls are checked at write boundaries. Reading `.issues` only copies stored issue metadata; tables and the Builder aggregate their columns' stored Issues. It does not scan, convert, validate or assemble target data, including on the first read:

```python
builder.person.year_of_birth.issues
builder.person.issues
builder.issues

issues = builder.person.year_of_birth.issues
if issues:
    issues[0].inspect(additional_columns=True)
```

Ranges use zero-based target-row positions, including appended sources and mapping branches. A retrieved Issues collection describes that snapshot; reread `.issues` after editing. Corrected cells no longer appear, while Issues outside a filtered write remain. Restart clears data and its Issues. `.inspect()` reads the relevant saved target data only when explicitly called. Reading `.issues` is not a request for fresh validation; a separate revalidation stage is future work. Existing finalisation output checks still run as documented.

Non-null source codes without a translation produce `ConnectDIssueType.VOCABULARY_MISMATCH` and a null target value. `column.resolution` records the source value and outcome. Missing source codes also produce null, but are not themselves translation failures; required-null checks still apply. Explicitly supplied or mapped concept ID `0` is valid and never substitutes for a failed translation. Successful zero selections have outcome `mapped_to_zero`, not `unmapped`.

Programming/configuration errors still raise: missing mapping files, unknown vocabulary prefixes, invalid mapping metadata/domain/standard constraints, bad SQL, invalid option combinations, alignment errors and unresolved decode references. They do not become successful-looking data Issues.

### Restarting a target table

```python
builder.location.restart()
```

During construction, `restart()` empties only the selected Builder-owned table, restoring its schema/dtypes and clearing pending batches, column lineage/resolutions, crosswalks, ID counters, source alignment/fingerprints and unique-entity state. The next generated ID starts at 1. Existing table/column handles remain usable. Rowsets created for that table before restart cannot subsequently be modified or submitted; create new ones. Restart is not available on rowset-bound tables or after assembly/finalisation.

Other tables are left unchanged, including their foreign keys. Rebuild dependent tables/links as necessary: final checks catch missing referenced IDs, but cannot detect an old ID that has been reused for a different entity after restart. Restart does not modify the source dataset.

## Vocabulary and mapping resources

Vocabulary CSVs under `src/connectd/vocabularies/` are flat concept inventories with unprefixed `concept_code`, `concept_name`, and available concept metadata. They may be used for membership validation or to resolve a source code to its concept ID. Mapping CSVs belong in `mappings/` beside `vocabularies/` and contain only prefixed `concept_code` columns plus optional mapping review fields. The central `mappings/mappings.json` registry lists the vocabulary filenames and prefixes used by each mapping CSV; the list does not assign source and target roles.

The resolver reads every concept from both registered inventories. It applies the mapping edges where present, retains unmatched source concepts as unmapped, and makes target-only concepts available through the target inventory. Vocabulary inventory files are independent; mapping files contain links, not duplicated concept metadata. Selected resources are validated when read, so unfinished unselected files do not prevent Builder initialization.

```json
{
  "mappings": {
    "DIAGNOSIS_ICD10_SNOMED.csv": {
      "vocabularies": [
        {"vocabulary": "DIAGNOSIS_ICD10.csv", "prefix": "icd10"},
        {"vocabulary": "DIAGNOSIS_SNOMED.csv", "prefix": "snomed"}
      ]
    }
  }
}
```

The prefixes bind each code column to its inventory; selectors can use either prefix as the input or output. For mapping within one vocabulary, list the same inventory file under two distinct prefixes. Prefixes do not filter concepts by the inventory's `vocabulary_id` field.

Mapping rows hold concept codes only, so a vocabulary's concept metadata is stored once and can be shared by multiple mapping files. Files may contain one-to-many edges; `allow_many=True` expands target rows. Vocabulary selectors are the registered edge prefixes and are case-insensitive.

In a registered mapping CSV, literal target code `0` is reserved for an intentional mapping to OMOP concept ID 0 ("No matching concept"). It does not require an entry in the target inventory and supplies no target concept-code or name metadata. This differs from a missing source value, which remains null. The bundled ethnicity mapping uses this sentinel for codes `S`, `Z`, and `99`. Those source codes also use concept ID 0 in the NHS inventory because no source-vocabulary concept ID exists for them; their original codes remain in the source-value field.

An inventory entry with a blank concept ID still supports code membership and code/name output, but cannot resolve an OMOP concept ID. An explicit concept ID `0` remains distinct and represents a deliberate zero mapping. When mapping a concept ID, the resolver applies domain, standard-concept, validity-date, and invalid-reason checks to the selected inventory metadata.

#### Shared resources for dataset validation

`dataset.validate()` enforces dictionary vocabularies using `connectd.config.VOCABULARY_MAP`. Each entry is a `VocabularyResource(path)` that points to one flat inventory.

```python
from connectd.config import PATH_VOCABULARIES, VOCABULARY_MAP
from connectd.vocabulary import VocabularyResource

VOCABULARY_MAP["ICD10"] = VocabularyResource(PATH_VOCABULARIES / "ICD10.csv")
```

Validation checks **listed code membership only**, not mapping eligibility: all nonblank source codes are accepted even when inactive, expired, future-dated, missing an OMOP ID or lacking a target mapping. Other dictionary constraints still apply. Target codes do not leak into source membership; repeated one-to-many rows are deduplicated. Dictionary vocabulary unions, enumeration precedence, null handling, chunk offsets and mismatch Issues are unchanged. Membership caches are scoped to a validation run and keyed by resolved path. They do not load a resolver or require mapping metadata to be clinically complete. Malformed CSVs/headers remain errors when the resource is selected.

`connectd.helpers.get_vocabulary(name)` uses the same flat resources and returns unprefixed columns with string codes and literal `NA`/leading zeros preserved.

#### Common housekeeping entry point

Import maintenance functions from the `connectd.housekeeping` package. `update_vocabulary(...)` and its specialized ICD10/ICD10CM/SNOMED/UCUM/DMD/LOINC wrappers return/write flat vocabulary inventories under `vocabularies/`. They retain available recognized metadata and add blank concept fields as needed. BNF preserves its level/current/retirement metadata. No IDs, validity dates or standardness are invented.

```python
from connectd.housekeeping import update_vocabulary_ICD10

codes = update_vocabulary_ICD10(r"C:\OMOP\CONCEPT.csv")
```

For generic sources, rename descriptions/metadata to shared field names first; `keep` accepts recognized concept/auxiliary field names. These updaters replace the selected inventory atomically. Use `load_athena_mapping()` to create a code-only mapping edge file and register its endpoint inventories.

#### Startup integrity

Builder initialization does not scan every vocabulary file. The selected inventory or mapping is checked when loaded; this lets unfinished, unrelated files coexist without breaking validation or OMOP construction.

The same check is independently callable:

```python
from connectd.omop.integrity import check_vocabulary_integrity

check_vocabulary_integrity()  # package vocabularies and mappings
check_vocabulary_integrity(vocabulary_directory)
```

An explicit directory scan checks all files in that directory and therefore fails if it contains unfinished resources.

#### Importing Athena mapping resources

```python
from pathlib import Path
from connectd.config import PATH_MAPPINGS
from connectd.housekeeping import load_athena_mapping

report = load_athena_mapping(
    Path(r"C:\OMOP\athena-export.zip"),  # or the extracted folder
    source_vocabulary="ICD10",
    target_vocabulary="SNOMED",
    source_prefix="icd10",
    target_prefix="snomed",
    source_inventory="DIAGNOSIS_ICD10.csv",
    target_inventory="DIAGNOSIS_SNOMED.csv",
    output_path=PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
)
```

Vocabulary arguments are exact Athena `vocabulary_id` values. Import each vocabulary inventory as its own flat CSV first; the two-vocabulary export writes only code edges and registers the inventory filenames and prefixes as an unordered `vocabularies` list in `mappings/mappings.json`. `source_prefix` and `target_prefix` select the Athena `Maps to` edge columns and must differ, even when both endpoints use the same vocabulary. The resolver can use either registered endpoint as the input vocabulary. A single-vocabulary inventory does not need a prefix. Mapping exports default endpoint filenames to the Athena vocabulary IDs plus `.csv`; `source_inventory` and `target_inventory` override those names when inventories use custom filenames.

The importer reads `CONCEPT.csv` and `VOCABULARY.csv` from a ZIP without extracting it, or from the supplied directory. A two-vocabulary export also reads `CONCEPT_RELATIONSHIP.csv`; comma- and tab-delimited exports are supported. It streams the tables rather than loading the full export into pandas. A one-vocabulary export contains every selected concept and does not require relationship data.

For two vocabularies, output is edge-shaped: every active, direct `Maps to` edge at `as_of` (default: today's date) is emitted separately, preserving relationship encounter order within each source; exact duplicate edges are collapsed. Every concept is retained in its inventory, including concepts without an eligible edge. The edge file contains actual links only; the resolver combines those edges with both inventories, so unreferenced targets are not lost. Inverse, ancestor and chained relationships do not create mappings. Concepts remain in the output with their real flags and dates even if inactive or outside the current validity period; relationship eligibility still uses `as_of`. Target domains and standardness flags remain intact; there is no automatic Condition-only or standard-only filtering. Existing recipe domain and `S`-flag checks still apply.

Codes, names, flags and dates are preserved by default, including leading zeros and ICD dots. Optional `source_filters` and `target_filters` are separate concept-level SQL WHERE expressions using original Athena column names. The existing `filters` option remains an alias for `source_filters`; do not supply both. Optional `remove_characters` is a string/list of single characters removed only from source codes. These are explicit choices, not ICD-specific defaults:

```python
# Optional arguments when intentionally matching the existing ICD validation set:
filters = "concept_class_id NOT IN ('ICD10 Chapter', 'ICD10 SubChapter')"
remove_characters = "."
```

Reformatted codes replace the output source concept-code field; target codes and input files are unchanged. Empty codes and normalization collisions between different original source codes are rejected. Historical reuse of the same original code is retained; only eligible concepts can resolve. Both populated groups can be used as lookup inputs, including target-only rows. Conflicting active concept identities still fail integrity checks. There are no implicit lookup aliases.

Imported code edges are not, by themselves, clinical approval. Release details, input SHA256 hashes, effective date, options and relationship metadata coverage remain in `MappingImportReport`, not repeated as JSON in every CSV row. `source_concepts` and `target_concepts` count retained concepts on each side; `mapped_sources`/`mapped_rows` count eligible source mappings, and `unmapped_sources`/`unmapped_targets` count concepts without an eligible edge. For a one-group export, target counts are zero. Inactive concepts are retained, not misleadingly reported as excluded. This retains historical concept membership, not historical relationship reconstruction: links still use `as_of`. Per-edge review/predicate records are not included in this compact format; retain the original Athena export for detailed evidence. Broad/narrow matches are not relabelled as equivalent. `Maps to value` links are counted in the report and generate a warning; they are not flattened into extra diagnosis events. Clinical domain routing and value-concept construction remain separate work.

The returned `MappingImportReport` provides the output path, source/target, mapped/unmapped and one-to-many counts, target-domain counts, exclusions, unsupported value-link count, metadata coverage, releases and checksums. Existing output is refused unless `overwrite=True`; the candidate is validated by the resolver before atomic publication. Failed imports leave existing output unchanged and clean staging files. Never redistribute an Athena download or generated vocabulary without confirming its applicable license terms.

For reviewed resources outside the package:

```python
from connectd.config import PATH_MAPPINGS
from connectd.omop.terminology import VocabularyResolver

resolver = VocabularyResolver.from_csv(
    PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
    "condition_occurrence.condition_concept_id",
)
```

Pass the resolver to `map_from()` on a Builder column, selecting the registered source and target prefixes. `Dataset.transform_to_omop()` applies the package's table recipes with explicit source and target priorities and validates its standard-target contract. Recipe helpers do not infer this policy. Standardness belongs to a concept, not an entire vocabulary. Neither mode certifies clinical conformance.

### Table policies

- PERSON identity is the full `(sde, patient_id)` pair. Source values use `SDE-PATIENT_ID` without truncation. Duplicate identities, encoding collisions raise explicitly; destination length violations retain the data with Issues.
- Gender uses stated `gender`, with no birth-sex fallback. Null gender or birth year produces Issues rather than inventing a value or silently excluding the person. Stated gender is an intentional departure from OMOP's biological-sex-at-birth convention, retained explicitly in the report; birth sex remains in provenance.
- UK ethnic categories do not establish Hispanic/non-Hispanic status, so `ethnicity_concept_id` is deliberately 0. Preserve NHS source codes and verified source concept IDs. Unreviewed/mixed Race targets must not be guessed.
- LOCATION contains distinct non-null LSOAs, reconciled across chunks in first-seen order. Missing LSOA yields a null PERSON location reference, not a fictional location. Address, postcode, country and coordinates remain null.
- Preserve nullable birth month/day. Following [THEMIS](https://ohdsi.github.io/Themis/missing_birthdatetime.html), construct `birth_datetime` at midnight: complete dates unchanged; known month but no day uses day 1; year-only uses the earliest supplied record date in the birth year, otherwise June 15. An orphan day cannot determine a date without its month: preserve it but apply the year-only rule, recording the reason. Invalid supplied dates remain attempted component tuples with Issues. No birth-year inference is performed.

Only when year-only births need evidence does the orchestrator scan dated source records, using full patient identity. This does not transform those clinical tables.

### Scoped results

Results retain independent `tables`, `lineage`, `crosswalks` and local demographic `provenance` snapshots. Reports include concept/mapping provenance, checksums, mapping outcomes, birth-datetime rule counts and semantic departures.

`scope_complete=True` / `status="scoped_complete"` means the LOCATION/PERSON recipes passed their checks. `complete` remains False: other tables are typed and empty, and a full vocabulary/database deployment is not provided. `output_mode` describes terminology selection (`source_faithful` or `standard`), not semantic certification. Warnings explicitly record unknown concepts and permitted non-standard assignments; errors prevent successful checks. Full vocabulary loading and clinical approval are still listed as not performed.

These are local, source-bearing artefacts, not anonymised export files.

Offline verification covers actual bundled concept IDs and metadata against retained public evidence, explicit unknown assignments, both terminology modes, and invented fixtures for cases absent from the bundled subset. Separate installed-wheel checks cover resource availability outside the checkout.

## Use Schema

```python
from connectd.omop import Schema

schema = Schema(version="5.5")
person_spec = schema.get_table("PERSON")
patient_id_spec = schema.get_column("PERSON", "PERSON_ID")
person = schema.create_empty_table("PERSON")
all_tables = schema.create_empty_tables()
```

Table/column lookup is case-insensitive and ignores surrounding whitespace. Only version `"5.5"` is supported; other versions raise `OMOPSchemaError`. Unknown explicit table/column lookups raise `OMOPSchemaError` with the available names. Missing resources and invalid metadata are reported explicitly, with no fallback schema.

`schema.tables` and `schema.provenance` are read-only mappings. Table and column definitions are immutable, including their ordered column and concept-restriction tuples. Field metadata is available as attributes such as `required`, `primary_key`, `max_length`, and `foreign_key`. Foreign-key targets expose `table` and `column`.

Every factory call returns new, independent DataFrames. The all-tables factory includes all 42 tables, not only clinical tables, in specification order. These unfinished tables contain zero rows and do not constitute a validated OMOP output.

### Build-time pandas dtypes

The private helper `connectd.omop.helpers._cdm_to_pandas_dtype()` applies this explicit policy:

| CDM datatype | pandas dtype |
| --- | --- |
| `integer` (case-insensitive) | `Int64` |
| `float` | `Float64` |
| `date`, `datetime` | `datetime64[ns]` |
| `varchar(n)`, `varchar(MAX)` | `string` |

Unsupported datatypes raise `OMOPSchemaError`; they are not silently stored as objects. Nullable integers, floats, and strings support `pd.NA`; date/datetime columns support `pd.NaT`. Both date types share a pandas representation, but later mapping/output checks must enforce date-only semantics where required. The factories do not truncate text, invent clinical values, or waive required fields and key constraints.

## Builder foundation (development API)

```python
from connectd.omop import Builder, Schema

# dataset must already have passed whole-dataset Connect-D validation.
builder = Builder(dataset, Schema("5.5"), chunk_size=100_000)
for chunk in builder.iterate_source_chunks("demographics"):
    source_frame = chunk.df
    # Table recipes use the rowset and helper APIs below.
```

Constructing a Builder creates independent empty target tables without reading or importing source data. Source iteration delegates to the existing DatasetItem iterator, preserves `FrameChunk` row/I/O metadata, and yields a defensive DataFrame copy so ordinary column assignments do not alter the validated input. Pandas deep copies do not recursively clone mutable objects inside object cells; Connect-D tabular data is expected to contain scalar values.

Iteration uses `apply_dtypes=False` to avoid applying deferred dictionary dtypes to source DataFrames. Validated file chunks retain the existing null normalisation but are not converted to dictionary dtypes by the Builder. DataFrame-backed items are yielded once in full, matching Valediction's iterator; `chunk_size` controls file-backed chunks, not slicing an existing DataFrame.

`add_batch(table, batch)` accepts a completed schema-shaped DataFrame with the exact column order. It safely converts representable cells, retains invalid cells in a defensive copy, and ignores zero-row batches. Data problems appear through `.issues` and finalisation; malformed schema/order still raises. This is not clinical validation or terminology certification.

`assemble_tables()` concatenates the pending batches once per populated table, in submission order with a new RangeIndex. Unpopulated tables stay typed and empty. It then closes batch collection; further calls return independent snapshots without repeating assembly, while adding another batch raises `TransformationStateError`. Start a new Builder for another build.

`builder.tables` is a read-only mapping of `OMOPTable` objects. Their `.data` snapshots show whole-column results or pending batches without closing collection. Reading pending batches may concatenate a temporary snapshot; final assembly still concatenates each populated table once. Source iteration, target access, batch submission, and assembly recheck dataset-level validity; validating individual items is insufficient.

**Assembly is not transformation or OMOP certification.** `Builder.build()` still raises `NotImplementedError`; Connect-D recipes run through the separate validation-gated orchestrator described above. No manually assembled scaffold output is reported as a successful conversion. Batch lists and final DataFrames are kept in memory; disk output and clinical table recipes remain later work.

### IDs and crosswalks

Ordinary column helpers and `create_rowset()` also support non-vocabulary tables with **no declared primary key**, including DEATH. Construction tracks private row identities separately from OMOP columns. These identities preserve selected rows, source contributions, updates and mapping branches; they never become an extra output column or a foreign-key decode. `person_id` on DEATH remains an ordinary foreign key populated from the PERSON decode, not a generated ID. No table-name-specific construction rule is required.

```python
builder.death.restart()
builder.death.person_id.decode_from(
    "demographics.patient_id", table="person",
    where_source="year_of_death IS NOT NULL",
)
builder.death.death_date.construct_datetime_from(
    year_column="demographics.year_of_death",
    month_column="demographics.month_of_death",
    day_column="demographics.day_of_death",
    month_fallback=1, day_fallback=1,
)
```

The month/day fallbacks are explicit recipe policy. No death date is inferred for patients without a recorded year. Concept mappings remain separate. Keyless construction does not infer a clinical uniqueness rule or deduplicate by `person_id`; source-row/branch identity still controls updates. Duplicate-patient reconciliation requires an explicit recipe policy. Composite/non-integer declared keys and vocabulary construction remain outside this helper path.

- `builder.allocate_ids(table, count=1)` returns a vector of positive nullable `Int64` IDs. Counters are isolated per Builder and destination table.
- Only non-vocabulary tables with one integer primary key support allocation. Vocabulary concept IDs must come from real terminology resources.
- `save_decode()`, unique/entity ID creation and decode registration still require that declared key. They do not expose private identities for keyless targets; `decode_from()` may populate their ordinary foreign-key columns.
- `get_or_create_ids(table, keys)` resolves a DataFrame of source-key columns, allocating only unseen key tuples. Duplicate keys reuse IDs across batches.
- `lookup_ids(table, keys)` resolves existing keys and raises on unresolved keys.
- `get_decode(table)` returns an independent Series with a source-key MultiIndex.

`get_or_create_ids`, `lookup_ids`, and `get_decode` also accept a qualified primary key such as `"PERSON.person_ID"` instead of a table name. Non-primary columns and nonexistent aliases (including `person.patient_id`) are rejected. For lookup directly from a source, no manual DataFrame selection is required:

```python
lab_person_ids = builder.lookup_ids(
    "person.person_id",
    source_keys=["LAB_TESTS.sde", "lab_tests.patient_id"],
)
crosswalk = builder.get_decode("PERSON.PERSON_ID")
```

This returns IDs in lab source-row order and uses `chunk_size` for unloaded sources. It never creates missing people. Supply either a `keys` DataFrame or qualified `source_keys`, not both. DataFrame key headers also match ignoring case and surrounding whitespace; optional source-table prefixes are accepted.

Keys must be non-null scalar values with unique named columns. The `get_or_create_ids()` entity crosswalk has one key-column schema; names/order cannot change once established, except for case and whitespace. `save_decode()` can additionally register decodes with different key schemas from other source tables. Case-insensitive duplicate headers are rejected as ambiguous. With one source-table decode, lookup still requires matching names or explicit `key_aliases`. Once decodes from multiple source tables are registered, a single incoming key with no exact schema match is searched across their single-key decodes; conflicting matches are rejected. This supports globally unique IDs such as spell IDs and appointment IDs while linking a shared `encounter_id`.

```python
visit_id = builder.visit_occurrence.visit_occurrence_id
visit_id.save_decode(source_keys="inpatient_spells.spell_id")
visit_id.save_decode(source_keys="appointments.appointment_id")
builder.condition_occurrence.visit_occurrence_id.decode_from(
    "diagnoses.encounter_id", table="visit_occurrence"
)
```

For one registered schema, the originally registered unqualified names are retained in crosswalk output. When multiple schemas exist, `get_decode()` returns a Series indexed by `key_columns` and `key_values` so entries with different schemas remain distinguishable. Source index labels are ignored: returned IDs are in input row order with a new RangeIndex. Key values are not stringified or otherwise normalised. For PERSON, use SDE and patient ID together; do not assume patient IDs are unique across sites.

Allocation follows first-seen order and is stable across chunk sizes for an unchanged input/build order. It does not promise stable IDs across reordered inputs or dataset releases. The Int64 allocation limit is a build-time bound, not a guarantee of compatibility with every destination database's integer type.

### Whole-column building

Use destination columns to build a target one column at a time, without writing chunk loops or submitting batches:

```python
builder = Builder(dataset, chunk_size=100_000)
builder.person.person_source_value.copy_from(
    ["demographics.SDE", "demographics.PATIENT_ID"],
    separator="-",
)
builder.person.person_id.save_decode(
    source_keys=["demographics.SDE", "demographics.PATIENT_ID"],
)
builder.person.year_of_birth.copy_from(
    "demographics.YEAR_OF_BIRTH",
)
builder.person.ethnicity_source_value.copy_from("demographics.ETHNICITY")
result = builder.finalise()
```

References use `table.column`, with case-insensitive table/column lookup, including source-key lists. Duplicate references differing only by case/whitespace are rejected, not silently overwritten. Identifier matching does not change source key **values**, which remain case-sensitive. Raw pandas DataFrame indexing still uses its original column names. The first operation establishes one target row per source row, in source order, and assigns IDs so lineage is valid immediately. Subsequent operations preserve those rows and IDs. `builder.person.person_id.save_decode(source_keys=...)` registers the full-key crosswalk against those IDs, rather than allocating replacement IDs. `source_keys` accepts a single qualified string (for example `"demographics.patient_id"`) or a sequence for composite keys, both in `save_decode()` and `builder.lookup_ids()`. `save_decode("demographics.patient_id")` also accepts the key positionally. It can also be the first operation. With no keys, supply `source_table` on the first ID operation; later calls can infer it from the established alignment. `builder.allocate_ids("person", count)` provides raw namespace allocation.

Whole-column entity keys must be non-null and unique, including across chunks. Repeated keys fail rather than silently discarding conflicting source attributes; use `create_entity_rowset()` for explicit deduplication. Always use the full SDE and patient ID as PERSON keys, not the truncated display value.

DataFrame-backed sources are processed in memory. Unloaded file-backed sources are read using `builder.chunk_size` without importing them. Each column raw-source operation rereads its own unloaded source; import first when RAM permits. The first contribution counts source rows before building, reserving base IDs ahead of mapping-branch IDs independently of chunk size. Target tables, crosswalks, lineage, and per-row source fingerprints remain in RAM. The Builder does not retain copies of full unloaded source tables.

`copy_from()` automatically converts source values to the target schema dtype, including numeric CSV strings and numeric-to-string source values. Routine dtype casts need no custom preprocessing. A sequence of sources combines their string representations with `separator` and the selected `null_policy`; no public custom callbacks are supported. Invalid data types, lengths or conversions retain the attempted values with Issues. Invalid instructions, null-policy options, or structural failures raise before changing the working target, crosswalk or ID counter.

A target may receive independent contributions from multiple source tables. Source-qualified helpers append a new source's rows, then update only that source's established rows on subsequent calls. Identity includes source table, original source row and mapping branch; overlapping row numbers in different sources never collide. Existing IDs and row order remain stable. This is append/ update construction, not a join or patient-level episode merge. Unique entity construction retains its original source and key contract. Per-source fingerprints detect changed/reordered input between calls and require a new Builder. Import and validate before building rather than changing source representations mid-build. Do not mix whole-column operations and submitted batches on the same target. Assembly/finalisation includes whole-column tables and their lineage, and closes further editing through the toolbox. This interface still builds partial scaffolds, not clinically certified OMOP output.

### Scoped column builds and multi-source visits

Copy, strip-time, decode, combine, datetime-parts, fill and translate helpers accept three independent, keyword-only controls:

| Argument | Meaning |
|---|---|
| `where_source_table` | A source-table name or non-empty list/tuple, not SQL. Names are case-insensitive; unknown/duplicate names fail. |
| `where_source` | SQL over raw source columns, projected through retained/expanded source coordinates. |
| `where_omop` | SQL over a pre-write snapshot of existing destination rows. |

Translation additionally accepts `where_mapping`, SQL over vocabulary candidates. Filters intersect. A source-qualified helper still reads only its inferred source; a table selector never causes that column to be read from unrelated tables. Only the first operation for a source/target contribution establishes its rows. Initial source/mapping predicates may omit rows, including every row; later calls do not reintroduce them. On established contributions and explicit rowsets, filters limit writes, never delete rows. Everything outside the selection retains its values, IDs, order, lineage and resolution metadata. Conversion applies only to selected values; malformed selected data is retained with Issues, while bad SQL or structural failures raise atomically.

`where_omop` is update-only: establish a new source contribution before using it. Use `where_mapping`, not `where_omop`, for `domain_id` or `standard_concept`. Old `where` keywords are removed; rename raw predicates to `where_source` and former mapping `where_omop` predicates to `where_mapping`.

An unfiltered fill still fills **all** established rows. It never establishes rows. A valid selector with no matching contribution is a no-op. Fills without raw predicates and same-target OMOP copies/translations do not reload sources. Source provenance is independent of column lineage, so filling a column cannot erase its rows' source identities.

```python
visits = builder.visit_occurrence
visits.restart()
visits.person_id.decode_from("inpatient_spells.patient_id", "person")
visits.visit_concept_id.fill_with(inpatient_concept_id, where_source_table="inpatient_spells")
visits.visit_start_date.copy_from("inpatient_spells.date_of_admission", strip_time=True)
visits.visit_start_datetime.copy_from("inpatient_spells.date_of_admission")

visits.person_id.decode_from("ed_visits.patient_id", "person")
visits.visit_concept_id.fill_with(ed_concept_id, where_source_table="ed_visits")

visits.person_id.decode_from("appointments.patient_id", "person")
visits.visit_start_date.copy_from("appointments.appointment_datetime", strip_time=True)
visits.visit_type_concept_id.fill_with(
    visit_type_id,
    where_source_table=["appointments", "ed_visits"],
    where_omop="visit_type_concept_id IS NULL",
)
```

The concept variables are caller-selected clinical policy, not inferred defaults. `copy_from(source_columns, strip_time=True)` requires a **date** destination and deliberately removes the time, retaining nullable `datetime64[ns]` at midnight. ISO text, date/datetime values, nulls and timezone-aware values are supported. It preserves the represented local calendar date without converting to UTC, including mixed offsets. Invalid/out-of-range values are retained with Issues. Ordinary copy does not implicitly discard time or convert timezones: non-midnight date values and timezone-aware inputs are retained and flagged.

### Rowsets and positional lineage

```python
chunk = next(builder.iterate_source_chunks("demographics"))
rows = builder.create_entity_rowset(
    "demographics", chunk, "person", ["SDE", "PATIENT_ID"]
)
rows.table.year_of_birth.copy_from("YEAR_OF_BIRTH")
builder.add_rowset(rows)
```

This illustrates the helper contract, not a complete PERSON recipe. Required clinical fields remain to be decided/populated, so final checks may report issues.

`create_rowset(source_table, chunk, target_table, positions=..., branches=..., where_source=None)` establishes event rows in selection order. Positions are zero-based offsets into the chunk, not pandas labels. Repeating a position expands an event; each destination gets a new ID. Optional branch names must uniquely identify each repeat; otherwise occurrence numbers are assigned per source position.

`create_entity_rowset(source_table, chunk, target_table, key_columns, positions=None, where_source=None)` establishes only the first occurrence of each previously unseen key tuple. Other source rows resolve through the retained crosswalk. This supports distinct-key derived tables without implementing LOCATION geography or other clinical decisions in Builder. Optional `positions` selects eligible source rows before deduplication, preserving their original chunk-relative positions and absolute source-row lineage. This allows a recipe to exclude missing keys without resetting source identities.

Both factories accept a SQL WHERE expression over the raw chunk columns, for example `where_source="LSOA IS NOT NULL"` or `where_source="WHERE LSOA IS NOT NULL"`. An optional leading WHERE is accepted; a full SELECT is not. SQL NULL semantics apply; `None` or blank means no filter. Predicates intersect explicit positions without changing their order, repeats or branch labels. Filtering happens before ID/crosswalk allocation. Invalid SQL or unknown columns raise, including on an empty source. Selected values retain their pandas dtypes and original source coordinates.

Each rowset has isolated `source` data, a batch-bound `table` with the same column API and Builder ownership, detached target `data`, and internal `lineage`: source table, global source row (`chunk.start + position`), batch-local position, mapping branch, target table, and construction row ID. For keyed targets this ID is their generated primary key; for keyless targets it is private alignment metadata, not an OMOP column. Duplicate source index labels do not affect alignment. This rowset metadata is construction alignment, not the public column-provenance format. `add_rowset()` checks ownership/alignment, copies the data and transfers column lineage using table-global target positions. A successfully submitted rowset cannot be changed. Submitting it again reapplies its explicitly built columns with an informational overwrite message. Lineage columns are never added to OMOP tables.

### Appending sources and overwriting previously mapped columns

Use separate rowsets to append event rows from multiple source tables to one target, or to send different events from one source to explicitly chosen targets. `add_rowset()` matches identities already accepted by this Builder: `(source_table, original source_row, target_table, mapping_branch)`. It prints existing-row, overwritten-column and appended-row counts when submissions overlap. Different source tables, targets or explicit branches remain independent.

For existing identities, only non-primary-key columns explicitly built/assigned on the incoming rowset are overwritten, including explicit null assignments. Unbuilt columns retain their existing values and column lineage. Existing IDs and row order are preserved; incoming new identities are appended. A full `rowset.data` assignment explicitly writes all non-primary-key columns. Populate columns before submission; to update later, build a new matching rowset. For an intentional independent event, use a distinct branch. Restart clears that target's submission history and invalidates its old rowsets. Identity is positional within one Builder, not persistent cross-run deduplication.

One-to-many expansion uses deterministic ordinal branch names, not generated IDs or concept values. Repeating the same recipe updates its existing branches while retaining legitimate additional branches. IDs reserved by rowset creation may leave gaps after filtering or matching existing rows; retained IDs are never renumbered. A successful submission updates the incoming rowset's IDs and `lineage.target_id` to the retained IDs. Its other columns remain a snapshot of the attempted values, not a fully merged row; inspect the Builder-owned table for the combined result. Existing branches absent from a submission are not deleted.

Whole-column helpers also support multiple independent sources, as above. Raw `add_batch()` retains append-only behavior: without source-row/branch identity it cannot infer duplicates. Neither API performs joins or keyed cross-table enrichment.

Routing is explicit, for example (supply `diagnosis_code_column` and `diagnosis_mapping` for the source vocabulary in use):

```python
for target, concept_column, domain in [
    ("condition_occurrence", "condition_concept_id", "Condition"),
    ("observation", "observation_concept_id", "Observation"),
]:
    for chunk in builder.iterate_source_chunks("diagnoses"):
        rows = builder.create_rowset("diagnoses", chunk, target)
        rows.table[concept_column].map_from(
            diagnosis_code_column,
            vocabulary_maps=diagnosis_mapping,
            source_vocabularies="icd10",
            target_vocabularies="snomed",
            where_mapping=f"domain_id = '{domain}'",
            allow_many=True,
        )
        # Populate other required columns before submission.
        builder.add_rowset(rows)
```

Later lab-test or vital-sign rowsets can append to Observation or Measurement using their own source columns/maps and explicit domain predicates. The example is not a complete clinical recipe; final checks still report unpopulated fields. There is no automatic domain routing. Destination-domain checks validate selected concepts, not route them; the bundled Observation primary concept field has no domain restriction, so Observation-only selection needs an explicit predicate.

### Column-owned lineage

Source-reading helpers record their row mapping on the destination column:

```python
builder.person.year_of_birth.lineage
# source_table | source_row | target_row

builder.person.lineage
# source_table | source_row | target_row

builder.lineage
# source_table | source_row | target_row | target_table
```

Both row references are zero-based positions, not pandas index labels or generated primary-key IDs. `source_row` is global within the source table. `target_row` is local to a rowset before submission and global within the destination table on the Builder; offsets include preceding raw batches. This representation does not rely on the target having a single-column primary key, although the existing ID-building helpers still require one.

These properties are available during construction and after assembly, returning detached DataFrames. Table/Builder views are constructed from their columns, not stored as separate aggregate copies. Column names are not included: identical row links across columns are collapsed. The table view has an implicit destination; only the flat Builder/result view adds `target_table`. Shared blocks are materialised once per table view, and links are returned in target-row order. Internally, matching whole-column mappings share a compact block: one source-table name, source row positions, and an implicit contiguous range of target positions. Rowset columns share blocks per batch. Temporary construction alignment and source fingerprints are separate from column provenance and are released at assembly.

Copy, combine, translation and datetime-parts helpers record source links. Generated row identities and unique construction also retain their establishing source rows; unique construction uses first occurrences only. Columns never populated from a source have empty lineage. Successful fills, direct column assignments and table replacement clear the overwritten columns' lineage rather than inventing a source. Failed writes preserve both data and existing lineage.

This is row-level provenance associated with a column, not source-column names or a transformation history. Rebuilding replaces that column's mapping. Crosswalks remain a separate source-key-to-ID mechanism. One source row may establish one or many target rows, including in different tables. A linked target row has only one establishing source row; conflicting source links are reported during output checks. Multi-source backfilling is not part of this lineage contract. Aggregated views contain distinct row links, not one repeated link per populated column; finalisation retains an independent materialised snapshot as `result.lineage`. Nothing is automatically written to disk.

### Copy/combine helpers

The construction methods live on `OMOPColumn`; shared implementation primitives in `transformation` and alignment/assignment/dtype utilities in `helpers` are private. Use `builder.allocate_ids(table, count)` for raw Builder-owned allocation or the primary-key column's `save_decode()` to establish whole-column alignment/crosswalks. Rowset IDs are already established by rowset creation; their column's `save_decode()` returns those IDs without allocating replacements.

On a rowset-bound column, copy/combine methods use the established row relationship rather than independently choosing destination rows. They preserve target cardinality and populate columns positionally. These methods and `rowset.source_column()` accept either unqualified column names or case-insensitive `table.column` references, and reject references to a different table. `create_entity_rowset()` accepts the same forms for source key columns. Table-level operations (iteration, rowset creation, batch submission) still take a table name because they address a table, not a particular column. `schema.get_column("person.person_id")` is supported alongside the existing two-argument form.

Copy and vocabulary-translation helpers also accept `omop.table.column` to read an already constructed column in the **same destination table**, row for row:

```python
builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
builder.location.location_id.save_decode(source_keys=["demographics.lsoa"])
builder.location.address_1.copy_from("omop.location.zip")

builder.person.gender_source_value.copy_from("demographics.gender")
builder.person.gender_concept_id.map_from(
    "omop.person.gender_source_value",
    vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
    source_vocabularies="nhs",
    target_vocabularies="gender",
)
```

The `omop.` prefix distinguishes constructed columns from source dataset tables; lookup is case-insensitive. On a rowset, it reads that rowset's target values, not the Builder's full table. No source reread, join, deduplication or ID allocation occurs. Ordinary copy null fallbacks, strip-time mode and mapping resolver/CSV options work as usual, with destination dtype checks before committing.

The destination shares the source column's existing lineage rather than inventing an OMOP-to-OMOP link. Sources populated by fills/direct assignment may have empty lineage; that remains empty after copying or translating. Programming failures preserve destination data, lineage and resolution. Cross-table OMOP references are rejected; they require an explicit join. This syntax does not extend unique construction, combine or datetime-parts helpers.

- `column.copy_from(source_columns)` with a string reference uses automatic, schema-driven conversion:
  - Integers accept numeric text (including decimal/exponent notation) and integral
    numeric values, without rounding; fractional values and Int64 overflow are retained with Issues.
  - Floats accept numeric text and numeric values using ordinary Float64 decimal
    representation. Non-finite values, overflow, nonzero underflow to zero, and
    loss of integer precision are retained with Issues.
  - Strings accept scalar numeric, boolean and date values, preserving nulls.
    Numeric booleans and incompatible object/container values are retained with Issues.
  - Dates/datetimes accept typed dates and complete ISO `YYYY-MM-DD` strings with
    optional time. Partial/ambiguous dates, numeric epoch inputs and timezone-aware
    values require an explicit policy rather than guessing.
  - A date column flags non-midnight times; use `copy_from(source_columns, strip_time=True)`
    to explicitly derive a date from a timestamp. Strings exceeding schema length limits are flagged;
    they are never silently truncated.
  - Nulls stay null by default; empty strings are not silently converted to nulls
    or zeros. Ordinary string-source copying accepts
    `null_fallback: str | int | float | None = None`. A non-null fallback replaces
    only nulls before schema conversion.
    Incompatible fallback values are retained with Issues. Date inference is a
    separate recipe, not an implicit copy fallback.
- `column.copy_from(source_columns, separator=None, null_policy="fail")` combines string representations. Null behaviour is explicit:

  | Policy | Behaviour |
  | --- | --- |
  | `fail` (default) | Any missing component raises before assignment. |
  | `propagate` | Any missing component produces a missing combined value. |
  | `skip` | Omit missing components and their separators; all missing stays missing. |

Empty strings are values, not nulls. Helpers do not truncate patient hashes to fit `person_source_value` or overwrite Builder-managed primary keys. Invalid assignments raise without partially changing the destination column. Invalid data values remain visible with stored Issues. Explicit preprocessing belongs on the rowset's isolated source copy, never the validated base.

### Vocabulary column translation

For notebook construction from a registered code mapping:

```python
from connectd.config import PATH_MAPPINGS

resolution = builder.person.gender_concept_id.map_from(
    "demographics.gender",
    vocabulary_maps=PATH_MAPPINGS / "GENDER.csv",
    source_vocabularies="nhs",
    target_vocabularies="gender",
)
```

Both options are required and accept a prefix string or ordered list/tuple. Selectors are the prefixes declared for the edge file in `mappings/mappings.json`; selection is case-insensitive. Duplicate and unknown selectors fail explicitly. For multiple pairwise resources, prefix selections are validated against the union of their registered endpoints:

```python
resolution = column.map_from(
    source_column,
    vocabulary_maps=[
        PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
        PATH_MAPPINGS / "DIAGNOSIS_ICD10CM_SNOMED.csv",
    ],
    source_vocabularies=["icd10", "icd10cm", "snomed"],
    target_vocabularies=["snomed"],
    where_source=source_predicate,
    where_mapping="WHERE domain_id = 'Observation'",
)
```

The inventory CSVs remain separate, reusable lists; each mapping CSV contains only code edges. These are user-supplied mapping files, not bundled clinical coverage. File order breaks ties within vocabulary priorities. The same collection can be bound with `VocabularyResolver.from_csv([path1, path2], target)`.

The first source prefix containing the code wins. `allow_many=False` (default) uses its first eligible CSV row, in file order; `allow_many=True` uses all its distinct eligible targets, honoring target-prefix priority. Optional `where_mapping` filters resolved candidates before that choice. Later source prefixes are not retried if the matched rows have no acceptable target. A known native source concept takes precedence over translation whenever its prefix is in `target_vocabularies`, regardless of list order. With `enforce_standard_vocabularies=True`, it must also have the exact standard flag `"S"` or be an explicit zero; otherwise the resolver tries allowed standard alternatives. If native retention is unavailable, the first eligible target prefix with a populated concept ID wins, including explicit zero; only blank IDs fall through. A populated nonzero candidate with an incompatible destination domain raises rather than falling through, unless explicitly excluded by `where_mapping` before selection. Empty, duplicate or unknown prefix lists fail explicitly. After native preference, the earliest eligible alternative target vocabulary in the requested list wins across candidate rows/files. Standard enforcement prefers standard alternatives over non-standard candidates across all matching rows/files. If only non-standard candidates remain, enforcement raises rather than silently returning a fabricated zero. No populated candidate resolves to null, with an Issue for a non-null source code. Explicit zero alternatives are eligible under standard enforcement alongside standard concepts. Equal `(input row, vocabulary_id, concept_id)` results are collapsed before first/all selection; genuinely different target concepts remain available to `allow_many=True`. Retained native concepts therefore produce one result per input, even when the CSV contains several translations. For example, `target_vocabularies=["icd10", "icd10cm", "snomed"]` preserves a matched SNOMED source rather than converting it back to ICD. A two-group file has only one alternative, so alternative order is irrelevant there; collections of pairwise files can still offer several alternatives. Source-prefix order still disambiguates overlapping codes. SQL filters apply to resolved candidates, including retained native concepts; they do not retry another vocabulary within that mapping row.

The supplied target prefixes determine what may be retained or translated to. Supplied inventory metadata, validity and consistency checks remain mandatory. The resolver records CSV checksums and does not invent a terminology release.

The same options work with a resolver created from a registered mapping:

```python
from connectd.config import PATH_MAPPINGS
from connectd.omop.terminology import VocabularyResolver

column = rows.table.race_concept_id
resolution = column.map_from(
    "demographics.ethnicity",
    vocabulary_maps=VocabularyResolver.from_csv(
        PATH_MAPPINGS / "ETHNICITY.csv", "person.race_concept_id"
    ),
    source_vocabularies="nhs",
    target_vocabularies="race",
    enforce_standard_vocabularies=True,
)
rows.table.race_source_value.data = resolution["source_value"]
rows.table.race_source_concept_id.data = resolution["source_concept_id"]
```

The same method works on whole-column bindings with a qualified source reference. It uses the target's configured vocabulary mapping and commits selected concept values only after schema validation succeeds. It returns an independent resolution DataFrame and retains a defensive copy as `column.resolution`, containing source values/IDs, selected IDs/codes/names, `domain_id`, `vocabulary_id`, exact `standard_concept` flags, outcomes, reasons, provisional flags and source-validity flags. Failures leave target data and existing resolution unchanged; successful ordinary assignment clears that column's stale resolution. Dataset recipes remain responsible for copying source fields and constructing their scoped reports.

`target_column` defaults to `"concept_id"`; use `"concept_code"` or `"concept_name"` to assign the selected concept's string field instead. It is not a prefixed CSV header. Unmapped/missing output is null for IDs, code and name. An explicitly mapped ID `0` is preserved, not treated as missing. Leading zeros in codes are preserved. Resolution metadata always retains the selected concept ID regardless of the assigned field. The destination's dtype and length checks still apply.

`Builder(enforce_standard_vocabularies=False)` is the default. When True, every selected nonzero concept must have `standard_concept="S"` in the supplied metadata. Blank and `"C"` flags fail for nonzero concepts; explicitly mapped ID 0 remains allowed. Standard alternatives and explicit zero targets are preferred over non-standard alternatives. Enforcement raises if only non-standard candidates remain. Domain, validity and consistency checks still apply to nonzero concepts, including when assigning code/name output. `map_from()` inherits the Builder's setting when `enforce_standard_vocabularies` is omitted; an explicit boolean overrides it. The Builder option requires an actual boolean.

Translation uses the shared source-table/source/destination selection controls, plus its own mapping-candidate predicate:

- `where_source` selects raw source rows, e.g. `where_source="WHERE lab_test_code = 'HB'"`. This intersects any selection already made by `create_rowset(where_source=...)`.
- `where_mapping` selects resolution candidates, e.g. `where_mapping="WHERE domain_id = 'Observation' AND standard_concept = 'S'"`. Use the OMOP field name `domain_id`, not `domain`.

SQL predicates accept expressions with or without a leading WHERE; blank/None means no filter. `where_omop` selects existing destination rows, not vocabulary metadata. `VocabularyResolver.resolve()` accepts `where_mapping` only; source and destination filtering belong to construction.

Source/target vocabulary priority chooses each candidate; the predicate then filters candidates before first/all selection and destination-domain/S-flag enforcement. It does not retry later vocabulary prefixes or bypass resource metadata/validity checks. Without an explicit predicate, existing validation behavior is unchanged.

A predicate can remove all candidates for an input row. Excluded inputs do not receive fabricated unmapped rows. Missing/unmapped candidates expose selected metadata and concept ID as SQL NULL, so callers can explicitly retain them with `OR concept_id IS NULL`. Use `concept_id = 0` only to select deliberate zero mappings. Filters preserve order and original source positions. `input_row` refers to pre-translation target positions, independently of source chunk size for whole-column operations. Original input positions are retained even when the source predicate removes rows.

Only initial whole-column construction may select a source contribution's rows. Established rows, including explicit rowset rows, are retained when filters exclude them; their previous column values and metadata remain unchanged. To establish only Condition-domain diagnoses initially, translate before decoding PERSON links or copying other columns:

```python
builder.condition_occurrence.restart()
builder.condition_occurrence.condition_concept_id.map_from(
    "diagnoses.diagnosis_code",
    vocabulary_maps=[
        PATH_MAPPINGS / "DIAGNOSIS_ICD10_SNOMED.csv",
        PATH_MAPPINGS / "DIAGNOSIS_ICD10CM_SNOMED.csv",
    ],
    source_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
    target_vocabularies=["ICD10", "ICD10CM", "SNOMED"],
    where_mapping="domain_id = 'Condition'",
)
builder.condition_occurrence.person_id.decode_from(
    "diagnoses.patient_id", table="person", allow_nulls=False
)
```

Later column helpers use the retained source positions automatically. Decoding PERSON first establishes all diagnosis rows; a later translation then updates only matching rows without deleting the others. Whole-column helpers or explicit rowsets may contribute multiple sources. Filtering for `Observation` does not route rows to that table: a Condition concept column still requires domain `Condition`.

With `allow_many=True`, translation expands the destination table/rowset, not just the translated column. Each original row keeps its ID for the first mapping; additional mappings get fresh Builder IDs. Other values and resolution metadata are duplicated, and column-owned lineage remains aligned. Existing decodes and foreign-key references continue to identify the original ID, not all expanded rows; a decode is still a scalar lookup. Later source helpers follow the expanded alignment. Repeating the same translation reuses stable ordinal branches without multiplying rows. Existing row order and IDs stay unchanged; genuinely new branches append. Existing branches excluded by later filters remain untouched.

The returned resolution's zero-based `input_row` identifies the pre-translation target row for every result. Missing/unmatched input retains one unknown row unless an explicit predicate excludes it. Expansion works with whole-column, rowset and same-table `omop.` sources. Any mapping metadata, standardness, structural or ID-allocation failure leaves data, IDs, decodes, lineage and existing resolutions unchanged. Destination type/length problems retain the translated values and branches with Issues.

This changes previous ambiguity handling: multiple matching mapping rows now select the first by default, rather than raising. Choose `allow_many=True` to retain all mappings. Prefix-list validation remains strict.

### Unique entities, fills and datetime parts

```python
builder.location.location_source_value.copy_from("demographics.lsoa", unique_only=True)
builder.location.location_id.save_decode()
location_decode = builder.get_decode("location")

builder.person.person_id.save_decode(
    source_keys=["demographics.sde", "demographics.patient_id"]
)
builder.person.ethnicity_concept_id.fill_with(value=0)
builder.person.birth_datetime.construct_datetime_from(
    year_column="demographics.year_of_birth",
    month_column="demographics.month_of_birth",
    day_column="demographics.day_of_birth",
    month_fallback=6,
    day_fallback=15,
)
```

Unique construction must run before any other construction for that target table. It preserves distinct non-null source values in first-seen order across chunks, allocates IDs, and retains a source-value-to-ID crosswalk. Later column operations use those first-occurrence source rows; they do not expand the table again. `save_decode()` returns the established IDs; `builder.lookup_ids("location", keys)` uses the retained crosswalk when constructing foreign keys. `get_decode()` replaces the old getter name without an alias. It returns a detached Series indexed by the registered source key(s); the result snapshot's `crosswalks` field retains its existing name.

For the notebook's LOCATION/CARE_SITE decodes, populate PERSON links in source order after establishing PERSON rows:

```python
builder.get_decode("location")  # inspect the LSOA -> location_id mapping
builder.get_decode("care_site")  # inspect the SDE -> care_site_id mapping
builder.person.location_id.decode_from(
    "demographics.lsoa", table="location"
)
builder.person.care_site_id.decode_from(
    "demographics.sde", table="care_site"
)
```

`decode_from(source_keys, table, *, ...)` takes the source-key column(s) first and the parent decode second, matching other source-first column helpers. The keyword names remain `source_keys` and `table`. It accepts a source-key string or sequence for composite keys. Whole-column bindings require qualified source keys from one source table; rowset bindings also accept unqualified keys. It uses existing decode entries and never creates new parent IDs. If source-key columns have different names from the registered crosswalk keys, `key_aliases` explicitly maps unqualified source column names to registered key names:

```python
builder.condition_occurrence.visit_occurrence_id.decode_from(
    "diagnoses.encounter_id",
    "visit_occurrence",
    key_aliases={"encounter_id": "spell_id"},
)
```

Aliases change names only; key values and composite-key order must still correspond. `allow_nulls=False` (default) rejects null keys. Opting into `allow_nulls=True` leaves the destination null when any source-key component is null, without dropping source rows or creating parent entities. Non-null unresolved keys, incompatible key names/order still raise before committing; the error explains how to declare aliases. Invalid destination values are retained with Issues. This option does not change the strict `builder.lookup_ids()` API. Keys follow the established destination row alignment, including unique first occurrences, selected/expanded rowsets and chunks; successful assignments record that source-row lineage and clear stale vocabulary resolution. The destination uses its usual schema dtype checks.

`builder.lookup_ids()` remains available for standalone lookups using a keys DataFrame or whole-source references. Assigning its output directly to `.data` requires explicit alignment and does not infer column lineage; prefer the column helper for construction.

The bundled synthetic demographics contain 20 people and 15 distinct LSOAs, including five non-adjacent repeated locations, to exercise shared LOCATION IDs.

`fill_with()` requires established rows and checks the scalar against the destination dtype, retaining incompatible values with Issues. Datetime parts use integral calendar components. `year_fallback`, `month_fallback` and `day_fallback` replace only missing/null components. Each fallback must be an integer in the relevant range (year 1..9999, month 1..12, day 1..31); a year source column is still required. Without a year fallback, missing years produce Issues. Malformed, fractional or out-of-range supplied values are never replaced. After fallback, invalid dates (for example 29 February with a non-leap fallback year), remaining missing parts or dates outside the target dtype's representable range are retained as `(year, month, day)` tuples with Issues. These tuples preserve attempted components, including explicit fallbacks, rather than inventing dates or replacing invalid data with nulls. For example:

```python
column.construct_datetime_from(
    "demographics.year_of_birth",
    "demographics.month_of_birth",
    "demographics.day_of_birth",
    year_fallback=2000,  # illustrative caller policy, not a birth-year recommendation
    month_fallback=6,
    day_fallback=15,
)
```

These generic fallbacks are caller policy, separate from Connect-D birth-evidence recipes; that recipe flags a missing supplied birth year rather than inferring it. Construction of a datetime does not separately populate `year_of_birth`/`month_of_birth`/`day_of_birth`.

### Finalising scaffold output

`result = builder.finalise()` assembles the tables and takes independent snapshots of tables, lineage and retained crosswalks. `result.report` includes:

- `status`: `"issues"` when checks find problems, otherwise `"incomplete"`.
- `checks_passed`: whether the performed checks found issues.
- `complete`: always `False`; scaffold assembly is not a full-CDM transformation.
- `output_mode`: `"scaffold"` for generic manual construction.
- CDM version/provenance, row counts, and reserved empty terminology/mapping versions.
- Actionable issues with a code, table/column, zero-based row positions, and message.

Issue `scope` distinguishes target-table rows, crosswalk entries, and submitted lineage rows. Checks cover schema order/dtypes, required values, lengths, date-only fields, primary-key uniqueness across batches, non-vocabulary foreign keys, dangling crosswalk IDs, duplicate source branches, duplicate row links, conflicting establishing sources, and dangling lineage row positions.

`result.issues` also retains the Valediction data Issues, including unmapped translations. The report includes those failures and does not report checks as passed while they remain. Finalisation never discards or repairs invalid values.

**Generic scaffold finalisation does not check vocabulary foreign keys or concept metadata.** The report lists them and other omitted checks explicitly. Empty CONCEPT tables are not a terminology resource. Real concept/relationship resources and mapping provenance must be supplied to the relevant recipe's resolver.

A report describes its snapshot at finalisation time. Result DataFrames remain mutable for local inspection; modifying them does not recalculate that report. Call `finalise()` again to check changes to Builder working tables. Neither these row-level reports nor crosswalks are anonymised export artefacts.

## Foundation verification and PERSON handover

The foundation is verified on Python 3.13 with 110 targeted foundation/mapping tests and 201 offline tests passing in total. Three NHSBSA network integration tests were excluded. OMOP modules pass type-checking with untyped third-party import diagnostics excluded, plus the repository's Black/Ruff checks for modules and foundation tests.

A wheel built with the project's Hatchling backend was installed into an isolated target directory. From outside the checkout, it loaded the exact pinned JSON snapshot, created all 42 typed tables, validated the bundled synthetic input, and exercised the public toolbox, expanded rowsets, lineage, and scaffold reporting without changing source files or eagerly importing the path-backed dataset. This is not a multi-version Python test matrix or clinical ETL certification.

The original PERSON handover decisions are now resolved for the implemented slice as follows; more complete NHS concept coverage remains follow-on work:

| Decision | Required outcome before implementation |
| --- | --- |
| Source identity | Dictionary v1.0 supplies a 32-character patient identifier and a three-character SDE. Combine them with a separator within `person_source_value`'s 50-character limit, retaining the full `(SDE, PATIENT_ID)` crosswalk without further truncation. Cross-site patient reconciliation is a separate policy, not implied by ID allocation. |
| Missing birth year | Retain the person with Issues; do not manufacture a year or discard the person. Bundled synthetic birth years are already complete. |
| Partial birth dates | Preserve source components; construct birth datetime under THEMIS and retain imputation provenance. Invalid supplied dates remain attempted component tuples with Issues. |
| Birth sex and gender | Use stated gender only by explicit project decision; report the departure from OMOP's birth-sex convention and preserve birth sex locally. |
| Concepts and ethnicity | Require verified resources and reviewed Race mappings. Source and target concept IDs are distinct; unresolved mappings produce null plus an Issue, while explicit zero mappings remain zero. |
| Completion boundary | Only LOCATION/PERSON can be scoped-complete. Whole-CDM completion, other clinical recipes and vocabulary loading are not claimed. |

Terminology and mapping versions are independent of CDM version. Real resources must cover concept existence, validity, domain, and standardness; an empty CONCEPT table is not sufficient. LOCATION geography, observation periods, visits, and clinical event recipes remain separate follow-on work.

## Source and scope

The snapshot is derived from OHDSI CommonDataModel release [v5.5.0](https://github.com/OHDSI/CommonDataModel/tree/v5.5.0/inst/csv), pinned to commit `ba3dc1b651cc243279052bca3d051485c3ec1136`.

It contains all 42 tables and 456 fields in the release's table/field CSVs, including the `CDM`, `VOCAB`, and `RESULTS` schema categories. Table and column order follow the specifications. No clinical mappings or pandas dtype policy are included.

Every table and field was checked against the pinned CSVs. The offline tests also pin the resulting snapshot's SHA256 to detect unreviewed metadata changes.

The snapshot retains:

- Table schema category and required status.
- Ordered column names and source CDM datatype spellings.
- Numeric `varchar(n)` limits as `max_length`.
- Required fields, primary keys, and foreign-key table/column targets.
- Concept-domain/class restrictions as lists.
- Source commit, URLs, and SHA256 checksums.

`max_length: null` means no numeric character limit is specified by that datatype. In particular, `varchar(MAX)` retains its source spelling: its actual storage limit is database-specific, not an assertion of unlimited capacity.

Names and foreign-key references are lowercased. Boolean values are normalised. The literal `NA` in restriction metadata becomes an empty list, and comma-separated restrictions become separate entries. CDM datatype case is preserved, including the upstream `Integer` spelling on `visit_occurrence.visit_type_concept_id`.

Upstream flags are preserved, not inferred. For example, `vocabulary.vocabulary_id` is marked as a primary key but not a required field in the pinned CSV. A later Schema/output validator must consider key constraints separately from these flags. This snapshot is structural metadata; it does not replace the official clinical ETL conventions or establish standard-vocabulary conformity.

## Reproduce the snapshot

The standalone generator uses Python's standard library and requires no additional dependencies. It refuses inputs whose bytes differ from the pinned checksums. It writes deterministic UTF-8 JSON with LF line endings and no timestamp or local filesystem paths.

From the repository root, download the two public specifications into a temporary directory of your choice. These commands use `C:\Temp\connectd-omop-schema` as an example; create that directory first.

```powershell
rtk proxy curl.exe --fail --location --output C:\Temp\connectd-omop-schema\OMOP_CDMv5.5_Table_Level.csv https://raw.githubusercontent.com/OHDSI/CommonDataModel/ba3dc1b651cc243279052bca3d051485c3ec1136/inst/csv/OMOP_CDMv5.5_Table_Level.csv
rtk proxy curl.exe --fail --location --output C:\Temp\connectd-omop-schema\OMOP_CDMv5.5_Field_Level.csv https://raw.githubusercontent.com/OHDSI/CommonDataModel/ba3dc1b651cc243279052bca3d051485c3ec1136/inst/csv/OMOP_CDMv5.5_Field_Level.csv
rtk proxy python tools\generate_omop_schema.py C:\Temp\connectd-omop-schema\OMOP_CDMv5.5_Table_Level.csv C:\Temp\connectd-omop-schema\OMOP_CDMv5.5_Field_Level.csv src\connectd\omop\schemas\5.5.json
rtk proxy python -m pytest tests\test_07_omop_foundation.py -q
```

Network access is only needed to obtain the public development inputs. Loading the bundled snapshot will not require downloading the schema at runtime.

The generator lives in [tools/generate_omop_schema.py](../tools/generate_omop_schema.py). It is repository development tooling, not a package API. Existing package build rules include the generated snapshot under `src\connectd`.
