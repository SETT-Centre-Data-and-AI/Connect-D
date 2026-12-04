# Reusable OMOP Transformation Toolkit

[Back to README](../README.md)

Connect-D can transform a validated dataset into OMOP CDM 5.5 with `dataset.transform_to_omop()`. However, the same column-building tools are available and reusable for any custom Valediction-backed `Dataset` through `Builder` for custom transformation pipelines. That is to say, while the primary purpose of this package is to ensure end-user convenience to make harmonisation of federated Connect-D dementia datasets as easy as possible, the underlying transformation architecture is reusable for any dataset.

In other words, Connect-D automates the _preparation-to-OMOP_ transformation gap for Connect-D datasets, but is specifically designed to be reused to make transformation easy collection of data. This guide explains the functioning

## Transformation Approach

The `Builder` takes a validated Connect-D `Dataset`, creates schema-bound OMOP tables, and allows population of target columns from source data with a set of reusable functions. Build operations are this column-centric: each target OMOP column is sequentially populated, and columns and tables can be prepared in the order that suits a pipeline. The only ordering constraint is where a foreign key that resolves to an ID must be first saved in order to call a decode. For example, creating locations from LSOA data and linking to them in a PERSON table first necessitates staging LOCATION by populating with unique LSOAs, and saving a decode to then fill `person.location_id`.

The `Builder` processes source data in chunks, favouring a straightforward, RAM-conscious workflow over maximum throughput. Target data is assembled in memory. It currently accepts a validated Connect-D `Dataset` (`builder = Builder(dataset)`), so is not a general adapter for arbitrary input DataFrames. Transformation functions may also utilise a set of `where` operations for selective filtering, for example when translating ICD10 diagnoses into SNOMEDs to distribute into CONDITION and OBSERVATION tables, as appropriate.

When the a column in a table is targeted for the first time, the table's integer ID is automatically populated and a source-target row 'crosswalk' is established to ensure further column transformations source data from the correct rows. The only exception to this is when populating a table with unique values; in this case, the unique transformation must be conducted first, and the crosswalk maintains a source-target row link between the first source row with each unique value.

| Method | Purpose |
| --- | --- |
| [`copy_from()`](#copy_from) | Copy a source column raw or with basic processing. |
| [`save_decode()`](#save_decode) | Establish entity IDs and register source keys for later lookups. |
| [`decode_from()`](#decode_from) | retrieve IDs from an existing decode, for example to populate a foreign key. |
| [`fill_with()`](#fill_with) | Set a constant value on rows established for the selected source. |
| [`construct_datetime_from()`](#construct_datetime_from) | Build a date or datetime from components, with explicit fallbacks for missing parts. |
| [`map_from()`](#map_from) | Resolve source concept_code or concept_id values from registered vocabulary mappings. |

Methods are called on the destination column, such as `builder.person.year_of_birth.copy_from(...)`. For more detail on filtering, mapping options, and issue inspection, see the relevant sections below.

## Transformation function details

### `copy_from()`

Copies one source columns or a combination, and optionally strip datetime values to dates. Using `unique_only=True` establishes one target row per distinct non-null source value; useful for entity tables holding unique values such as LOCATION.

```python
builder.person.year_of_birth.copy_from("demographics.year_of_birth")
builder.visit_occurrence.visit_start_date.copy_from(
    "inpatient_spells.date_of_admission", strip_time=True
)
```

### `save_decode()`

Creates or reuses IDs for established target rows and associates the source keys with those IDs. Register keys from additional sources when they represent the same target table's row identity.

```python
builder.location.zip.save_decode(source_keys="demographics.lsoa")
```

### `decode_from()`

Looks up an ID from a decode previously registered for a parent target table. Build and save the parent decode first. `allow_nulls=True` permits null source keys for an optional relationship.

```python
builder.person.location_id.decode_from("demographics.lsoa", table="location", allow_nulls=True)
```

### `fill_with()`

Fills rows that have already been established; it does not create rows. Scope the value to a source table when a target table combines data from multiple sources.

```python
builder.visit_occurrence.visit_concept_id.fill_with(9203, where_source_table="ed_visits")
```

### `construct_datetime_from()`

Builds a date or datetime from year, month, and day columns. Supply explicit fallbacks for missing components so the chosen partial-date policy is visible.

```python
builder.person.birth_datetime.construct_datetime_from(
    year_column="demographics.year_of_birth",
    month_column="demographics.month_of_birth",
    day_column="demographics.day_of_birth",
    month_fallback=1,
    day_fallback=1,
)
```

### `map_from()`

Maps source codes through registered mapping files and vocabulary inventories. Select the source and target vocabularies explicitly; use `where_mapping` to restrict eligible concepts, for example by OMOP domain. Unresolved non-null codes are reported as vocabulary issues rather than silently replaced (i.e. a failure to map). To specifically map a code to '0', this must be entered into the mapping csv. Multiple vocabularies can be provided as lists if many are supported.

```python
from connectd.config import PATH_MAPPINGS

builder.person.race_concept_id.map_from(
    "demographics.ethnicity",
    vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
    source_vocabularies="nhs",
    target_vocabularies="race",
    target_column="concept_id", # concept_id is output by default, but other vocabulary columns can be selected
)
```

## Example: LOCATION, PERSON, and VISIT_OCCURRENCE

Build the referenced LOCATION entities and save their decode before using it for PERSON. Then add visits from more than one source table; each operation is scoped to its source rows. An example is given below, or check `dataset.transform_to_omop()` to review the working recipe for Connect-D.

```python
from connectd.omop import Builder

builder = Builder(dataset)  # dataset must have passed dataset.validate()

builder.location.zip.copy_from("demographics.lsoa", unique_only=True)
builder.location.location_id.save_decode(source_keys="demographics.lsoa")

builder.person.person_source_value.copy_from("demographics.patient_id")
builder.person.person_id.save_decode(source_keys="demographics.patient_id")
builder.person.location_id.decode_from(
    "demographics.lsoa", table="location", allow_nulls=True
)
builder.person.year_of_birth.copy_from("demographics.year_of_birth")

builder.visit_occurrence.person_id.decode_from(
    "inpatient_spells.patient_id", table="person"
)
builder.visit_occurrence.visit_concept_id.fill_with(
    9201, where_source_table="inpatient_spells"
)
builder.visit_occurrence.visit_start_date.copy_from(
    "inpatient_spells.date_of_admission", strip_time=True
)
builder.visit_occurrence.visit_occurrence_id.save_decode(
    source_keys="inpatient_spells.spell_id"
)

builder.visit_occurrence.person_id.decode_from("ed_visits.patient_id", table="person")
builder.visit_occurrence.visit_concept_id.fill_with(
    9203, where_source_table="ed_visits"
)
builder.visit_occurrence.visit_start_date.copy_from(
    "ed_visits.arrival_datetime", strip_time=True
)
builder.visit_occurrence.visit_occurrence_id.save_decode(
    source_keys="ed_visits.ed_visit_id"
)

output_issues = builder.finalise()
```

`finalise()` assembles and locks the Builder, returning output-integrity issues. The package's complete Connect-D-to-OMOP recipes, progress reporting, and boolean success result are provided by `dataset.transform_to_omop()`.

## Vocabulary validation and mapping

Dataset validation and OMOP vocabulary mapping answer different questions:

- `dataset.validate()` checks whether source values are allowed by the dictionary and listed in the configured vocabulary inventory. It does not require every listed source code to have an OMOP mapping.
- `map_from()` uses registered mapping edges and vocabulary inventories to resolve codes to concepts. Unmatched non-null values produce `VocabularyMismatch` issues.
- `enforce_standard_vocabularies=False` (the default) permits selected non-standard concepts as well as standard concepts. This can preserve source-specific meaning. Set it to `True` when the target must be standard.

Vocabulary inventories hold concept metadata; mapping files hold code-to-code edges. Keep the two resource types separate so inventories can be reused by multiple mappings. During mapping, specify the registered source and target vocabularies and, where needed, filter eligible concepts by domain:

```python
from connectd.config import PATH_MAPPINGS

builder.person.race_concept_id.map_from(
    "demographics.ethnicity",
    vocabulary_maps=PATH_MAPPINGS / "ETHNICITY.csv",
    source_vocabularies="nhs",
    target_vocabularies="race",
    target_column="concept_id",
)
```

An intentional mapping to concept ID `0` means "No matching concept"; it is different from a missing source value or an unresolved mapping. Keep the original source code in the appropriate source-value column.

## Inspecting transformation results

The finalised Builder contains `builder.issues`, which can be individually examined as per Valediction. The Builder, as well as every table and column, also maintains links between source and target rows, which can be reviewed with `item.lineage`.

Output checks cover schema columns and dtypes, required tables and values, integer ranges, text lengths, date-only fields, primary keys, non-vocabulary foreign keys, crosswalks, and row lineage. These checks do not certify clinical appropriateness, complete vocabulary validity, or database-specific storage constraints. For help understanding issue types and remediation, see the [Usage Guide](usage-guide.md).
