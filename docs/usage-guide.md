# Usage Guide

[Back to README](../README.md)

## Validate & Transform

Supply every table in the Connect-D dictionary, including empty tables with their expected columns. You can pass a directory of table files or a `Dict` mapping of table names to pandas `DataFrame` objects:

```python
from connectd import create_dataset

dataset = create_dataset("path_to_folder_of_csv_files")
dataset.validate()
dataset.transform_to_omop()
```

`dataset.validate()` runs underlying [Valediction checks](https://github.com/SETT-Centre-Data-and-AI/Valediction) followed by Connect-D enumeration, vocabulary-membership, and foreign-key checks. It reports on any issues, or returns `True` only if successful. Use `fail_fast=True` to fail on the first issue; otherwise, validation gathers issues across the dataset. Individual `DatasetItem` objects can be validated by first indexing into the `Dataset`, for example with `dataset['demographics'].validate()`.

Transformation requires a valid dataset. `transform_to_omop()` returns `True` when no transformation or output checks find issues and `False` otherwise. The finalised OMOP collection of tables is available under `dataset.omop`.

## Inspect Issues

Examine dataset-level issues for validation (`dataset.issues`) and OMOP issues for transformation (`dataset.omop.issues`). A successful `validate()` _should_ guarantee that transformation will be issue-free if we've coded this correctly, and OMOP-specific issues would therefore most likely be due to as-yet unmapped concepts. Each `Issue` identifies its type, table, column, and affected rows; call `inspect()` to view the offending values and compare them with the source table.

To find out why an issue was raised, start with its type and use the explanations in [Possible Issues](#possible-issues). For checks provided by Valediction, consult the [Valediction documentation](https://github.com/SETT-Centre-Data-and-AI/Valediction) and search for the issue type to learn which rule is applied. Also check the relevant data-dictionary entry and configured vocabulary or relationship. For transformation issues, inspect the OMOP table values and transformation log to trace the affected target column and the mapping steps that populated it.

The transformation log is automatically maintained to allow examination of every transformation performed.

```python
for issue in dataset.issues:
    print(issue)
    issue.inspect()

if dataset.omop is not None:
    print(dataset.omop.issues)
    print(dataset.omop.transformation_log)
```

## Possible Issues

Valediction reports structural and value issues. The Connect-D package extends this to add checks against its dictionary's enumerations, vocabulary inventories, and foreign-key rules. The examples below provide examples of possible issues in source data and how these could be investigated. Before dealing with issues, we advise reviewing [Valediction](https://github.com/SETT-Centre-Data-and-AI/Valediction) for information about how these are captured. In brief: Each issue is stored as an object that captures row-level indexes and allows inspection of offending values, unless they have a broader representation (such as a missing table or column).

This table provides guidance on how to deal with different issues.

| Issue type | Explanation | How to investigate or fix |
| --- | --- | --- |
| `MissingColumn` | A dictionary-defined column is absent from a table. | Review the data dictionary and ensure all table columns are present in the source data and use expected names (note: these checks are _not_ case-sensitive so you do not need to worry about table or column case). |
| `ExtraColumn` | A table contains a column not defined in the dictionary. | Check for a misspelled or unexpected header; remove or map it outside the validated table. |
| `MissingRequiredValues` | Null values are present in a required column. | Correct source values. |
| `PrimaryKeyNull` | A row's primary-key field has no value. | Supply a valid key or remove the invalid source following review. |
| `PrimaryKeyCollision` | A primary-key value is shared by multiple rows. | Find duplicate records or check construction code, ensuring source keys are unique. |
| `PrimaryKeyContainsWhitespace` | A primary-key value contains whitespace. | Check the identifier format and normalise. |
| `TypeMismatch` | A value cannot be represented using the column's expected data type (e.g. a numeric value with a decimal remainder in an Integer column, or non date-like text in a date column). | Correct the value or source column; ensure the exported type matches the dictionary. |
| `InconsistentDate` | A date value does not conform to the column's expected date format or consistency rules, typically due to a mixture of day-first/month-first string representations of dates. | Correct the source date or use the documented date format. |
| `TextTooLong` | A text value exceeds the column's maximum VARCHAR length. | Review the source and agreed field limit; avoid silent truncation if possible. |
| `EnumerationMismatch` | A categorical value is not one of the dictionary's allowed values. | Check the source coding and apply an approved recode; do not assume similar labels are equivalent. Nulls are allowed if the column is not required. |
| `VocabularyMismatch` | A non-null code is absent from the configured vocabulary inventory. | Verify the code and the selected inventory. Add or correct the inventory entry only when supported by the source vocabulary. |
| `ForeignKeyMismatch` | A row refers to a key that is absent from its referenced table. | Correct the identifier or include the referenced row. For composite keys, check every component and its pairing. |

Validation vocabulary checks establish code membership, not that every code has a mapping to an OMOP concept (this is dealt with later in transformation). See the [OMOP Transformation Guide](omop-transformation-guide.md#vocabulary-validation-and-mapping) for the distinction.

## Foreign-key Relationships

An all-null optional foreign-key tuple is treated as an absent relationship. A partially-null composite key, or a non-null key with no matching target, is reported as `ForeignKeyMismatch`. Check that every composite-key component is paired correctly and that its referenced row is included.

## Synthetic data

Use the bundled fabricated dataset to test package validation and transformation without source data:

```python
from connectd.synthetic import create_synthetic_dataset

dataset = create_synthetic_dataset()
assert dataset.validate() # validate() returns True or False based on the presence of issues.
```

Synthetic data demonstrates package behaviour; it is not clinical data and passing its checks prove only that the package is installed and working.

## Helper Functions

`strip_invalid_ICDs()` accepts a DataFrame and the name of its diagnosis-code column. It checks codes against the combined bundled ICD10 and ICD10CM vocabularies, replacing a non-matching code with its longest valid prefix when one exists; codes without a matching prefix are left unchanged. If the table includes a vocabulary-selector column, pass it so that only rows marked `I` (case-insensitive) are processed. Without a selector, all non-null codes are considered. The helper returns a copy by default; `inplace=True` modifies the supplied DataFrame, and `feedback=False` suppresses its conversion summary. Review any conversion before using it, because removing trailing characters can reduce diagnostic specificity; it is not a general-purpose normaliser for every form of coding variation.

## RAM Optimisation

Like Valediction, this package is designed to allow processing or large datasets even if RAM constraints apply. The starting `create_dataset()` function imports data by default, which is recommended for faster execution, if RAM constraints allow. If constraints apply, set `import_data=False` to utilise lazy loading of path-backed tables and reduce the initial memory footprint (with the caveat that execution speed will be reduced due to repeat data loading). When `False`, validation and the transformation pipeline process data in chunks.
