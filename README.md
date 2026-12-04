<p align="center">
  <img src="docs/images/connectd.png" alt="Connect-D", width=300>
</p>

# Connect-D

Connect-D builds on [Valediction](https://github.com/SETT-Centre-Data-and-AI/Valediction) to automation the validation of prepared Connect-D NHS dementia datasets against an integrated data dictionary, and transform data to OMOP CDM v5.5 structure and vocabularies. An NHS organisation or Secure Data Environment (SDE) can use it to validate or identify issues for correction, and produce an OMOP representation of the dataset.

While this package is built specifically to ensure consistency across federated Connect-D datasets with dataset-specific OMOP transformation, the underlying architecture and tooling is designed to be highly reusable - providing a base for python-driven and Valediction-compatible OMOP CDM construction.

The Connect-D data dictionary is bundled with the package and can be downloaded [here](<src/connectd/dictionaries/Connect-D - Data Dictionary v1.0.xlsx>).

_Note: Due to licensing restrictions, the package only bundles some required vocabulary and mapping files in compressed ZIP archives. Other vocabularies that cannot be shared must be downloaded and built before validating or transforming data. See [Vocabulary Licensing](#vocabulary-licensing) for manual extraction instructions. Please contact Wessex SDE / SETT Data & AI Research Unit for assistance if required._

<p align="center">
  <img src="docs/images/Connect-D Data Flow.png" alt="Connect-D data flow and package interaction">
</p>

## Quick Start

```python
# Synthetic data run
from connectd.synthetic import create_synthetic_dataset

dataset = create_synthetic_dataset()
dataset.validate()
dataset.transform_to_omop()
```

```python
# Real run
from connectd import create_dataset

dataset = create_dataset('path_to_folder_of_csv_files')
dataset.validate()
dataset.transform_to_omop()
```

```python
# If issues
print(dataset.issues)
print(dataset.omop.issues)

# Inspect a particular issue
dataset.issues[0].inspect()
dataset.omop.issues[0].inspect()
```

`create_dataset()` accepts a directory of table files or a mapping of table names to pandas DataFrames. All Connect-D tables are required, though they can be empty if no data can be sourced. `validate()` and `transform_to_omop()` functions return `True` when their checks find no issues and `False` otherwise. After transformation, the OMOP Builder is available as `dataset.omop`; individual issues can be investigated with the `dataset.issues.inspect()function`.

## Checks

| Stage | Checks |
| --- | --- |
| Dataset validation | Table & column presence, column data types and required values, primary & foreign keys, Connect-D enumerations, and vocabulary validity. |
| OMOP transformation | Missing required tables and column values, data types, varchar  lengths, primary and foreign keys, data lineage, vocabulary mapping results, OMOP structure validity. |

Validation confirms source values are present in configured inventories; it does not require every value to have an OMOP mapping. Transformation checks do not certify clinical appropriateness or every OMOP CDM requirement. See the [Usage Guide](docs/usage-guide.md) for issue types and remediation.

## Standard Vocabulary Concepts

As translation of NHS data to standard OMOP concepts can be semantically destructive, package transformation can target both standard and non-standard OMOP-supported vocabularies. `dataset.transform_to_omop(enforce_standard_vocabularies=False)` is the default and permits selected non-standard concepts as well as standard concepts, which is designed to better  preserve source meaning. Set this to `True` to produce an OMOP CDM dataset with standard concepts only.

## Vocabulary Licensing

Some vocabularies and mappings cannot be redistributed with Connect-D because their source licences restrict redistribution. They can be obtained from Athena or the relevant provider after registration and acceptance of source-specific terms. Only entries marked `true` in `src/connectd/vocabulary_log.json` are included in the bundled `src/connectd/vocabularies/vocabularies.zip` and `src/connectd/mappings/mappings.zip` archives; entries marked `false` are omitted entirely. The standard private-to-public sync publishes the tracked private `release` branch and its Git history without additional filtering, so non-redistributable CSVs must remain out of commits.

The following vocabularies can be downloaded together as an [Athena export](https://athena.ohdsi.org/vocabulary/list): ICD10, ICD10CM, SNOMED, dm+d (DMD), LOINC, RxNorm, RxNorm Extension and UCUM. UCUM is automatically included in every download, and does not need to be manually ticked. `update_athena_resources()` reads the Athena ZIP directly (or an already extracted export directory), then creates the Connect-D vocabulary inventories and mapping files. The export must include `CONCEPT.csv`, `VOCABULARY.csv` and `CONCEPT_RELATIONSHIP.csv`. There is no need to unzip the Athena archive manually or pass individual CSV files.

BNF is obtained separately from NHSBSA using `update_vocabulary_BNF()`.

```python
from connectd.housekeeping import update_athena_resources, update_vocabulary_BNF

updated_resources = update_athena_resources(r'C:\path_to_athena_export.zip')
update_vocabulary_BNF()
```

`update_athena_resources()` replaces the package's eight Athena-derived vocabulary files and four mapping files. Athena-derived mappings remain subject to their source terms. BNF-to-dm+d/RxNorm mapping is separate work in progress and is not included in this Athena import.

## OMOP Tables

Connect-D currently builds the OMOP targets below from the listed Connect-D source tables. “Required” reflects the current package schema, except that `CDM_SOURCE` is shown as a planned requirement. Its implementation is in progress and the current schema does not yet enforce it. `PERSON` is the only currently built table marked required by the schema.

| OMOP table | Required? | Connect-D source table(s) |
| --- | --- | --- |
| `CDM_SOURCE` | Yes | _planned in future release_ |
| `OBSERVATION_PERIOD` | Yes | _planned in future release_ |
| `PERSON` | Yes | `demographics` |
| `LOCATION` | No | `demographics` |
| `CARE_SITE` | No | `demographics` |
| `VISIT_OCCURRENCE` | No | `inpatient_spells`, `ed_visits`, `appointments` |
| `CONDITION_OCCURRENCE` | No | `diagnoses` |
| `OBSERVATION` | No | `diagnoses` |
| `MEASUREMENT` | No | `lab_tests` |
| `DRUG_EXPOSURE` | No | `prescriptions` |
| `DEATH` | No | `demographics` |

## RAM vs Speed Optimisation

Like Valediction, this package is designed to support RAM optimisation while processing large datasets. By default it loads all data into memory for faster validation and transformation (recommended where RAM availability permits to avoid repeatedly reading source data), but on-demand chunk reading is supported. For a smaller memory footprint, use `create_dataset('path_to_folder_of_csv_files', import_data=False)` to keep data path-backed and imported in chunks during execution (using `chunk_size`).

## Additional Features

Briefly, exploration of elements and data accessibility within the `Dataset` object is shown below.

```python
source_data = dataset["demographics"].data # access a source table DataFrame (if imported)
person_data = dataset.omop["person"].data # access an OMOP table DataFrame
validation_issues = dataset.issues # review issues in source data
transformation_issues = dataset.omop.issues # review issues in OMOP tables
transformation_log = dataset.omop.transform # access the OMOP transformation log
```

## Helper Functions

`strip_invalid_ICDs()` can help to correct ICD-related vocabulary issues in source data where there is site-specific variation in recorded diagnosis codes (note: be sure to first remove whitespace and '.' characters, as per dictionary instructions). For codes that do not exactly match the bundled ICD10 or ICD10CM vocabularies, this function performs a stepwise character truncation of offending values until a match is made; in other words, it 'drags' the diagnosis code up the ICD hierarchy until it is ICD10/ICD10CM-recognised. If a table contains multiple vocabulary types, provide its vocabulary-selector column so only rows marked `I` are processed; without a selector, all non-null codes are considered. The helper returns a copy by default, but modifies the input when `inplace=True`. Review proposed conversions, as removing trailing characters can reduce diagnostic specificity and this helper does not address every kind of coding variation. See the [Usage Guide](docs/usage-guide.md#helper-functions) for details.

## Reusable OMOP toolkit

For end-user convenience, Connect-D transformation runs with one call. However, the underlying architecture and transformation functions are designed to be highly reusable for any custom Valediction-backed dataset. This centres on a `Builder` instantiated against a Valediction `Dataset`, and a column-centric approach whereby target CDM table columns can be constructed one by one. While other approaches would be more performative, we have deployed this approach to prioritise ease of use, maximal reusability, and preservation of data lineage for inspection.

Read the [Reusable OMOP Transformation Toolkit guide](docs/omop-transformation-guide.md) for more on Builder operations, ordering constraints, and vocabulary mapping details.

## Coming soon
- OMOP dataset DDL export to load transformed tables into databases for interoperability with the existing ecosystem of OMOP tooling.
- CDM_SOURCE table generation on release of OMOP dataset
- BNF-to-dm+d/RxNorm mapping

## Resources

- [Valediction documentation](https://github.com/SETT-Centre-Data-and-AI/Valediction)
- [Installation guide](docs/installation-guide.md)
- [Usage Guide](docs/usage-guide.md)
- [OMOP Transformation Guide](docs/omop-transformation-guide.md)
- [Developer Guide](docs/dev-guide.md)

## License

This work is licensed under a [Creative Commons Attribution-NonCommercial 4.0 International License][cc-by-nc]. [![CC BY-NC 4.0][cc-by-nc-shield]][cc-by-nc]

[cc-by-nc]: https://creativecommons.org/licenses/by-nc/4.0/
[cc-by-nc-shield]: https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg

## Authors

Connect-D was developed by Cai Davis and Ananya Pandey at University Hospital Southampton NHS Foundation Trust's Data & AI Research Unit (DAIR), part of the [Southampton Emerging Therapies and Technology (SETT) Centre][sett].

## Acknowledgements
We thank HDRS for project funding and HDRUK for input and critique during development.

This package was developed with funding from the Health Data Research Service (HDRS) through its [Technical Transformation call](https://www.hdrs.com/technical-transformation-projects/). Health Data Research UK (HDRUK) also contributed input and critique as part of a cross-organisation, multidisciplinary collaboration.

[sett]: https://github.com/SETT-Centre-Data-and-AI

<p align="center">
  <a href="https://github.com/SETT-Centre-Data-and-AI">
    <img src="docs/images/SETT Header.png" alt="NHS UHS SETT Centre">
  </a>
</p>
