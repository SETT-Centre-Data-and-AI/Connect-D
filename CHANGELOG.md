## v0.3.1 (2026-12-04)

### Feat

- **installation-guide**: added pip install from git

## v0.3.0 (2026-12-04)

### Feat

- **migration**: migration & package upload

## v0.2.3 (2026-10-28)

### Feat

- **dictionary**: changed enumeration 'NA' to 'SOD' for sodium to protect against null import

## v0.2.2 (2026-10-28)

### Feat

- **dictionary**: updated lab_test result_class enumerations

## v0.2.1 (2026-10-28)

### Feat

- **dictionary**: updated with additional lab tests

## v0.2.0 (2026-10-27)

### Feat

- **build**: added build.bat
- **__init__.py**: cleaned init
- **build**: added build.bat to publish locally
- **support**: added get vocabulary and strip_invalid_ICDs functions
- **vocabularies**: split ICD into ICD10 & ICD10CM - to add ICD stripper function
- **dataset**: added total timer
- **vocabularies**: added destination_of_discharge for historical statuses
- **vocabularies**: extended to include CIM10
- **housekeeping**: allowed KCD7 and ICD10CM in ICD vocabularies
- **__init__.py**: added import
- **refactor**: refactored to allow item-level validation in addition to dataset-level, with shared modularised elements
- **validation**: tweaked additional validation readout
- **dictionary**: updated dictionary to v1.9 template with 'Required' column
- **validation**: removed duplication of iter_chunk code by making use of upcoming Valediction overrides in 1.9.1
- **progress**: improved alignment
- **support-alternative-foreign-key-and-vocabulary-metadata**: Require Valediction 1.9 and consume its list-based vocabulary and FK metadata. Validate each source FK against any configured target while preserving composite-key pairing, optional-null behavior, and chunked target-key caching. Defer dtype conversion until Connect-D’s extended checks finish, and keep progress counts aligned for cached and skipped FK phases
- **validation**: added foreign_key checks
- **validation**: added vocabulary checks
- **progress**: added progress bars for further checks
- **validation**: fixed data dictionary and tweaked item validated bahviour
- **validation**: sets all items to False until additional_validation completes
- **icd**: added removal of '.' characters
- **dictionary**: corrected enumerations/vocabs in dictionary and updated synthetic dataset
- **config.py**: added vocabulary map
- **vocabularies**: added LOINC
- **vocabularies**: added UCUM by direct Athena search download
- **vocabularies**: added dm+d
- **vocabularies**: added a number of vocabularies, plus housekeeping imports for ICD, SNOMED, and API import for BNF
- **synthetic**: changed patient_id to hash representations
- **synthetic**: added create_synthetic_dataset
- **skeleton**: implemented validation skeleton, enumeration checks, and synthetic data for testing
- **dataset**: added Connect-D specific .validate() function
- **dataset**: imports data by default
- **dataset**: established dataset class

### Fix

- **init**: got correct version
- **vocabularies**: added historical value to admission_source
- **vocabularies**: added historical chief complaints
- **vocabularies**: added 98/99 codes as not applicable/not known to relevant dictionaries
- **vocabularies**: fixed acuity, ed_arrival_mode, ed_discharge_destination, ed_discharge_status
- **vocabularies**: fixed ICD import to allow extensions
- **dictionary**: allowed treatment function codes for speciality to account for old usage

### Refactor

- **helpers.py**: refactored helper functions out of validation.py
