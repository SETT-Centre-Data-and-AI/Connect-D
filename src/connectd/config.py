from pathlib import Path

from connectd.resource_archives import resource_directories
from connectd.vocabulary import VocabularyResource

PATH_ROOT = Path(__file__).parents[2]
PATH_PACKAGE = Path(__file__).parents[0]

# Dictionaries
CURRENT_DICTIONARY_VERSION = "v1.0"
PATH_DICTIONARIES = PATH_PACKAGE / "dictionaries"
PATH_CURRENT_DICTIONARY = (
    PATH_DICTIONARIES / f"Connect-D - Data Dictionary {CURRENT_DICTIONARY_VERSION}.xlsx"
)

# Synthetic Data
PATH_SYNTHETIC = PATH_PACKAGE / "synthetic"

# Vocabularies
PATH_VOCABULARY_LOG = PATH_PACKAGE / "vocabulary_log.json"
PATH_VOCABULARIES, PATH_MAPPINGS = resource_directories(
    PATH_PACKAGE, PATH_VOCABULARY_LOG
)
PATH_MAPPING_REGISTRY = PATH_VOCABULARY_LOG
VOCABULARY_MAP = {
    "NHS: Acuity": VocabularyResource(PATH_VOCABULARIES / "ACUITY.csv"),
    "NHS: Admission Method": VocabularyResource(
        PATH_VOCABULARIES / "ADMISSION_METHOD.csv"
    ),
    "NHS: Admission Source": VocabularyResource(
        PATH_VOCABULARIES / "ADMISSION_SOURCE.csv"
    ),
    "NHS: ED Arrival Mode": VocabularyResource(
        PATH_VOCABULARIES / "ED_ARRIVAL_MODE.csv"
    ),
    "BNF": VocabularyResource(PATH_VOCABULARIES / "BNF.csv"),
    "NHS: Chief Complaint": VocabularyResource(
        PATH_VOCABULARIES / "CHIEF_COMPLAINT.csv"
    ),
    "NHS: Discharge Destination": VocabularyResource(
        PATH_VOCABULARIES / "DISCHARGE_DESTINATION.csv"
    ),
    "NHS: Destination of Discharge": VocabularyResource(
        PATH_VOCABULARIES / "DESTINATION_OF_DISCHARGE.csv"
    ),
    "dm+d": VocabularyResource(PATH_VOCABULARIES / "DMD.csv"),
    "NHS: ED Discharge Destination": VocabularyResource(
        PATH_VOCABULARIES / "ED_DISCHARGE_DESTINATION.csv"
    ),
    "NHS: ED Discharge Status": VocabularyResource(
        PATH_VOCABULARIES / "ED_DISCHARGE_STATUS.csv"
    ),
    "NHS: Ethnic Category": VocabularyResource(PATH_VOCABULARIES / "ETHNICITY_NHS.csv"),
    "NHS: Person Gender Stated Code": VocabularyResource(
        PATH_VOCABULARIES / "GENDER_NHS.csv"
    ),
    "NHS: Person Phenotypic Sex": VocabularyResource(
        PATH_VOCABULARIES / "GENDER_NHS.csv"
    ),
    "NHS: Source of Admission": VocabularyResource(
        PATH_VOCABULARIES / "ADMISSION_SOURCE.csv"
    ),
    "ICD10": VocabularyResource(PATH_VOCABULARIES / "DIAGNOSIS_ICD10.csv"),
    "ICD10CM": VocabularyResource(PATH_VOCABULARIES / "DIAGNOSIS_ICD10CM.csv"),
    "LOINC": VocabularyResource(PATH_VOCABULARIES / "LOINC.csv"),
    "RxNorm": VocabularyResource(PATH_VOCABULARIES / "RXNORM.csv"),
    "RxNormX": VocabularyResource(PATH_VOCABULARIES / "RXNORMX.csv"),
    "SNOMED": VocabularyResource(PATH_VOCABULARIES / "DIAGNOSIS_SNOMED.csv"),
    "NHS: Specialty": VocabularyResource(PATH_VOCABULARIES / "SPECIALTY.csv"),
    "NHS: Treatment Function": VocabularyResource(
        PATH_VOCABULARIES / "TREATMENT_FUNCTION.csv"
    ),
    "UCUM": VocabularyResource(PATH_VOCABULARIES / "UCUM.csv"),
}

# BNF
BNF_LEVELS = [
    ("BNF_CHAPTER_CODE", "BNF_CHAPTER", "chapter"),
    ("BNF_SECTION_CODE", "BNF_SECTION", "section"),
    ("BNF_PARAGRAPH_CODE", "BNF_PARAGRAPH", "paragraph"),
    ("BNF_SUBPARAGRAPH_CODE", "BNF_SUBPARAGRAPH", "subparagraph"),
    ("BNF_CHEMICAL_SUBSTANCE_CODE", "BNF_CHEMICAL_SUBSTANCE", "chemical_substance"),
    ("BNF_PRODUCT_CODE", "BNF_PRODUCT", "product"),
    ("BNF_PRESENTATION_CODE", "BNF_PRESENTATION", "presentation"),
]
BNF_API = "https://opendata.nhsbsa.net/api/3/action/package_show"
BNF_PACKAGES = {
    "current": "bnf-code-information-current-year",
    "historic": "bnf-code-information-historic",
    "changes": "bnf-code-information-monthly-changes",
}
