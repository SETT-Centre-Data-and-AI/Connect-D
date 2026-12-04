from enum import Enum


class ConnectDIssueType(Enum):
    ENUMERATION_MISMATCH = "EnumerationMismatch"
    VOCABULARY_MISMATCH = "VocabularyMismatch"
    FOREIGN_KEY_MISMATCH = "ForeignKeyMismatch"
