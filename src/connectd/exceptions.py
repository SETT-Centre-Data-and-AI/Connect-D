class DatasetNotValidatedError(Exception):
    def __init__(
        self,
        message: str = "The dataset has not yet been validated. First run `dataset.validate()`",
    ):
        super().__init__(message)
        self.message = message


class OMOPError(Exception):
    def __init__(
        self,
        message: str = "OMOP construction failed. Review the build instructions and source data.",
    ):
        super().__init__(message)
        self.message = message


class TransformationInstructionError(OMOPError):
    def __init__(
        self,
        message: str = "Invalid transformation instruction. Check the helper arguments and source references.",
    ):
        super().__init__(message)


class TransformationStateError(TransformationInstructionError):
    def __init__(
        self,
        message: str = "This operation is not valid at this build stage. Check the construction order or start a new Builder.",
    ):
        super().__init__(message)


class RowAlignmentError(TransformationInstructionError):
    def __init__(
        self,
        message: str = "Source rows, target rows and lineage are inconsistent. Rebuild the affected table from an unchanged source.",
    ):
        super().__init__(message)


class DecodeError(TransformationInstructionError):
    def __init__(
        self,
        message: str = "Invalid decode instruction. Build the parent decode first and use its registered key names and order.",
    ):
        super().__init__(message)


class NullDecodeKeyError(DecodeError):
    def __init__(
        self,
        message: str = "Decode keys contain nulls. Repair required keys or pass allow_nulls=True to decode_from() for optional links.",
    ):
        super().__init__(message)


class UnresolvedDecodeKeyError(DecodeError):
    def __init__(
        self,
        message: str = "Decode keys could not be resolved. Build the parent entities and their decode before linking them.",
    ):
        super().__init__(message)


class SQLFilterError(TransformationInstructionError):
    def __init__(
        self,
        message: str = "Invalid SQL filter. Check the expression and available columns; use where_source for raw data, where_omop for existing target rows, and where_mapping for mapping metadata.",
    ):
        super().__init__(message)


class ColumnConversionError(OMOPError):
    def __init__(
        self,
        message: str = "Values do not fit the target column. Check its datatype, numeric range, date format and text length.",
    ):
        super().__init__(message)


class OMOPSchemaError(OMOPError):
    def __init__(
        self,
        message: str = "Invalid OMOP schema or target reference. Check the supported CDM version and table/column names.",
    ):
        super().__init__(message)


class VocabularyError(OMOPError):
    def __init__(
        self,
        message: str = "Vocabulary mapping failed. Check the mapping resource, selectors and concept metadata.",
    ):
        super().__init__(message)


class VocabularyIntegrityError(VocabularyError):
    def __init__(
        self,
        message: str = "Invalid vocabulary mapping resource. Supply a complete two-vocabulary CSV with consistent, valid concept metadata.",
    ):
        super().__init__(message)


class VocabularySelectionError(VocabularyError):
    def __init__(
        self,
        message: str = "Invalid vocabulary selection. Use unique existing CSV group prefixes; matching is case-insensitive.",
    ):
        super().__init__(message)


class VocabularyDomainError(VocabularyError):
    def __init__(
        self,
        message: str = "The selected concept has an incompatible domain. Filter eligible concepts before establishing rows or use the correct destination table.",
    ):
        super().__init__(message)


class VocabularyStandardError(VocabularyError):
    def __init__(
        self,
        message: str = "The selected concept is not standard. Supply an allowed mapping to a concept whose standard_concept flag is S.",
    ):
        super().__init__(message)


class AthenaImportError(VocabularyError):
    def __init__(
        self,
        message: str = "Invalid Athena import instructions or content. Check the requested vocabularies, export tables and import options.",
    ):
        super().__init__(message)
