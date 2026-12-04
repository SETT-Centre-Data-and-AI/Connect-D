from pandas import DataFrame

from connectd.config import PATH_VOCABULARIES, VOCABULARY_MAP
from connectd.exceptions import VocabularySelectionError
from connectd.vocabulary import VocabularyResource, read_vocabulary


def get_vocabulary(name: str) -> DataFrame:
    """Load one selected vocabulary from an unprefixed string-column CSV.

    Args:
        name: Registered vocabulary name or vocabulary filename/stem (case-insensitive).

    Raises:
        FileNotFoundError: If the requested vocabulary file does not exist. The error
            identifies the requested name and vocabulary directory.
        VocabularySelectionError: If a filename is ambiguous.
        VocabularyIntegrityError: If the CSV or selected group is invalid.

    Returns:
        DataFrame: Unprefixed inventory fields, read as strings.
    """
    stem = name[:-4] if name.casefold().endswith(".csv") else name
    registered = {
        resource.path.resolve()
        for label, resource in VOCABULARY_MAP.items()
        if label.casefold() == stem.casefold()
    }
    if len(registered) == 1:
        return read_vocabulary(VocabularyResource(registered.pop()))
    paths = [
        path
        for path in PATH_VOCABULARIES.glob("*")
        if path.suffix.casefold() == ".csv" and path.stem.casefold() == stem.casefold()
    ]
    if not paths:
        raise FileNotFoundError(
            f"Vocabulary file not found: {name!r} in {PATH_VOCABULARIES}."
        )
    if len(paths) != 1:
        raise VocabularySelectionError(f"Ambiguous vocabulary filename: {name!r}.")
    return read_vocabulary(paths[0])


def strip_invalid_ICDs(
    data: DataFrame,
    diagnosis_column: str,
    vocabulary_column: str | None = None,
    feedback: bool = True,
    inplace: bool = False,
) -> DataFrame:
    """Replace invalid ICD codes with their longest valid vocabulary prefix.

    Codes are checked against the combined ICD10 and ICD10CM vocabularies. When a
    vocabulary column is provided, only rows whose selector is `I` (case-insensitive)
    are processed. Rows without a matching prefix are left unchanged. Data are copied
    rather than changes being made in place, unless `inplace` is set to True.

    Args:
        data (DataFrame): Input data. The function works on a copy and leaves this
            DataFrame unchanged.
        diagnosis_column (str): Name of the column containing diagnosis codes.
        vocabulary_column (str | None, optional): Name of the column containing
            vocabulary selectors. If omitted, all non-null diagnosis codes are
            considered. Defaults to None.
        feedback (bool, optional): Whether to print the number of replacements and
            each original-to-replacement mapping, or report that no conversions were
            made. Defaults to True.
            inplace (bool, optional): Whether to modify and return `data` itself instead
                of modifying and returning a copy. Defaults to False.

    Returns:
        DataFrame: The input data with eligible codes replaced by their longest valid
            prefix where one is found. If `inplace` is False, this is a copy; otherwise,
            it is the original DataFrame modified in place.

    Raises:
        FileNotFoundError: If either ICD vocabulary file cannot be loaded.
        KeyError: If a requested diagnosis or vocabulary selector column is missing.
    """

    # Prepare data & vocabularies
    output = data if inplace else data.copy()
    icd10 = get_vocabulary("ICD10")
    icd10cm = get_vocabulary("ICD10CM")
    vocabulary_codes = set(icd10["concept_code"].dropna())
    vocabulary_codes.update(icd10cm["concept_code"].dropna())

    # Check supplied columns exist in the DataFrame
    if diagnosis_column not in output.columns:
        raise KeyError(
            f"Diagnosis column '{diagnosis_column}' not found in the DataFrame."
        )
    if vocabulary_column is not None and vocabulary_column not in output.columns:
        raise KeyError(
            f"Vocabulary column '{vocabulary_column}' not found in the DataFrame."
        )

    # Determine eligible rows for processing
    eligible = (
        (
            output[vocabulary_column]
            .astype("string")
            .str.casefold()
            .eq("i")
            .fillna(False)
            & output[diagnosis_column].notna()
        )
        if vocabulary_column is not None
        else output[diagnosis_column].notna()
    )
    # Get unique codes to check for validity
    codes_to_check = output.loc[eligible, diagnosis_column].unique()
    conversions = {}

    # Prepare map of invalid codes to their valid prefixes
    for code in codes_to_check:
        if not isinstance(code, str) or code in vocabulary_codes:
            continue

        for prefix_length in range(len(code) - 1, 0, -1):
            prefix = code[:prefix_length]
            if prefix in vocabulary_codes:
                conversions[code] = prefix
                break

    # Apply conversions to the eligible rows
    if conversions:
        output.loc[eligible, diagnosis_column] = output.loc[
            eligible, diagnosis_column
        ].map(lambda code: conversions.get(code, code))

        if feedback:
            print(f"{len(conversions)} conversions made:")
            for original, mapped in sorted(conversions.items()):
                print(f" - {original} -> {mapped}")
    else:
        if feedback:
            print("No conversions made.")

    return output
