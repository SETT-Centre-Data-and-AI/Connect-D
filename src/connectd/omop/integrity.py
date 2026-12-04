import csv
from pathlib import Path

from connectd.config import PATH_MAPPINGS, PATH_VOCABULARIES
from connectd.exceptions import VocabularyIntegrityError
from connectd.vocabulary import (
    _validate_mapping_columns,
    _validate_vocabulary_columns,
)


def _check_file(path: Path, *, mapping: bool) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            headers = next(csv.reader(stream, strict=True), [])
        except (csv.Error, UnicodeError) as error:
            raise VocabularyIntegrityError(
                f"{path}: invalid CSV header: {error}"
            ) from error
    if mapping:
        _validate_mapping_columns(headers, path)
    else:
        _validate_vocabulary_columns(headers, path)


def check_vocabulary_integrity(resource: str | Path | None = None) -> None:
    """Validate selected vocabulary/mapping headers or explicitly scan a directory."""
    path = PATH_VOCABULARIES if resource is None else Path(resource)
    if path.is_file():
        _check_file(path, mapping=path.parent == PATH_MAPPINGS)
        return
    if not path.is_dir():
        raise NotADirectoryError(
            f"Vocabulary directory does not exist: {path}"
        ) from None
    for candidate in sorted(path.iterdir()):
        if candidate.is_file() and candidate.suffix.casefold() == ".csv":
            _check_file(candidate, mapping=False)
    if resource is None and PATH_MAPPINGS.is_dir():
        for candidate in sorted(PATH_MAPPINGS.iterdir()):
            if candidate.is_file() and candidate.suffix.casefold() == ".csv":
                _check_file(candidate, mapping=True)
