import pytest  # noqa
import support as support  # noqa
from typing import Any  # noqa

from connectd.config import VOCABULARY_MAP


# Helpers
def helper_xxx() -> None:
    pass


# Fixtures
@pytest.fixture(params=[None, "xxx"], ids=["test_none", "test_xxx"])
def arg_name_xxx(request: pytest.FixtureRequest) -> Any:
    return request.param


### ====================== ###
### ---------TESTS---------###
### ====================== ###


def test_check_dictionary_vocabularies_mapped():
    dataset = support.create_synthetic_dataset(import_data=False)
    dictionary = dataset.dictionary

    referenced_vocabularies = set()
    for table in dictionary:
        for column in table:
            if column.vocabulary:
                referenced_vocabularies.update(column.vocabulary)

    unmapped_vocabularies = referenced_vocabularies - VOCABULARY_MAP.keys()
    assert not unmapped_vocabularies, (
        "Dictionary vocabularies are missing from VOCABULARY_MAP: "
        f"{sorted(unmapped_vocabularies)}"
    )

    missing_files = {
        vocabulary: resource.path
        for vocabulary, resource in VOCABULARY_MAP.items()
        if not resource.path.is_file()
    }
    assert not missing_files, f"Mapped vocabulary files are missing: {missing_files}"

    assert all(
        resource.path.parent.name == "vocabularies"
        for resource in VOCABULARY_MAP.values()
    )


# Run
if __name__ == "__main__":
    pytest.main([__file__])
