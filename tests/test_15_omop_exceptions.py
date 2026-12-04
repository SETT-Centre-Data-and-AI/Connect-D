import ast
import sqlite3
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import pytest
from valediction.io.csv_readers import FrameChunk

import connectd
import connectd.omop
from connectd import config
from connectd.dataset import Dataset
from connectd.exceptions import (
    AthenaImportError,
    ColumnConversionError,
    DatasetNotValidatedError,
    DecodeError,
    NullDecodeKeyError,
    OMOPError,
    OMOPSchemaError,
    RowAlignmentError,
    SQLFilterError,
    TransformationInstructionError,
    TransformationStateError,
    UnresolvedDecodeKeyError,
    VocabularyDomainError,
    VocabularyError,
    VocabularyIntegrityError,
    VocabularySelectionError,
    VocabularyStandardError,
)
from connectd.housekeeping import housekeeping, load_athena_mapping
from connectd.omop import Builder
from connectd.omop.filtering import _where_positions
from connectd.omop.helpers import _convert_column
from connectd.omop.integrity import check_vocabulary_integrity
from connectd.omop.terminology import VocabularyResolver

ERROR_CLASSES = (
    OMOPError,
    TransformationInstructionError,
    TransformationStateError,
    RowAlignmentError,
    DecodeError,
    NullDecodeKeyError,
    UnresolvedDecodeKeyError,
    SQLFilterError,
    ColumnConversionError,
    OMOPSchemaError,
    VocabularyError,
    VocabularyIntegrityError,
    VocabularySelectionError,
    VocabularyDomainError,
    VocabularyStandardError,
    AthenaImportError,
)


@pytest.fixture(scope="module")
def dataset():
    source = Dataset.create_from(
        {
            "demographics": pd.DataFrame(),
            "diagnoses": pd.DataFrame(),
        },
        import_data=False,
        require_all_tables=False,
    )
    for item in source:
        item.validated = True
    source._connectd_validation_complete = True
    assert source.validated
    return source


@pytest.fixture
def mapping(tmp_path, monkeypatch):
    vocabulary_dir = tmp_path / "vocabularies"
    mapping_dir = vocabulary_dir / "mappings"
    mapping_dir.mkdir(parents=True)
    registry = vocabulary_dir / "mappings.json"
    registry.write_text(
        """{
  "mappings": {
    "invented.csv": {
      "source": {"vocabulary": "SOURCE.csv", "prefix": "src"},
      "target": {"vocabulary": "TARGET.csv", "prefix": "dst"}
    }
  }
}""",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "concept_code": ["A"],
            "concept_name": ["Invented source"],
            "concept_id": [100],
            "vocabulary_id": ["TEST_SOURCE"],
            "domain_id": ["Condition"],
            "standard_concept": [""],
            "valid_start_date": ["20000101"],
            "valid_end_date": ["20991231"],
            "invalid_reason": [""],
        }
    ).to_csv(vocabulary_dir / "SOURCE.csv", index=False)
    pd.DataFrame(
        {
            "concept_code": ["B"],
            "concept_name": ["Invented target"],
            "concept_id": [200],
            "vocabulary_id": ["TEST_TARGET"],
            "domain_id": ["Observation"],
            "standard_concept": ["C"],
            "valid_start_date": ["20000101"],
            "valid_end_date": ["20991231"],
            "invalid_reason": [""],
        }
    ).to_csv(vocabulary_dir / "TARGET.csv", index=False)
    path = mapping_dir / "invented.csv"
    pd.DataFrame({"src_concept_code": ["A"], "dst_concept_code": ["B"]}).to_csv(
        path, index=False
    )
    monkeypatch.setattr(config, "PATH_VOCABULARIES", vocabulary_dir)
    monkeypatch.setattr(config, "PATH_MAPPINGS", mapping_dir)
    monkeypatch.setattr(config, "PATH_MAPPING_REGISTRY", registry)
    return path


@pytest.mark.parametrize("error_class", (*ERROR_CLASSES, DatasetNotValidatedError))
def test_exception_message_contract(error_class):
    error = error_class()
    assert error.message == str(error)
    assert error.args == (error.message,)
    assert error.message.strip()
    custom = error_class("Specific context and recovery instructions.")
    assert custom.message == str(custom) == custom.args[0]
    assert str(custom) == "Specific context and recovery instructions."


@pytest.mark.parametrize("error_class", ERROR_CLASSES)
def test_custom_hierarchy_does_not_inherit_specialised_builtin_errors(error_class):
    assert issubclass(error_class, OMOPError)
    for builtin in (ValueError, TypeError, RuntimeError, KeyError, OSError):
        assert not issubclass(error_class, builtin)
    assert error_class.__name__ not in vars(connectd)
    assert error_class.__name__ not in vars(connectd.omop)


def test_semantic_parent_categories():
    assert issubclass(NullDecodeKeyError, DecodeError)
    assert issubclass(UnresolvedDecodeKeyError, TransformationInstructionError)
    assert issubclass(TransformationStateError, TransformationInstructionError)
    for category in (
        VocabularyIntegrityError,
        VocabularySelectionError,
        VocabularyDomainError,
        VocabularyStandardError,
        AthenaImportError,
    ):
        assert issubclass(category, VocabularyError)


def test_sql_errors_chain_the_original_parser_error():
    with pytest.raises(SQLFilterError, match="where_mapping") as raised:
        _where_positions(pd.DataFrame({"value": [1]}), "missing = 1", context="mapping")
    assert type(raised.value) is SQLFilterError
    assert type(raised.value.__cause__) is sqlite3.OperationalError


def test_strict_conversion_utility_uses_guided_errors():
    with pytest.raises(ColumnConversionError) as raised:
        _convert_column(pd.Series(["invalid-number"]), "integer")
    assert type(raised.value) is ColumnConversionError
    assert raised.value.__suppress_context__
    assert "datatype" in raised.value.message


def test_direct_guards_suppress_unrelated_exception_context():
    try:
        raise ValueError("unrelated")
    except ValueError:
        with pytest.raises(SQLFilterError) as raised:
            _where_positions(pd.DataFrame(), "WHERE", context="source")
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_explicit_schema_lookup_and_attribute_protocol(dataset):
    builder = Builder(dataset)
    with pytest.raises(OMOPSchemaError) as raised:
        builder.schema.get_table("not_a_table")
    assert isinstance(raised.value.__cause__, KeyError)
    with pytest.raises(OMOPSchemaError):
        builder.person["not_a_column"]
    assert not hasattr(builder, "not_a_table")
    assert not hasattr(builder.person, "not_a_column")
    with pytest.raises(AttributeError) as attribute:
        _ = builder.not_a_table
    assert isinstance(attribute.value.__cause__, OMOPSchemaError)


def test_decode_errors_have_distinct_recovery_guidance(dataset):
    builder = Builder(dataset)
    builder.get_or_create_ids("location", pd.DataFrame({"LSOA": ["E1"]}))
    with pytest.raises(NullDecodeKeyError, match="allow_nulls=True") as missing:
        builder.lookup_ids("location", pd.DataFrame({"LSOA": [None]}))
    assert type(missing.value) is NullDecodeKeyError
    assert "source rows [0]" in missing.value.message
    with pytest.raises(UnresolvedDecodeKeyError, match="parent entities") as unresolved:
        builder.lookup_ids("location", pd.DataFrame({"LSOA": ["not-registered"]}))
    assert type(unresolved.value) is UnresolvedDecodeKeyError
    with pytest.raises(DecodeError, match="registered key"):
        builder.lookup_ids("location", pd.DataFrame({"OTHER": ["E1"]}))


def test_submitted_rowsets_raise_a_transformation_state_error(dataset):
    builder = Builder(dataset)
    source = pd.DataFrame({"VALUE": ["A"]})
    rows = builder.create_rowset(
        "diagnoses",
        FrameChunk(source, 0, 0, None, None, None, 1, None, 1),
        "observation",
    )
    rows.table.observation_source_value.copy_from("value")
    builder.add_rowset(rows)
    with pytest.raises(TransformationStateError, match="Submitted"):
        rows.table.observation_source_value.fill_with("change")


def test_target_filter_on_new_contribution_explains_how_to_establish_rows(
    dataset, mapping, monkeypatch
):
    builder = Builder(dataset)
    source = pd.DataFrame({"VALUE": ["A"]})
    monkeypatch.setattr(
        builder,
        "iterate_source_chunks",
        lambda table: iter([FrameChunk(source, 0, 0, None, None, None, 1, None, 1)]),
    )
    before = builder.observation.data
    with pytest.raises(
        TransformationStateError, match="established source contribution"
    ) as raised:
        builder.observation.observation_concept_id.map_from(
            "diagnoses.value",
            vocabulary_maps=mapping,
            source_vocabularies="src",
            target_vocabularies="dst",
            where_omop="observation_concept_id IS NULL",
        )
    assert "where_mapping" in raised.value.message
    assert type(raised.value) is TransformationStateError
    pd.testing.assert_frame_equal(builder.observation.data, before)


def test_vocabulary_selection_domain_and_standard_errors(mapping):
    resolver = VocabularyResolver.from_csv(mapping, "test", domains=("Condition",))
    options = dict(source_vocabularies="src", target_vocabularies="dst")
    with pytest.raises(VocabularySelectionError, match="available:"):
        resolver.resolve(
            pd.Series(["A"]), "test", **{**options, "source_vocabularies": "absent"}
        )
    with pytest.raises(VocabularyDomainError, match="do not route") as domain:
        resolver.resolve(pd.Series(["A"]), "test", **options)
    assert "Condition" in domain.value.message and "Observation" in domain.value.message
    unrestricted = VocabularyResolver.from_csv(mapping, "test")
    with pytest.raises(VocabularyStandardError, match="not standard"):
        unrestricted.resolve(
            pd.Series(["A"]), "test", **options, enforce_standard_vocabularies=True
        )


def test_invalid_mapping_dates_chain_the_parse_error(mapping):
    target_inventory = mapping.parent.parent / "TARGET.csv"
    target_inventory.write_text(
        target_inventory.read_text().replace("20000101", "not-a-date")
    )
    with pytest.raises(VocabularyIntegrityError, match="validity dates") as raised:
        VocabularyResolver.from_csv(mapping, "test")
    assert isinstance(raised.value.__cause__, ValueError)


def test_mapping_encoding_errors_are_custom_and_chained(tmp_path):
    mapping = tmp_path / "invalid.csv"
    mapping.write_bytes(b"\xff")
    with pytest.raises(VocabularyIntegrityError) as raised:
        VocabularyResolver.from_csv(mapping, "test")
    assert isinstance(raised.value.__cause__, UnicodeError)


def test_filesystem_archive_errors_remain_native(tmp_path, monkeypatch):
    absent = tmp_path / "absent.csv"
    with pytest.raises(FileNotFoundError):
        VocabularyResolver.from_csv(absent, "test")
    with pytest.raises(NotADirectoryError):
        check_vocabulary_integrity(tmp_path / "absent-directory")
    archive = tmp_path / "invalid.zip"
    archive.write_text("not a zip")
    mapping_directory = tmp_path / "mappings"
    mapping_directory.mkdir()
    monkeypatch.setattr(housekeeping, "PATH_MAPPINGS", mapping_directory)
    monkeypatch.setattr(
        housekeeping,
        "PATH_MAPPING_REGISTRY",
        tmp_path / "mappings.json",
    )
    with pytest.raises(BadZipFile):
        load_athena_mapping(
            archive,
            output_path=mapping_directory / "output.csv",
            source_vocabulary="TEST_SOURCE",
            target_vocabulary="TEST_TARGET",
            source_prefix="src",
            target_prefix="dst",
        )


def test_import_instruction_errors_are_custom(tmp_path):
    with pytest.raises(AthenaImportError, match="overwrite must be a bool"):
        load_athena_mapping(
            tmp_path,
            output_path=tmp_path / "output.csv",
            source_vocabulary="TEST_SOURCE",
            target_vocabulary="TEST_TARGET",
            source_prefix="src",
            target_prefix="dst",
            overwrite="yes",
        )


def test_scoped_intentional_raises_have_explicit_causes():
    root = Path(__file__).resolve().parents[1] / "src" / "connectd"
    files = [
        *root.joinpath("omop").glob("*.py"),
        root / "housekeeping" / "housekeeping.py",
        root / "housekeeping" / "housekeeping_support.py",
    ]
    native_filesystem = {
        "FileNotFoundError",
        "PermissionError",
        "NotADirectoryError",
        "FileExistsError",
    }
    generic = {"ValueError", "TypeError", "RuntimeError", "KeyError", "OverflowError"}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots = (
            [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "load_athena_mapping"
            ]
            if path.name == "housekeeping.py"
            else [tree]
        )
        for node in (child for root_node in roots for child in ast.walk(root_node)):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            if isinstance(node.exc.func, ast.Name):
                if node.exc.func.id in native_filesystem:
                    continue
                assert node.exc.func.id not in generic, f"{path.name}:{node.lineno}"
            assert node.cause is not None, f"{path.name}:{node.lineno}"
