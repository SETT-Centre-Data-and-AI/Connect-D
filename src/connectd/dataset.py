from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pandas import DataFrame
from valediction.datasets.datasets import (
    Dataset as ValeDataset,
)
from valediction.datasets.datasets import (
    DatasetItem as ValeDatasetItem,
)
from valediction.exceptions import DataIntegrityError
from valediction.support import (
    calculate_runtime,
    print_bold_green,
    print_bold_red,
)
from valediction.validation.helpers import _set_nulls
from valediction.validation.issues import Issues
from valediction.validation.validation import Validator as ValeValidator

from connectd.config import PATH_CURRENT_DICTIONARY
from connectd.exceptions import DatasetNotValidatedError
from connectd.progress import Progress
from connectd.validation import additional_validation, validate_item_additional

if TYPE_CHECKING:
    from connectd.omop.builder import Builder


class _ConnectDValidator(ValeValidator):
    def __init__(self, *args, progress_description: str | None = None, **kwargs):
        self._progress_description = progress_description
        super().__init__(*args, **kwargs)

    ### Support ###

    def _Validator__progress_init(self) -> None:
        super()._Validator__progress_init()
        if self._progress_description is not None:
            self.progress.desc = self._progress_description
            if self.progress.enabled and self.progress.bar is not None:
                self.progress.bar.set_description(
                    self._progress_description.removesuffix(":")
                )


class ConnectDDatasetItem(ValeDatasetItem):
    _dataset_owner: Dataset | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_validated = False
        self._additionally_validated = False
        self._foreign_keys_validated = True

    ### Public ###

    def apply_dictionary(self):
        if not self._dtypes_eligible():
            return super().apply_dictionary()
        if self._dtypes_applied:
            return
        validated = self.validated
        self.validated = True
        try:
            super().apply_dictionary()
        finally:
            self.validated = validated

    def import_data(self, *, apply_dtypes: bool = True):
        if not self._dtypes_eligible():
            return super().import_data(apply_dtypes=apply_dtypes)

        super().import_data(apply_dtypes=False)
        if self.is_dataframe:
            object.__setattr__(self, "data", _set_nulls(self.data))
            if apply_dtypes:
                self.apply_dictionary()

    def validate(
        self,
        chunk_size: int | None = 10_000_000,
        feedback: bool = True,
        fail_fast: bool = False,
        *,
        apply_dtypes: bool = True,
    ) -> None:
        dataset = self._dataset_owner
        if dataset is None or dataset.get(self.name) is not self:
            raise ValueError(
                f"Connect-D DatasetItem '{self.name}' must belong to a Dataset "
                "before validation."
            )

        if dataset._base_validation_active:
            self._reset_validation_state()
            self._base_validate(
                chunk_size=chunk_size,
                feedback=feedback,
                fail_fast=fail_fast,
                apply_dtypes=False,
            )
            return

        dataset._connectd_validation_complete = False
        self._reset_validation_state()
        if not dataset._base_validation_active:
            print(f"Validating {self.name}:")
        try:
            self._base_validate(
                chunk_size=chunk_size,
                feedback=feedback,
                fail_fast=fail_fast,
                apply_dtypes=False,
            )
            if self.validated:
                self._additionally_validate(
                    chunk_size=chunk_size or 10_000_000,
                    feedback=feedback,
                    fail_fast=fail_fast,
                    apply_dtypes=apply_dtypes,
                )
                if fail_fast and not self.validated:
                    self.check()
            else:
                self._sync_validation_state()

        except BaseException:
            self.validated = False
            raise
        finally:
            dataset._reattach_item_issues()

    ### Support ###

    def _set_dataset_owner(self, dataset: Dataset) -> None:
        self._dataset_owner = dataset

    def _has_outgoing_foreign_keys(self) -> bool:
        return bool(
            self.table_dictionary
            and any(column.foreign_key for column in self.table_dictionary)
        )

    def _reset_validation_state(self) -> None:
        self._base_validated = False
        self._additionally_validated = False
        self._foreign_keys_validated = not self._has_outgoing_foreign_keys()
        self.validated = False

    def _sync_validation_state(self) -> None:
        self.validated = (
            self._base_validated
            and self._additionally_validated
            and self._foreign_keys_validated
        )

    def _dtypes_eligible(self) -> bool:
        return self._base_validated and self._additionally_validated

    def _base_validate(
        self,
        chunk_size: int | None = 10_000_000,
        feedback: bool = True,
        fail_fast: bool = False,
        *,
        apply_dtypes: bool = True,
    ) -> None:
        dataset = self._dataset_owner
        progress_description = (
            "Validating (base checks):"
            if dataset is not None and not dataset._base_validation_active
            else None
        )
        if progress_description is None:
            try:
                super().validate(
                    chunk_size=chunk_size,
                    feedback=feedback,
                    fail_fast=fail_fast,
                    apply_dtypes=apply_dtypes,
                )
            finally:
                self._base_validated = self.validated
            return

        validator = _ConnectDValidator(
            dataset_item=self,
            table_dictionary=self.table_dictionary,
            chunk_size=chunk_size,
            feedback=feedback,
            fail_fast=fail_fast,
            _padding=self._padding,
            progress_description=progress_description,
        )
        object.__setattr__(self, "validator", validator)
        try:
            validator.validate()
            object.__setattr__(self, "validated", True)
            object.__setattr__(self, "issues", Issues())
            object.__setattr__(self, "_dtypes_applied", False)
            if self.is_dataframe and apply_dtypes:
                self.apply_dictionary()
        except DataIntegrityError:
            object.__setattr__(self, "validated", False)
            object.__setattr__(self, "issues", validator.issues)
            if fail_fast:
                raise
        else:
            object.__setattr__(self, "validated", True)
        finally:
            self._base_validated = self.validated
            object.__setattr__(self, "_validation_runtimes", validator._runtimes)
            try:
                self.check()
            except DataIntegrityError:
                pass

    def _additionally_validate(
        self,
        chunk_size: int = 10_000_000,
        feedback: bool = True,
        fail_fast: bool = False,
        apply_dtypes: bool = True,
    ) -> None:
        dataset = self._dataset_owner
        if dataset is None or dataset.get(self.name) is not self:
            raise ValueError(
                f"Connect-D DatasetItem '{self.name}' must belong to a Dataset "
                "before additional validation."
            )

        try:
            result = validate_item_additional(
                dataset,
                self,
                chunk_size=chunk_size,
                feedback=feedback,
                fail_fast=fail_fast,
                apply_dtypes=apply_dtypes,
            )
        finally:
            if feedback:
                print("\n", end="")
        self._additionally_validated = result.additionally_validated
        self._foreign_keys_validated = result.foreign_keys_validated
        if result.issues:
            self.issues.extend(result.issues)
            dataset._connectd_validation_complete = False
            if fail_fast:
                self.check()
        self._sync_validation_state()


class Dataset(ValeDataset):
    def __init__(self):
        super().__init__()
        self._base_validation_active = False
        self._connectd_validation_complete = False
        self._omop = None

    ### Properties ###

    @property
    def omop(self) -> Builder | None:
        """Return the Builder produced by the most recent OMOP transformation."""
        return self._omop

    @property
    def validated(self) -> bool:
        base_validated = super().validated
        if self._base_validation_active:
            return base_validated
        return self._connectd_validation_complete and base_validated

    ### Public ###

    @classmethod
    def create_from(
        cls,
        dataset: str | Path | dict[str, DataFrame],
        import_data: bool = True,
        require_all_tables: bool = True,
    ) -> "Dataset":
        """Create a Dataset from a path (file/dir of files) or dictionary of {name:

        DataFrame}.
        """

        # Check Path is valid (folder)
        if isinstance(dataset, (str, Path)):
            dataset_path = Path(dataset)
            if not dataset_path.is_dir():
                raise ValueError(
                    f"Provided dataset path '{dataset}' is not a valid directory."
                )

        # Create Dataset
        instance = super().create_from(dataset=dataset)
        instance.import_dictionary(PATH_CURRENT_DICTIONARY)

        if require_all_tables:
            present_tables = {item.name.strip().casefold() for item in instance}
            missing_tables = [
                table.name
                for table in instance.dictionary
                if table.name.strip().casefold() not in present_tables
            ]
            if missing_tables:
                missing_list = ", ".join(missing_tables)
                raise ValueError(
                    "Dataset is missing required table(s): "
                    f"{missing_list}. Include every dictionary table, even when empty."
                )

        # Import Data
        if import_data:
            progress = Progress(
                desc="Importing Data",
                est_total=len(instance),
                starting_step="Preparing data import",
            )
            for item in instance:
                progress.begin_step(f"Importing '{item.name}'")
                item.import_data()
                progress.complete_step()
            progress.finish(postfix="Completed Data Import", good=True)
            progress.close()
            print("\n", end="")

        return instance

    def add(
        self,
        item: ValeDatasetItem,
        *,
        overwrite: bool = False,
    ) -> None:
        super().add(item, overwrite=overwrite)
        self._connectd_validation_complete = False
        if isinstance(item, ConnectDDatasetItem):
            item._set_dataset_owner(self)

    def validate(
        self,
        chunk_size: int = 10_000_000,
        feedback: bool = True,
        fail_fast: bool = False,
    ) -> bool:
        """
        Summary:
            Validate data in the Connect-D `Dataset`, first through Valediction,
            and then with specific Connect-D vocabulary, enumeration and foreign-key
            checks.

        Arguments:
            chunk_size (int): Size of chunks for validating data to optimise RAM usage.
            feedback (bool): Provide user feedback on progress (default: True)
            fail_fast (bool): Stop after the first issue and raise with the partial
                issues (default: False)

        Returns:
            bool: True if the dataset is valid, False otherwise.

        Raises:
            DataIntegrityError: If there is an issue with the integrity of the data
            DataDictionaryImportError: If there is an issue with importing the dictionary
        """

        validation_start = datetime.now()
        self._connectd_validation_complete = False
        self._base_validation_active = True
        try:
            super().validate(
                chunk_size=chunk_size,
                feedback=feedback,
                fail_fast=fail_fast,
                apply_dtypes=False,
            )
        finally:
            self._base_validation_active = False

        # Perform additional Connect-D specific validation
        additional_validation(
            self,
            chunk_size=chunk_size,
            feedback=feedback,
            fail_fast=fail_fast,
            apply_dtypes=True,
        )

        self._connectd_validation_complete = all(item.validated for item in self)
        validated = self.validated
        if feedback:
            runtime = calculate_runtime(start=validation_start).message
            message = (
                f"Dataset Validation Completed ({runtime})"
                if validated
                else f"Dataset Validation Completed with Issues ({runtime})"
            )
            printer = print_bold_green if validated else print_bold_red
            printer(message)
            print()
        return validated

    def check_quality(self):
        self.__enforce_validation()
        raise NotImplementedError

    def transform_to_omop(
        self,
        *,
        enforce_standard_vocabularies: bool = False,
        chunk_size: int = 10_000_000,
        feedback: bool = True,
    ) -> bool:
        """Transform this validated dataset and report whether it has no issues.

        The finalised Builder is attached to ``dataset.omop`` whether or not
        issues were found.
        """
        from connectd.transformation import transform_to_omop

        builder, successful = transform_to_omop(
            self,
            chunk_size=chunk_size,
            enforce_standard_vocabularies=enforce_standard_vocabularies,
            feedback=feedback,
        )
        self._omop = builder
        return successful

    ### Support ###

    def _reattach_item_issues(self) -> None:
        self.issues = Issues()
        for item in self:
            self.issues.extend(item.issues)

    @staticmethod
    def _make_item(
        name: str | None,
        data: str | Path | DataFrame,
    ) -> ConnectDDatasetItem:
        item = ValeDataset._make_item(name=name, data=data)
        return ConnectDDatasetItem(name=item.name, data=item.data)

    @classmethod
    def _items_from_pathlike(cls, path: Path) -> list[ConnectDDatasetItem]:
        items = super()._items_from_pathlike(path)
        return [cls._make_item(name=item.name, data=item.data) for item in items]

    def __enforce_validation(self):
        if not self.validated:
            raise DatasetNotValidatedError()
