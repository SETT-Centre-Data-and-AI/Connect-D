from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from valediction.datasets.datasets import Dataset, DatasetItem
from valediction.exceptions import DataIntegrityError
from valediction.io.csv_readers import FrameChunk
from valediction.support import calculate_runtime
from valediction.validation.helpers import (
    _set_nulls,
    create_pk_hashes,
    mask_to_ranges,
)
from valediction.validation.issues import Issues

from connectd.issues import ConnectDIssueType
from connectd.progress import Progress
from connectd.support import (
    _check_enumeration_chunk,
    _check_vocabulary_chunk,
    _prepare_enumeration_columns,
    _prepare_vocabulary_columns,
)

ForeignKeySignature = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class ForeignKeyTarget:
    target_table: str
    target_columns: tuple[str, ...]
    target_item: DatasetItem | None
    target_data_columns: tuple[str, ...] | None


@dataclass(frozen=True)
class ForeignKeyGroup:
    source_item: DatasetItem
    source_columns: tuple[str, ...]
    targets: tuple[ForeignKeyTarget, ...]


@dataclass(frozen=True)
class ItemValidationResult:
    issues: Issues
    additionally_validated: bool
    foreign_keys_validated: bool


def _normalise_name(name: str) -> str:
    return name.strip().casefold()


def _find_header(headers: list[str], expected: str) -> str | None:
    expected_name = _normalise_name(expected)
    return next(
        (header for header in headers if _normalise_name(str(header)) == expected_name),
        None,
    )


def _prepare_foreign_key_groups(
    dataset: Dataset,
    source_items: Iterable[DatasetItem] | None = None,
) -> tuple[
    dict[str, list[ForeignKeyGroup]],
    dict[str, dict[ForeignKeySignature, tuple[str, ...]]],
    dict[ForeignKeySignature, set[int]],
]:
    items_by_name = {_normalise_name(item.name): item for item in dataset}
    groups_by_source: dict[str, list[ForeignKeyGroup]] = {}
    target_columns_by_item: dict[str, dict[ForeignKeySignature, tuple[str, ...]]] = {}
    target_key_cache: dict[ForeignKeySignature, set[int]] = {}

    for source_item in dataset if source_items is None else source_items:
        table_dictionary = source_item.table_dictionary
        if table_dictionary is None:
            continue

        grouped_columns: dict[
            tuple[str, ...],
            tuple[dict[str, str], list[str], dict[str, list[str]]],
        ] = {}
        for column in table_dictionary:
            if not column.foreign_key:
                continue
            references = column.foreign_key or []
            candidates: dict[str, tuple[str, str]] = {}
            for reference in references:
                if reference.count(".") != 1:
                    raise ValueError(
                        f"Invalid foreign key {reference!r} on "
                        f"'{source_item.name}.{column.name}'; "
                        "expected 'TABLE.COLUMN'."
                    )
                target_table, target_column = (
                    component.strip() for component in reference.split(".", maxsplit=1)
                )
                if not target_table or not target_column:
                    raise ValueError(
                        f"Invalid foreign key {reference!r} on "
                        f"'{source_item.name}.{column.name}'; "
                        "expected non-empty 'TABLE.COLUMN' components."
                    )
                target_key = _normalise_name(target_table)
                if target_key in candidates:
                    raise ValueError(
                        f"Duplicate foreign-key target table {target_table!r} on "
                        f"'{source_item.name}.{column.name}'."
                    )
                candidates[target_key] = (target_table, target_column)

            source_data_column = _find_header(source_item.headers, column.name)
            if source_data_column is None:
                continue

            candidate_tables = tuple(sorted(candidates))
            group = grouped_columns.setdefault(candidate_tables, ({}, [], {}))
            target_tables, source_names, target_names_by_table = group
            for target_key, (target_table, target_column) in candidates.items():
                target_tables[target_key] = target_table
                target_names_by_table.setdefault(target_key, []).append(target_column)
            source_names.append(source_data_column)

        for (
            target_tables,
            source_names,
            target_names_by_table,
        ) in grouped_columns.values():
            source_columns = tuple(source_names)
            foreign_key_targets = []
            for target_key, target_table in target_tables.items():
                target_columns = tuple(target_names_by_table[target_key])
                target_item = items_by_name.get(target_key)
                target_data_columns = None
                if target_item is not None:
                    resolved_columns = tuple(
                        _find_header(target_item.headers, column)
                        for column in target_columns
                    )
                    if all(column is not None for column in resolved_columns):
                        target_data_columns = tuple(
                            column for column in resolved_columns if column is not None
                        )

                foreign_key_targets.append(
                    ForeignKeyTarget(
                        target_table=target_table,
                        target_columns=target_columns,
                        target_item=target_item,
                        target_data_columns=target_data_columns,
                    )
                )

            foreign_key_group = ForeignKeyGroup(
                source_item=source_item,
                source_columns=source_columns,
                targets=tuple(foreign_key_targets),
            )
            groups_by_source.setdefault(_normalise_name(source_item.name), []).append(
                foreign_key_group
            )

            for target in foreign_key_targets:
                if (
                    target.target_item is not None
                    and target.target_data_columns is not None
                ):
                    signature = (
                        _normalise_name(target.target_table),
                        tuple(
                            _normalise_name(column) for column in target.target_columns
                        ),
                    )
                    target_columns_by_item.setdefault(
                        _normalise_name(target.target_item.name), {}
                    )[signature] = target.target_data_columns
                    target_key_cache.setdefault(signature, set())

    return groups_by_source, target_columns_by_item, target_key_cache


def _cache_foreign_keys(
    frame,
    target_columns: dict[ForeignKeySignature, tuple[str, ...]],
    target_key_cache: dict[ForeignKeySignature, set[int]],
) -> None:
    for signature, columns in target_columns.items():
        hashes = create_pk_hashes(frame.loc[:, list(columns)].astype("string"))
        target_key_cache[signature].update(
            int(value) for value in hashes.dropna().tolist()
        )


def _record_progress_step(
    progress: Progress,
    state: dict[str, int],
    label: str,
    remaining_steps: int = 0,
) -> None:
    progress.begin_step(label)
    state["completed_steps"] += 1
    progress.retarget_total(state["completed_steps"] + remaining_steps)
    progress.complete_step()


def _record_chunk_progress(
    progress: Progress,
    state: dict[str, int],
    label: str,
    chunk: FrameChunk,
    estimated_phases: int,
    trailing_steps: int = 0,
) -> None:
    progress.begin_step(label)
    state["completed_steps"] += 1
    estimated_chunks = (
        1
        if chunk.total_size is None
        else (
            chunk.estimate_chunk_count()
            if chunk.total_bytes_read is not None
            else max(1, state["completed_steps"])
        )
    )
    estimated_total = estimated_phases * estimated_chunks + trailing_steps
    progress.retarget_total(max(state["completed_steps"], estimated_total))
    progress.complete_step()


def validate_item_additional(
    dataset: Dataset,
    item: DatasetItem,
    chunk_size: int = 10_000_000,
    feedback: bool = True,
    fail_fast: bool = False,
    apply_dtypes: bool = True,
) -> ItemValidationResult:
    issues = Issues()
    vocabulary_cache: dict[Path, frozenset[str]] = {}
    connectd_progress = Progress(
        desc="Validating (vocabularies):",
        est_total=2 + int(apply_dtypes) if item.is_dataframe else None,
        starting_step="Preparing validation checks",
        enabled=feedback,
    )
    connectd_state = {"completed_steps": 0}
    try:
        groups_by_source, target_columns_by_item, target_key_cache = (
            _prepare_foreign_key_groups(dataset, source_items=[item])
        )
        source_groups = groups_by_source.get(_normalise_name(item.name), [])
        enum_columns = _prepare_enumeration_columns(item)
        vocabulary_columns = _prepare_vocabulary_columns(item, vocabulary_cache)
        active_checks = int(bool(enum_columns)) + int(bool(vocabulary_columns))

        if enum_columns:
            connectd_progress.begin_step("Checking enumerations")
        elif vocabulary_columns:
            connectd_progress.begin_step("Checking vocabularies")
        elif apply_dtypes:
            connectd_progress.begin_step("Applying dictionary data types")

        enumeration_issues = validate_enumerations(
            item,
            chunk_size=chunk_size,
            feedback=feedback,
            fail_fast=fail_fast,
            progress_callback=(
                (
                    lambda chunk: _record_chunk_progress(
                        connectd_progress,
                        connectd_state,
                        f"Checking enumerations in '{item.name}'",
                        chunk,
                        estimated_phases=active_checks,
                        trailing_steps=2 - active_checks + int(apply_dtypes),
                    )
                )
                if enum_columns
                else None
            ),
        )
        issues.extend(enumeration_issues)
        if not enum_columns:
            _record_progress_step(
                connectd_progress,
                connectd_state,
                f"Checking enumerations (skipped): '{item.name}'",
            )

        skip_vocabulary = fail_fast and bool(enumeration_issues)
        if vocabulary_columns and not skip_vocabulary:
            connectd_progress.begin_step("Checking vocabularies")
            vocabulary_issues = validate_vocabulary(
                item,
                chunk_size=chunk_size,
                feedback=feedback,
                fail_fast=fail_fast,
                progress_callback=lambda chunk: _record_chunk_progress(
                    connectd_progress,
                    connectd_state,
                    f"Checking vocabularies in '{item.name}'",
                    chunk,
                    estimated_phases=active_checks,
                    trailing_steps=2 - active_checks + int(apply_dtypes),
                ),
                vocabulary_cache=vocabulary_cache,
            )
            issues.extend(vocabulary_issues)
        elif vocabulary_columns:
            _record_progress_step(
                connectd_progress,
                connectd_state,
                f"Checking vocabularies (skipped): '{item.name}'",
            )
            vocabulary_issues = Issues()
        else:
            _record_progress_step(
                connectd_progress,
                connectd_state,
                f"Checking vocabularies (skipped): '{item.name}'",
            )
            vocabulary_issues = Issues()

        additionally_validated = not issues
        if hasattr(item, "_additionally_validated"):
            item._additionally_validated = additionally_validated
            item._sync_validation_state()

        if apply_dtypes:
            should_apply_dtypes = additionally_validated and item.is_dataframe
            _record_progress_step(
                connectd_progress,
                connectd_state,
                (
                    f"Applying '{item.name}'"
                    if should_apply_dtypes
                    else f"Applying Data Types (skipped): '{item.name}'"
                ),
            )
            if should_apply_dtypes:
                item.apply_dictionary()

        connectd_progress.retarget_total(connectd_state["completed_steps"])
        runtime = calculate_runtime(start=connectd_progress.full_start).message
        connectd_progress.finish(
            postfix=(
                f"Completed ({runtime})"
                if additionally_validated
                else f"Completed with issues ({runtime})"
            ),
            good=additionally_validated,
        )
    except BaseException:
        runtime = calculate_runtime(start=connectd_progress.full_start).message
        connectd_progress.finish(
            postfix=f"Connect-D validation interrupted ({runtime})",
            good=False,
            complete=False,
        )
        raise
    finally:
        connectd_progress.close()

    if fail_fast and issues:
        return ItemValidationResult(
            issues=issues,
            additionally_validated=False,
            foreign_keys_validated=not source_groups,
        )

    if not source_groups:
        return ItemValidationResult(
            issues=issues,
            additionally_validated=additionally_validated,
            foreign_keys_validated=True,
        )

    target_items = {_normalise_name(target.name): target for target in dataset}
    fk_phase_count = len(target_columns_by_item) + 1
    first_target_name = next(iter(target_columns_by_item), None)
    fk_starting_step = (
        f"Caching '{target_items[first_target_name].name}' targets"
        if first_target_name is not None
        else f"Checking '{item.name}'"
    )
    fk_progress = Progress(
        desc="Validating (foreign_keys):",
        est_total=(
            fk_phase_count
            if item.is_dataframe
            and all(
                target_items[target_name].is_dataframe
                for target_name in target_columns_by_item
            )
            else None
        ),
        starting_step=fk_starting_step,
        enabled=feedback,
    )
    fk_state = {"completed_steps": 0}
    try:
        for target_name, columns in target_columns_by_item.items():
            target_item = target_items[target_name]
            fk_progress.begin_step(f"Caching '{target_item.name}' targets")
            for chunk in target_item.iterate_data_chunks(
                chunk_size=chunk_size,
                warn=False,
                apply_dtypes=False,
            ):
                frame = _set_nulls(chunk.df.copy())
                _cache_foreign_keys(frame, columns, target_key_cache)
                _record_chunk_progress(
                    fk_progress,
                    fk_state,
                    f"Caching '{target_item.name}' targets",
                    chunk,
                    estimated_phases=fk_phase_count,
                )

        fk_progress.begin_step(f"Checking '{item.name}'")
        foreign_key_issues = validate_foreign_keys(
            item,
            chunk_size=chunk_size,
            feedback=feedback,
            fail_fast=fail_fast,
            progress_callback=lambda chunk: _record_chunk_progress(
                fk_progress,
                fk_state,
                f"Checking '{item.name}'",
                chunk,
                estimated_phases=fk_phase_count,
            ),
            groups=source_groups,
            target_key_cache=target_key_cache,
        )
        fk_progress.retarget_total(fk_state["completed_steps"])
        runtime = calculate_runtime(start=fk_progress.full_start).message
        fk_progress.finish(
            postfix=(
                f"Completed ({runtime})"
                if not foreign_key_issues
                else f"Completed with issues ({runtime})"
            ),
            good=not foreign_key_issues,
        )
    except BaseException:
        runtime = calculate_runtime(start=fk_progress.full_start).message
        fk_progress.finish(
            postfix=f"Foreign-key validation interrupted ({runtime})",
            good=False,
            complete=False,
        )
        raise
    finally:
        fk_progress.close()

    issues.extend(foreign_key_issues)
    return ItemValidationResult(
        issues=issues,
        additionally_validated=additionally_validated,
        foreign_keys_validated=not foreign_key_issues,
    )


def additional_validation(
    dataset: Dataset,
    chunk_size: int = 10_000_000,
    feedback: bool = True,
    fail_fast: bool = False,
    apply_dtypes: bool = False,
) -> None:
    """Perform additional validation specific to Connect-D vocabulary, enumeration, and
    foreign-key checks.

    Arguments:
        dataset (Dataset): The dataset to validate.
        chunk_size (int): Size of chunks for validating data to optimise RAM usage. Defaults to 10_000_000.
        feedback (bool): Provide user feedback on progress (default: True)
        fail_fast (bool): Whether to stop validation on the first failure. Defaults to False.
        apply_dtypes (bool): Apply dictionary dtypes after per-item checks and target-key
            caching, before the final dataset-wide foreign-key check. Defaults to False.

    Returns:
        None
    """

    # Instantiate Issues if it does not exist
    print(f"Validating {len(dataset)} table (extended checks)")
    found_issues = False
    if dataset.issues is None:
        dataset.issues = Issues()

    vocabulary_cache: dict[Path, frozenset[str]] = {}
    groups_by_source, target_columns_by_item, target_key_cache = (
        _prepare_foreign_key_groups(dataset)
    )
    for item in dataset:
        if hasattr(item, "_base_validated"):
            if item.validated and not item._base_validated:
                item._base_validated = True
            item._additionally_validated = False
            item._foreign_keys_validated = (
                _normalise_name(item.name) not in groups_by_source
            )
    max_item_name_length = max((len(item.name) for item in dataset), default=0)
    for item_index, item in enumerate(dataset):
        found_issues |= _validate_additional_item(
            dataset=dataset,
            item=item,
            item_index=item_index,
            chunk_size=chunk_size,
            feedback=feedback,
            fail_fast=fail_fast,
            vocabulary_cache=vocabulary_cache,
            target_columns=target_columns_by_item.get(_normalise_name(item.name), {}),
            target_key_cache=target_key_cache,
            max_item_name_length=max_item_name_length,
            apply_dtypes=apply_dtypes,
        )

    found_issues |= _validate_foreign_key_phase(
        dataset=dataset,
        groups_by_source=groups_by_source,
        target_key_cache=target_key_cache,
        chunk_size=chunk_size,
        feedback=feedback,
        fail_fast=fail_fast,
        max_item_name_length=max_item_name_length,
    )

    if found_issues:
        try:
            dataset.check(readout=True)
        except DataIntegrityError:
            pass


def _apply_dictionary_for_item(
    item: DatasetItem,
    progress: Progress,
) -> None:
    dtype_eligible = getattr(item, "_dtypes_eligible", None)
    can_apply_dtypes = dtype_eligible() if dtype_eligible else item.validated
    should_apply = can_apply_dtypes and item.is_dataframe
    step = (
        f"Applying '{item.name}'"
        if should_apply
        else f"Applying Data Types (skipped): '{item.name}'"
    )
    progress.begin_step(step)
    if should_apply:
        item.apply_dictionary()
    progress.complete_step()


def _validate_additional_item(
    dataset: Dataset,
    item: DatasetItem,
    item_index: int,
    chunk_size: int,
    feedback: bool,
    fail_fast: bool,
    vocabulary_cache: dict[Path, frozenset[str]],
    target_columns: dict[ForeignKeySignature, tuple[str, ...]],
    target_key_cache: dict[ForeignKeySignature, set[int]],
    max_item_name_length: int,
    apply_dtypes: bool = False,
) -> bool:
    name_padding = " " * (max_item_name_length - len(item.name))
    progress = Progress(
        desc=f"Validating {item.name}: {name_padding}",
        est_total=None,
        starting_step="Preparing validation checks",
        enabled=feedback,
    )
    progress_state = {"completed_steps": 0}
    found_issues = False

    try:
        enumeration_columns = _prepare_enumeration_columns(item)
        vocabulary_columns = _prepare_vocabulary_columns(item, vocabulary_cache)
        chunk_checks = []
        if enumeration_columns:
            chunk_checks.append(
                (
                    "Checking enumerations",
                    _check_enumeration_chunk,
                    enumeration_columns,
                )
            )
        if vocabulary_columns:
            chunk_checks.append(
                (
                    "Checking vocabularies",
                    _check_vocabulary_chunk,
                    vocabulary_columns,
                )
            )
        checks_per_chunk = len(chunk_checks) + bool(target_columns)
        skipped_cache_steps = int(not target_columns)
        dtype_steps = int(apply_dtypes)
        if item.is_dataframe:
            progress.retarget_total(
                checks_per_chunk + skipped_cache_steps + dtype_steps
            )

        if checks_per_chunk:
            chunks = iter(
                item.iterate_data_chunks(
                    chunk_size=chunk_size,
                    warn=False,
                    apply_dtypes=False,
                )
            )
            while True:
                progress.begin_step("Loading data chunk")
                try:
                    chunk = next(chunks)
                except StopIteration:
                    break

                if (
                    chunk.total_size is not None
                    and chunk.total_chunks_seen is not None
                    and chunk.total_bytes_read is not None
                ):
                    progress.retarget_total(
                        max(
                            progress_state["completed_steps"],
                            checks_per_chunk * chunk.estimate_chunk_count()
                            + skipped_cache_steps
                            + dtype_steps,
                        )
                    )

                progress.begin_step("Preparing data chunk")
                frame = _set_nulls(chunk.df.copy())
                for step, checker, columns in chunk_checks:
                    progress.begin_step(step)
                    issues = checker(item, chunk, frame, columns, fail_fast)
                    progress_state["completed_steps"] += 1
                    progress.complete_step()

                    if not issues:
                        continue

                    item.issues.extend(issues)
                    dataset.issues.extend(issues)
                    if hasattr(item, "_additionally_validated"):
                        item._additionally_validated = False
                        item._sync_validation_state()
                    else:
                        item.validated = False
                    found_issues = True

                    if fail_fast:
                        item.check()
                if target_columns:
                    progress.begin_step("Caching foreign keys")
                    _cache_foreign_keys(frame, target_columns, target_key_cache)
                    progress_state["completed_steps"] += 1
                    progress.complete_step()

        if not target_columns:
            progress.begin_step("Caching foreign keys (skipped)")
            progress_state["completed_steps"] += 1
            progress.retarget_total(progress_state["completed_steps"] + dtype_steps)
            progress.complete_step()

        if hasattr(item, "_additionally_validated"):
            item._additionally_validated = item._base_validated and not found_issues
            item._sync_validation_state()
            phase_validated = item._base_validated and item._additionally_validated
        else:
            item.validated = item.validated and not item.issues
            phase_validated = item.validated

        if apply_dtypes:
            _apply_dictionary_for_item(item, progress)
            progress_state["completed_steps"] += 1
            progress.retarget_total(progress_state["completed_steps"])

        runtime = calculate_runtime(start=progress.full_start).message
        progress.finish(
            postfix=(
                f"Completed ({runtime})"
                if phase_validated
                else f"Completed with issues ({runtime})"
            ),
            good=phase_validated,
        )
    except BaseException:
        for pending_index in range(item_index, len(dataset)):
            pending_item = dataset[pending_index]
            if hasattr(pending_item, "_additionally_validated"):
                pending_item._additionally_validated = False
                pending_item._sync_validation_state()
            else:
                pending_item.validated = False
        runtime = calculate_runtime(start=progress.full_start).message
        progress.finish(
            postfix=f"Additional Validation Interrupted ({runtime})",
            good=False,
            complete=False,
        )
        raise
    finally:
        progress.close()

    return found_issues


def _validate_foreign_key_phase(
    dataset: Dataset,
    groups_by_source: dict[str, list[ForeignKeyGroup]],
    target_key_cache: dict[ForeignKeySignature, set[int]],
    chunk_size: int,
    feedback: bool,
    fail_fast: bool,
    max_item_name_length: int,
) -> bool:
    foreign_key_items = [
        (index, item, groups_by_source[_normalise_name(item.name)])
        for index, item in enumerate(dataset)
        if _normalise_name(item.name) in groups_by_source
    ]
    if foreign_key_items:
        foreign_key_count = sum(len(groups) for groups in groups_by_source.values())
        source_table_count = len(foreign_key_items)
        print(
            "\nValidating "
            f"{foreign_key_count} foreign keys across {source_table_count} source "
            f"table{'s' if source_table_count != 1 else ''}"
        )
        foreign_key_label = "foreign keys"
        foreign_key_padding = " " * max(
            0, max_item_name_length - len(foreign_key_label)
        )
        progress = Progress(
            desc=f"Validating {foreign_key_label}: {foreign_key_padding}",
            est_total=len(foreign_key_items),
            starting_step=f"Checking '{foreign_key_items[0][1].name}'",
            enabled=feedback,
        )
        current_index = 0
        foreign_key_found_issues = False
        try:
            for item_sequence_index in range(len(foreign_key_items)):
                current_index, item, groups = foreign_key_items[item_sequence_index]
                progress.begin_step(f"Checking '{item.name}'")
                fk_issues = validate_foreign_keys(
                    item,
                    chunk_size=chunk_size,
                    fail_fast=fail_fast,
                    groups=groups,
                    target_key_cache=target_key_cache,
                )
                progress.complete_step()
                if fk_issues:
                    item.issues.extend(fk_issues)
                    dataset.issues.extend(fk_issues)
                    if hasattr(item, "_foreign_keys_validated"):
                        item._foreign_keys_validated = False
                        item._sync_validation_state()
                    else:
                        item.validated = False
                    foreign_key_found_issues = True
                    if fail_fast:
                        item.check()

                if hasattr(item, "_foreign_keys_validated"):
                    item._foreign_keys_validated = not fk_issues
                    item._sync_validation_state()
                else:
                    item.validated = item.validated and not item.issues

            runtime = calculate_runtime(start=progress.full_start).message
            progress.finish(
                postfix=(
                    f"Completed with issues ({runtime})"
                    if foreign_key_found_issues
                    else f"Completed ({runtime})"
                ),
                good=not foreign_key_found_issues,
            )
        except BaseException:
            for pending_index in range(current_index, len(dataset)):
                pending_item = dataset[pending_index]
                if (
                    hasattr(pending_item, "_foreign_keys_validated")
                    and _normalise_name(pending_item.name) in groups_by_source
                ):
                    pending_item._foreign_keys_validated = False
                    pending_item._sync_validation_state()
                elif not hasattr(pending_item, "_foreign_keys_validated"):
                    pending_item.validated = False
            runtime = calculate_runtime(start=progress.full_start).message
            progress.finish(
                postfix=f"Foreign-key validation interrupted ({runtime})",
                good=False,
                complete=False,
            )
            raise
        finally:
            progress.close()

    return foreign_key_found_issues if foreign_key_items else False


def validate_enumerations(
    item: DatasetItem,
    chunk_size: int = 10_000_000,
    feedback: bool = True,
    fail_fast: bool = False,
    progress_callback: Callable[[FrameChunk], None] | None = None,
) -> Issues:
    issues = Issues()
    enum_columns = _prepare_enumeration_columns(item)
    if not enum_columns:
        return issues
    for chunk in item.iterate_data_chunks(
        chunk_size=chunk_size,
        apply_dtypes=False,
    ):
        frame = _set_nulls(chunk.df.copy())
        chunk_issues = _check_enumeration_chunk(
            item, chunk, frame, enum_columns, fail_fast
        )
        issues.extend(chunk_issues)

        if progress_callback is not None:
            progress_callback(chunk)
        if fail_fast and chunk_issues:
            break

    return issues


def validate_vocabulary(
    item: DatasetItem,
    chunk_size: int = 10_000_000,
    feedback: bool = True,
    fail_fast: bool = False,
    progress_callback: Callable[[FrameChunk], None] | None = None,
    vocabulary_cache: dict[Path, frozenset[str]] | None = None,
) -> Issues:
    issues = Issues()
    vocabulary_columns = _prepare_vocabulary_columns(item, vocabulary_cache)
    if not vocabulary_columns:
        return issues
    ranges_by_column: dict[str, list] = {
        data_column: [] for data_column, _ in vocabulary_columns
    }
    for chunk in item.iterate_data_chunks(
        chunk_size=chunk_size,
        apply_dtypes=False,
    ):
        frame = _set_nulls(chunk.df.copy())
        chunk_issues = _check_vocabulary_chunk(
            item, chunk, frame, vocabulary_columns, fail_fast
        )
        for issue in chunk_issues:
            ranges_by_column[issue.column].extend(issue.ranges)

        if progress_callback is not None:
            progress_callback(chunk)

        if fail_fast and chunk_issues:
            break

    for data_column, ranges in ranges_by_column.items():
        if ranges:
            issues.add(
                ConnectDIssueType.VOCABULARY_MISMATCH,
                item.name,
                data_column,
                ranges,
                parent=item,
            )
    return issues


def validate_foreign_keys(
    item: DatasetItem,
    chunk_size: int = 10_000_000,
    feedback: bool = True,
    fail_fast: bool = False,
    progress_callback: Callable[[FrameChunk], None] | None = None,
    *,
    groups: list[ForeignKeyGroup] | None = None,
    target_key_cache: dict[ForeignKeySignature, set[int]] | None = None,
) -> Issues:
    issues = Issues()
    if not groups:
        return issues

    valid_groups = []
    for group in groups:
        valid_targets = []
        for target in group.targets:
            if target.target_item is None:
                issues.add(
                    ConnectDIssueType.FOREIGN_KEY_MISMATCH,
                    target.target_table,
                    parent=item,
                )
                if fail_fast:
                    return issues
                continue
            if target.target_data_columns is None:
                issues.add(
                    ConnectDIssueType.FOREIGN_KEY_MISMATCH,
                    target.target_table,
                    ", ".join(target.target_columns),
                    parent=item,
                )
                if fail_fast:
                    return issues
                continue
            valid_targets.append(target)
        if valid_targets:
            valid_groups.append((group, valid_targets))

    if not valid_groups:
        return issues
    if target_key_cache is None:
        return issues

    for chunk in item.iterate_data_chunks(
        chunk_size=chunk_size,
        warn=False,
        apply_dtypes=False,
    ):
        frame = _set_nulls(chunk.df.copy())
        chunk_has_issue = False
        for group, targets in valid_groups:
            source_values = frame.loc[:, list(group.source_columns)]
            null_components = source_values.isna()
            all_null = null_components.all(axis=1)
            partially_null = null_components.any(axis=1) & ~all_null
            hashes = create_pk_hashes(source_values.astype("string"))
            matches_any_target = pd.Series(False, index=frame.index)
            for target in targets:
                signature = (
                    _normalise_name(target.target_table),
                    tuple(_normalise_name(column) for column in target.target_columns),
                )
                target_hashes = target_key_cache.get(signature)
                if target_hashes is not None:
                    matches_any_target |= hashes.isin(target_hashes)

            invalid = partially_null | (
                ~all_null & (hashes.isna() | ~matches_any_target)
            )
            ranges = mask_to_ranges(invalid, chunk.start)
            if ranges:
                chunk_has_issue = True
                for source_column in group.source_columns:
                    issues.add(
                        ConnectDIssueType.FOREIGN_KEY_MISMATCH,
                        item.name,
                        source_column,
                        ranges,
                        parent=item,
                    )
                if fail_fast:
                    break

        if progress_callback is not None:
            progress_callback(chunk)
        if fail_fast and chunk_has_issue:
            break

    return issues
