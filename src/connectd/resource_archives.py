from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from connectd.exceptions import VocabularyIntegrityError


def resource_directories(
    package_root: str | Path, vocabulary_log_path: str | Path
) -> tuple[Path, Path]:
    """Use complete checkout inventories or install bundled resources in the package."""
    root = Path(package_root)
    vocabularies_dir = root / "vocabularies"
    mappings_dir = root / "mappings"
    vocabulary_entries, mapping_entries = _resource_entries(vocabulary_log_path)
    if _resources_present(vocabularies_dir, vocabulary_entries) and _resources_present(
        mappings_dir, mapping_entries
    ):
        return vocabularies_dir, mappings_dir

    if (
        _publishable_resources_present(vocabularies_dir, vocabulary_entries)
        and _publishable_resources_present(mappings_dir, mapping_entries)
        and not (root / "resource-archives.json").exists()
    ):
        return vocabularies_dir, mappings_dir

    vocabulary_files = {
        filename for filename, publishable in vocabulary_entries.items() if publishable
    }
    mapping_files = {
        filename for filename, publishable in mapping_entries.items() if publishable
    }
    archives = {
        "vocabularies": (
            vocabularies_dir / "vocabularies.zip",
            vocabularies_dir,
            vocabulary_files,
        ),
        "mappings": (
            mappings_dir / "mappings.zip",
            mappings_dir,
            mapping_files,
        ),
    }
    try:
        _install_archives(root, archives)
    except PermissionError as error:
        raise VocabularyIntegrityError(
            f"Cannot unpack Connect-D resources into the package directory {root}: "
            f"{error}. Ensure the directory is writable, or manually extract the "
            "archives there before importing (for example, run `python -m zipfile "
            "-e vocabularies/vocabularies.zip vocabularies` and `python -m zipfile "
            "-e mappings/mappings.zip mappings` from the package directory)."
        ) from error
    return vocabularies_dir, mappings_dir


def _csv_files(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() == ".csv"
    )


def _resources_present(directory: Path, entries: dict[str, bool]) -> bool:
    return all((directory / filename).is_file() for filename in entries)


def _publishable_resources_present(directory: Path, entries: dict[str, bool]) -> bool:
    return all(
        (directory / filename).is_file()
        for filename, publishable in entries.items()
        if publishable
    )


def _resource_entries(log_path: str | Path) -> tuple[dict[str, bool], dict[str, bool]]:
    path = Path(log_path)
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise VocabularyIntegrityError(
            f"Cannot read vocabulary log {path}: {error}"
        ) from error
    if not isinstance(log, dict):
        raise VocabularyIntegrityError(f"{path}: expected a JSON object.")

    resource_entries: list[dict[str, bool]] = []
    for section in ("vocabulary_files", "mapping_files"):
        entries = log.get(section)
        if not isinstance(entries, dict):
            raise VocabularyIntegrityError(f"{path}: expected a {section} object.")
        files: dict[str, bool] = {}
        for filename, allowed in entries.items():
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
                or Path(filename).suffix.casefold() != ".csv"
                or type(allowed) is not bool
            ):
                raise VocabularyIntegrityError(
                    f"{path}: invalid {section} entry {filename!r}."
                )
            files[filename] = allowed
        resource_entries.append(files)
    return resource_entries[0], resource_entries[1]


def _archive_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise VocabularyIntegrityError(
            f"Cannot read resource installation manifest {path}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise VocabularyIntegrityError(
            f"{path}: resource installation manifest must be a JSON object."
        )
    return manifest


def _install_archives(
    package_root: Path, archives: dict[str, tuple[Path, Path, set[str]]]
) -> None:
    package_root.mkdir(parents=True, exist_ok=True)
    manifest_path = package_root / "resource-archives.json"
    previous = _read_manifest(manifest_path)
    previous_archives = previous.get("archives", {})
    if not isinstance(previous_archives, dict):
        raise VocabularyIntegrityError(
            f"{manifest_path}: invalid installed archive metadata."
        )
    digests: dict[str, str] = {}
    cache_matches = True
    for name, (archive_path, target_dir, expected) in archives.items():
        if not archive_path.is_file():
            raise FileNotFoundError(
                f"Bundled {name} archive is missing: {archive_path}"
            )
        digests[name] = _archive_digest(archive_path)
        cached = previous_archives.get(name, {})
        if not isinstance(cached, dict):
            raise VocabularyIntegrityError(
                f"{manifest_path}: invalid installed {name} metadata."
            )
        if (
            cached.get("sha256") != digests[name]
            or cached.get("files") != sorted(expected)
            or not all((target_dir / filename).is_file() for filename in expected)
        ):
            cache_matches = False
    if cache_matches:
        return

    staged: list[tuple[Path, Path]] = []
    try:
        for name, (archive_path, target_dir, expected) in archives.items():
            target_dir.mkdir(parents=True, exist_ok=True)
            try:
                archive = ZipFile(archive_path)
            except (OSError, BadZipFile) as error:
                raise VocabularyIntegrityError(
                    f"Invalid bundled {name} archive {archive_path}: {error}"
                ) from error
            with archive:
                members = archive.namelist()
                if len(members) != len(set(members)) or set(members) != expected:
                    raise VocabularyIntegrityError(
                        f"{archive_path}: members must exactly match the "
                        f"publishable {name} files; expected={sorted(expected)}, "
                        f"actual={sorted(members)}."
                    )
                for member in sorted(expected):
                    temporary_path: Path | None = None
                    try:
                        with (
                            archive.open(member) as source,
                            NamedTemporaryFile(
                                mode="wb",
                                delete=False,
                                dir=target_dir,
                                prefix=f".{member}.",
                            ) as temporary,
                        ):
                            temporary_path = Path(temporary.name)
                            shutil.copyfileobj(source, temporary)
                        staged.append((temporary_path, target_dir / member))
                    except OSError:
                        if temporary_path is not None:
                            temporary_path.unlink(missing_ok=True)
                        raise

        for temporary_path, target_path in staged:
            temporary_path.replace(target_path)

        for name, (_, target_dir, expected) in archives.items():
            installed = previous_archives.get(name, {})
            old_files = (
                installed.get("files", []) if isinstance(installed, dict) else []
            )
            if not isinstance(old_files, list):
                raise VocabularyIntegrityError(
                    f"{manifest_path}: invalid installed {name} file list."
                )
            for old_file in old_files:
                if (
                    isinstance(old_file, str)
                    and Path(old_file).name == old_file
                    and old_file not in expected
                ):
                    (target_dir / old_file).unlink(missing_ok=True)

        new_manifest = {
            "archives": {
                name: {"sha256": digests[name], "files": sorted(expected)}
                for name, (_, _, expected) in archives.items()
            }
        }
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            delete=False,
            dir=package_root,
            prefix=".resource-archives.",
        ) as temporary:
            json.dump(new_manifest, temporary, sort_keys=True)
            temporary.write("\n")
            temporary_path = Path(temporary.name)
        temporary_path.replace(manifest_path)
    finally:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)
