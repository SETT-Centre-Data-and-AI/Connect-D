from pathlib import Path

import pytest
from support import LocalMappingRegistry, create_missing_test_resources

_generated_test_resources: list[Path] = []


def pytest_sessionstart(session: pytest.Session) -> None:
    _generated_test_resources.extend(create_missing_test_resources())


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    for path in _generated_test_resources:
        path.unlink(missing_ok=True)


@pytest.fixture
def local_mapping_registry(tmp_path, monkeypatch):
    return LocalMappingRegistry(tmp_path, monkeypatch)
