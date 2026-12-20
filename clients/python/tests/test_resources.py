"""Typed resources stay thin, declared and in sync with the registry."""

from __future__ import annotations

import inspect
import re

from dossier_client.executor import OperationResult
from dossier_client.operations import default_registry
from dossier_client.resources import Resources, typed_operation_ids

_EXECUTE_CALL = re.compile(r'self\._execute\(\s*"([^"]+)"')

_DOMAIN_BY_CLASS = {
    "ShowsResource": "shows",
    "SeasonsResource": "seasons",
    "EpisodesResource": "episodes",
    "StatsResource": "stats",
    "ResourcesResource": "resources",
    "PeopleResource": "people",
    "IdentityResource": "identity",
    "ExportsResource": "exports",
    "JobsResource": "jobs",
    "TracksResource": "tracks",
    "TurnsResource": "turns",
    "TranscriptResource": "transcript",
    "TrainingResource": "training",
}

_RESOURCE_CLASSES = tuple(_DOMAIN_BY_CLASS)


def resource_class(name: str):
    import dossier_client.resources as resources

    return getattr(resources, name)


def test_typed_coverage_is_the_whole_registry() -> None:
    registry_ids = {operation.id for operation in default_registry()}
    assert typed_operation_ids() == registry_ids


def test_each_class_declares_the_registry_ids_of_its_domain() -> None:
    registry = default_registry()
    for name in _RESOURCE_CLASSES:
        cls = resource_class(name)
        declared = set(cls.operation_ids)
        expected = {
            operation.id
            for operation in registry
            if operation.id.split("_")[0] == _DOMAIN_BY_CLASS[name]
        }
        assert declared == expected, name
        for operation_id in declared:
            registry.get(operation_id)  # every declared id exists


def test_methods_only_call_execute_with_declared_ids() -> None:
    for name in _RESOURCE_CLASSES:
        cls = resource_class(name)
        referenced: set[str] = set()
        for method_name, method in inspect.getmembers(cls, inspect.isfunction):
            if method_name.startswith("_") or method_name == "__init__":
                continue
            source = inspect.getsource(method)
            match = _EXECUTE_CALL.search(source)
            assert match is not None, f"{name}.{method_name} never calls self._execute"
            referenced.add(match.group(1))
            lowered = source.lower()
            for forbidden in ("httpx", "url=", "transport", "preparedrequest"):
                assert forbidden not in lowered, f"{name}.{method_name} builds HTTP itself"
        assert referenced == set(cls.operation_ids), name


def test_resources_container_exposes_every_namespace() -> None:
    def execute(*args, **kwargs) -> OperationResult:  # pragma: no cover - never called
        raise AssertionError

    resources = Resources(execute)
    for attribute in (
        "shows",
        "seasons",
        "episodes",
        "stats",
        "resources",
        "people",
        "identity",
        "exports",
        "jobs",
        "tracks",
        "turns",
        "transcript",
        "training",
    ):
        assert getattr(resources, attribute) is not None


def test_one_method_per_registered_operation() -> None:
    total = sum(len(resource_class(name).operation_ids) for name in _RESOURCE_CLASSES)
    assert total == len(default_registry()) == 64


def test_resource_methods_delegate_to_the_executor() -> None:
    calls: list[tuple[str, dict]] = []

    def execute(operation_id: str, **kwargs) -> OperationResult:  # noqa: ANN003
        calls.append((operation_id, kwargs))
        return OperationResult(
            operation_id=operation_id,
            status=200,
            data=None,
            headers={},
            request_id=None,
            attempts=1,
        )

    resources = Resources(execute)
    resources.shows.get("show-id")
    resources.jobs.list(status="running")
    resources.episodes.delete("episode-id")
    assert calls == [
        ("shows_get", {"path_params": {"show_id": "show-id"}}),
        (
            "jobs_list",
            {
                "query": {
                    "status": "running",
                    "kind": None,
                    "episode_id": None,
                    "limit": None,
                    "offset": None,
                }
            },
        ),
        ("episodes_delete", {"path_params": {"episode_id": "episode-id"}}),
    ]
