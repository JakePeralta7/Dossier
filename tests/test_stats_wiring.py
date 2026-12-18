"""StatsService wiring: the host receives its part and owns no global cache."""

from __future__ import annotations

import inspect

from app.api import deps
from app.services.stats import StatsService
from app.services.stats_readmodel import AsdCoverageCache


def test_stats_service_takes_an_explicit_read_model() -> None:
    params = inspect.signature(StatsService.__init__).parameters
    assert "read_model" in params
    assert params["read_model"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "store" not in params
    assert "asd_coverage_cache" not in params


def test_stats_module_owns_no_asd_cache_global() -> None:
    import app.services.stats as stats_module

    for name in ("_ASD_COVERAGE_CACHE", "_DEFAULT_ASD_COVERAGE_CACHE", "_ASD_COVERAGE_CACHE_MAX"):
        assert not hasattr(stats_module, name)


def test_deps_composes_the_process_lifetime_asd_cache() -> None:
    assert isinstance(deps._ASD_COVERAGE_CACHE, AsdCoverageCache)
    assert "settings" in inspect.signature(deps.get_stats_service).parameters
