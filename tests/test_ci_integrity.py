"""CI integrity guards.

Ported from Ampy3's ``tests/test_ci_integrity.py``, trimmed to the guards
that apply to Dossier's single ``ci.yml``: the top-level ``permissions``
restriction must stay read-only, every job must carry a timeout, and the
concurrency group must stay present so superseded runs cancel. The
lockfile and pinned-audit guards keep the Wave 0 CI gates from drifting.
Required backend gates, scanner jobs, and the AGENTS.md verification
block are pinned by presence tests below so a gate cannot go missing
silently.
"""

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure file reads; skip conftest's PG migration.

    Module-local override of the autouse session fixture in
    ``tests/conftest.py`` so this file also runs without Postgres. Other
    test modules still resolve to the real migrated-database fixture.
    """


def _ci() -> dict:
    return yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())


def _workflow(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / ".github" / "workflows" / name).read_text())


def _ci_text() -> str:
    return (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_ci_top_level_permissions_are_read_only():
    assert _ci()["permissions"] == {"contents": "read"}


def test_ci_every_job_has_a_timeout():
    for name, job in _ci()["jobs"].items():
        assert "timeout-minutes" in job, f"job {name} has no timeout-minutes"


def test_ci_concurrency_present():
    concurrency = _ci()["concurrency"]
    assert concurrency["group"]
    assert concurrency["cancel-in-progress"] is True


def test_ci_backend_checks_lockfile_before_install():
    ci_text = _ci_text()
    assert "uv lock --check" in ci_text
    assert ci_text.index("uv lock --check") < ci_text.index("uv sync --frozen")


def test_ci_dependency_audit_is_pinned():
    assert "dependency-audit" in _ci()["jobs"]
    assert "pip-audit==2.10.1" in _ci_text()


def test_ci_ruff_format_gate_is_present():
    assert "ruff format --check app tests tools" in _ci_text()


def test_ci_ruff_check_covers_training():
    assert "ruff check app tests tools alembic training" in _ci_text()


def test_ci_web_bundle_budget_gate_is_present_and_after_build():
    steps = _ci()["jobs"]["frontend"]["steps"]
    names = [step.get("name") for step in steps]
    assert "Bundle budget" in names
    assert names.index("Bundle budget") > names.index("Build")
    bundle_step = next(step for step in steps if step.get("name") == "Bundle budget")
    assert bundle_step["run"] == "pnpm run check:bundle"
    assert bundle_step["working-directory"] == "web"


def test_ci_e2e_job_runs_real_backend_journey_on_postgres():
    job = _ci()["jobs"]["e2e"]
    assert "postgres" in job["services"]
    assert "valkey" in job["services"]
    names = [step.get("name", "") for step in job["steps"]]
    assert names.index("Install Playwright Chromium") < names.index("Real-backend critical journey")
    real_step = next(
        step for step in job["steps"] if step.get("name") == "Real-backend critical journey"
    )
    assert "tools/e2e/run_real_journey.py" in real_step["run"]
    assert real_step["env"]["DOSSIER_TEST_DATABASE_URL"].endswith("/dossier_test")
    assert real_step["env"]["DOSSIER_VALKEY_URL"] == "redis://127.0.0.1:6379/0"
    assert "Mocked responsive checks (320px)" in names


PGVECTOR_IMAGE = (
    "pgvector/pgvector:1.0.0-pg19@"
    "sha256:982950097fbc56a7e66f3e2a064d767c7421bd58cf879d9ea1e4be403e2bb837"
)
RUSTFS_IMAGE = (
    "rustfs/rustfs:latest@sha256:2b7ab5b97481d4670de29826b09999ec809ad94e1825cec39642023477742620"
)


def test_ci_backup_restore_job_runs_real_round_trip_with_fail_closed_setup():
    # DOS-3: the backup/restore drill is a visible CI job against real
    # PostgreSQL, Valkey and a digest-pinned S3-compatible server. Missing
    # prerequisites must fail the job, so no skip/allow-missing flag is allowed.
    job = _ci()["jobs"]["backup-restore"]
    assert "timeout-minutes" in job
    assert "postgres" in job["services"]
    assert "valkey" in job["services"]
    names = [step.get("name", "") for step in job["steps"]]
    assert names.index("Start scratch object storage") < names.index(
        "Real backup/restore round trip"
    )
    start = next(
        step for step in job["steps"] if step.get("name") == "Start scratch object storage"
    )
    assert RUSTFS_IMAGE in start["run"]
    assert "RUSTFS_ACCESS_KEY" in start["run"]
    assert "RUSTFS_SECRET_KEY" in start["run"]
    assert "GITHUB_ENV" in start["run"]
    drill_step = next(
        step for step in job["steps"] if step.get("name") == "Real backup/restore round trip"
    )
    assert "tools/backup_restore/run_drill.py" in drill_step["run"]
    assert "--pg-docker-image" in drill_step["run"]
    assert PGVECTOR_IMAGE in drill_step["run"]
    assert "--report" in drill_step["run"]
    assert "skip" not in drill_step["run"].lower()
    env = drill_step["env"]
    assert env["DOSSIER_TEST_DATABASE_URL"].endswith("/dossier_test")
    assert env["DOSSIER_VALKEY_URL"] == "redis://127.0.0.1:6379/0"
    assert env["DOSSIER_DRILL_S3_ENDPOINT_URL"] == "http://127.0.0.1:9000"


def test_agents_verification_block_names_the_backup_restore_drill():
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "tools/backup_restore/run_drill.py" in agents
    assert "DOSSIER_DRILL_S3_ENDPOINT_URL" in agents
    assert "backup-restore" in agents


def test_real_e2e_spec_is_unmocked_and_uses_no_fixed_sleeps():
    spec = (REPO_ROOT / "web" / "e2e-real" / "critical-journey.spec.ts").read_text(encoding="utf-8")
    assert "page.route(" not in spec
    assert "waitForTimeout(" not in spec
    for locator in ("Sign in", "New show", "New season"):
        assert locator in spec


def test_ci_training_mypy_gate_is_present():
    assert "mypy training/dossier_training" in _ci_text()


def test_ci_scanner_jobs_are_present():
    jobs = _ci()["jobs"]
    assert "osv" in jobs
    assert "secret-scan" in jobs
    assert "dependency-review" in jobs


def test_ci_scanner_actions_are_pinned():
    ci_text = _ci_text()
    osv = "google/osv-scanner-action/osv-scanner-action@32d3cd482bdadfb38b186c0ad1b031902d55d932"
    assert osv in ci_text
    gitleaks = (
        "zricethezav/gitleaks:latest@sha256:"
        "c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f"
    )
    assert gitleaks in ci_text
    review = "actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec"
    assert review in ci_text


def test_ci_dependency_review_runs_on_pull_requests_only():
    job = _ci()["jobs"]["dependency-review"]
    assert job["if"] == "github.event_name == 'pull_request'"


def test_ci_client_job_installs_locked_dev_environment_before_scripts():
    job = _ci()["jobs"]["client"]
    names = [step.get("name", "") for step in job["steps"]]
    assert names.index("Lockfile is current") < names.index("Install (locked)")
    install = job["steps"][names.index("Install (locked)")]
    assert install["run"] == "uv sync --frozen --group dev"
    assert job["defaults"]["run"]["working-directory"] == "clients/python"
    for script in ("generate_models.py", "check_openapi_contract.py", "check_wheel.py"):
        script_index = next(
            index for index, step in enumerate(job["steps"]) if script in step.get("run", "")
        )
        assert names.index("Install (locked)") < script_index


def test_workflow_client_script_invocations_use_project_environment():
    client_scripts = (
        "scripts/check_openapi_contract.py",
        "scripts/generate_models.py",
        "scripts/check_wheel.py",
    )
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in (workflow.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            defaults = job.get("defaults") or {}
            run_defaults = defaults.get("run") or {}
            default_cwd = run_defaults.get("working-directory")
            for step in job.get("steps", []):
                run = step.get("run", "")
                if not isinstance(run, str) or not any(script in run for script in client_scripts):
                    continue
                cwd = step.get("working-directory", default_cwd)
                assert cwd == "clients/python", (
                    f"{path.name}:{job_name} invokes a client script outside clients/python"
                )
                invocations = [
                    line.strip()
                    for line in run.splitlines()
                    if any(script in line for script in client_scripts)
                ]
                assert invocations
                for line in invocations:
                    assert line.startswith("uv run"), (
                        f"{path.name}:{job_name} must invoke client scripts through the "
                        f"locked uv project env, got: {line}"
                    )


def test_publish_dossier_client_installs_dev_env_before_scripts_and_build():
    workflow = _workflow("publish-dossier-client.yml")
    job = workflow["jobs"]["verify"]
    assert job["defaults"]["run"]["working-directory"] == "clients/python"
    names = [step.get("name", "") for step in job["steps"]]
    sync_index = names.index("Install (locked)")
    assert job["steps"][sync_index]["run"] == "uv sync --frozen --group dev"
    assert sync_index < names.index("Generated models freshness")
    assert sync_index < names.index("Build (no local sources)")
    assert names.index("Build (no local sources)") < names.index("Inspect the wheel")
    assert (
        "uv run python scripts/check_wheel.py"
        in job["steps"][names.index("Inspect the wheel")]["run"]
    )


OASDIFF_IMAGE = (
    "tufin/oasdiff:v1.45.0@sha256:735f2507ec8d680b28d4d156b1d6597165b7100bbad077c01e3c2bc8f39c4831"
)


def _backend_steps() -> list:
    return _ci()["jobs"]["backend"]["steps"]


def _oasdiff_step() -> dict:
    for step in _backend_steps():
        if step.get("name") == "OpenAPI breaking changes (oasdiff)":
            return step
    raise AssertionError("backend job has no oasdiff step")


def test_ci_oasdiff_gate_is_pinned_and_after_freshness_gates():
    assert OASDIFF_IMAGE in _ci_text()
    names = [step.get("name") for step in _backend_steps()]
    assert names.index("OpenAPI breaking changes (oasdiff)") > names.index(
        "OpenAPI types freshness"
    )
    # Full history is required to resolve merge-base and extract the base spec.
    assert _backend_steps()[0]["with"]["fetch-depth"] == 0


def test_ci_oasdiff_gate_resolves_base_ref_and_fails_on_warn():
    step = _oasdiff_step()
    run = step["run"]
    assert "--fail-on WARN" in run
    assert "merge-base" in run
    assert "web/src/api/openapi.json" in run
    env = step["env"]
    assert env["PR_BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert env["PUSH_BEFORE"] == "${{ github.event.before }}"


def test_agents_verification_block_names_the_oasdiff_gate():
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert OASDIFF_IMAGE in agents
    assert "breaking --fail-on WARN" in agents


def test_agents_verification_block_names_the_ci_gates():
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for command in (
        "uv run ruff check app tests tools alembic training",
        "uv run ruff format --check app tests tools",
        "uv run mypy app",
        "uv run mypy training/dossier_training",
        "uv run lint-imports",
        "uv run python tools/export_openapi.py --check",
        "uv run python tools/export_openapi.py --check-types",
    ):
        assert f"{command}\n" in agents, f"AGENTS.md verification block is missing: {command}"


def test_agents_verification_block_names_the_frontend_lockfile_and_scanner_gates():
    # DT12 governance close-out: AGENTS.md must name every CI gate, not
    # only the backend seven pinned above. The OSV and dependency-review
    # jobs have no pinned local equivalent and are listed as CI-only.
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for command in (
        "uv lock --check",
        "pnpm run lint",
        "pnpm run check:icons",
        "pnpm run check:bundle",
        "pip-audit==2.10.1",
        "zricethezav/gitleaks:latest@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f",
        "osv-scanner-action",
        "dependency-review",
    ):
        assert command in agents, f"AGENTS.md verification block is missing: {command}"


def _compose() -> dict:
    return yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))


def test_compose_log_rotation_is_bounded_on_every_service():
    # DT8: every compose service (long-running api/workers/train/postgres/
    # valkey, the profile-gated train service, and the one-shot migrate
    # service, whose bounded anchor is harmless) carries the shared
    # json-file rotation anchor. Mutation-sensitive by construction:
    # dropping the anchor from any service, shrinking its bounds, or adding
    # a service without it fails here.
    compose = _compose()
    anchor = compose["x-logging"]
    assert anchor == {
        "driver": "json-file",
        "options": {"max-size": "10m", "max-file": "3"},
    }
    for name, service in compose["services"].items():
        assert service.get("logging") == anchor, f"{name} missing bounded log rotation"


def _compose_overlay(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))


API_PORTS = ["${API_BIND_HOST:-0.0.0.0}:${API_PORT:-8000}:80"]


def test_compose_api_bind_defaults_to_lan_direct():
    # DD1 (DT10): the published app port defaults to the LAN-direct bind
    # through the API_BIND_HOST env mechanism; the dev overlay repeats the
    # same expression and must not silently restore the loopback default.
    # Mutation-sensitive: flipping either default back to 127.0.0.1 fails.
    compose = _compose()
    assert compose["services"]["api"]["ports"] == API_PORTS
    dev = _compose_overlay("compose.override.yaml")
    assert dev["services"]["api"]["ports"] == API_PORTS
    # The flip is app-port-only: no other base service publishes a port...
    for name, service in compose["services"].items():
        if name != "api":
            assert "ports" not in service, f"{name} unexpectedly publishes a port"
    # ...and the test overlay's host-side Postgres publish (host pytest
    # only) stays loopback-only.
    test = _compose_overlay("compose.test.yaml")
    assert test["services"]["postgres"]["ports"] == ["127.0.0.1:${POSTGRES_TEST_PORT:-55432}:5432"]


EXPECTED_TMPFS = {
    "migrate": "/tmp:size=256m,noexec,nosuid,nodev",
    "api": "/tmp:size=1g,noexec,nosuid,nodev",
    "worker": "/tmp:size=3g,noexec,nosuid,nodev",
    "worker-gpu": "/tmp:size=1g,noexec,nosuid,nodev",
    "filmcraft": "/tmp:size=1g,noexec,nosuid,nodev",
    "train": "/tmp:size=256m,noexec,nosuid,nodev",
}


def test_compose_tmpfs_options_are_pinned():
    # DT10: every service that writes /tmp carries the size-bounded
    # noexec/nosuid/nodev tmpfs (sizes per the evidence in docs/infra.md);
    # postgres/valkey write only their data volumes and mount no tmpfs.
    # Mutation-sensitive: dropping the mount, a flag, or the size fails.
    compose = _compose()
    for name, expected in EXPECTED_TMPFS.items():
        assert compose["services"][name].get("tmpfs") == [expected], name
    for name in ("postgres", "valkey"):
        assert "tmpfs" not in compose["services"][name], name


def test_compose_read_only_and_capability_dispositions_are_pinned():
    # DT10: read-only rootfs on every tmpfs service (incl. the one-shot
    # migrate and the previously writable worker-gpu/train); postgres and
    # valkey keep a writable rootfs over their data volumes.
    compose = _compose()
    for name, service in compose["services"].items():
        if name in EXPECTED_TMPFS:
            assert service.get("read_only") is True, name
        else:
            assert service.get("read_only") is not True, name
    # Shared hardening anchor unchanged: cap_drop ALL + no-new-privileges.
    assert compose["x-hardening"] == {
        "init": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
    }
    # Postgres waiver stays documented in compose.yaml (entrypoint chown
    # plus privilege drop needs the default capabilities).
    compose_text = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "default capabilities" in compose_text
    assert "chowns" in compose_text
    # The local-dev override keeps its writable-layer exception for dev targets.
    dev = _compose_overlay("compose.override.yaml")
    for name in ("api", "worker", "worker-gpu", "train"):
        assert dev["services"][name].get("read_only") is False, name


def test_alembic_script_location_is_the_top_level_alembic_directory():
    config = (REPO_ROOT / "alembic.ini").read_text(encoding="utf-8")
    assert "script_location = alembic\n" in config
    assert (REPO_ROOT / "alembic" / "env.py").is_file()
    assert (REPO_ROOT / "alembic" / "versions").is_dir()
    assert not (REPO_ROOT / "migrations").exists()


def _ignore_entries(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def test_shared_context_dockerfiles_have_matching_ignore_files():
    for name in ("api", "worker", "train", "filmcraft", "dossier-mcp"):
        dockerfile = REPO_ROOT / "docker" / f"{name}.Dockerfile"
        ignore = REPO_ROOT / "docker" / f"{name}.Dockerfile.dockerignore"
        assert dockerfile.is_file(), dockerfile
        assert ignore.is_file(), ignore
        # The Dockerfile-specific ignore is what BuildKit reads; it must keep
        # the repo-root ignore as the documented fallback still present.
    assert not (REPO_ROOT / "mcp" / "dossier-mcp" / "Dockerfile").exists()
    assert not (REPO_ROOT / "mcp" / "dossier-mcp" / ".dockerignore").exists()


def test_docker_contexts_exclude_runtime_third_party_drop_ins():
    for path in (
        REPO_ROOT / ".dockerignore",
        REPO_ROOT / "docker" / "api.Dockerfile.dockerignore",
        REPO_ROOT / "docker" / "worker.Dockerfile.dockerignore",
    ):
        entries = _ignore_entries(path)
        assert "third_party/*" in entries, path
        assert "!third_party/onnxruntime-shim/" in entries, path
        assert "!third_party/onnxruntime-shim/**" in entries, path
    for name in ("train", "filmcraft", "dossier-mcp"):
        entries = _ignore_entries(REPO_ROOT / "docker" / f"{name}.Dockerfile.dockerignore")
        assert "third_party" in entries, name


def test_container_test_targets_copy_the_public_contract():
    api = (REPO_ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    api_dev = api.split("FROM base AS runtime", 1)[0]
    assert "COPY contracts ./contracts" in api_dev

    filmcraft = (REPO_ROOT / "docker" / "filmcraft.Dockerfile").read_text(encoding="utf-8")
    filmcraft_test = filmcraft.split("FROM base AS test", 1)[1].split("FROM base AS runtime", 1)[0]
    assert "COPY contracts ./contracts" in filmcraft_test

    for name in ("api", "filmcraft"):
        entries = _ignore_entries(REPO_ROOT / "docker" / f"{name}.Dockerfile.dockerignore")
        assert "contracts" not in entries, name
