## Summary

<!-- What does this change and why? Link issues/decisions if any. -->

## Checklist

- [ ] Documentation updated in this change (README/AGENTS/docs), or doc updates are not needed because:
- [ ] CHANGELOG.md: entry added under [Unreleased], or no entry needed because:
- [ ] Breaking changes considered: none, or they are described above with migration notes
- [ ] Security/data impact considered: no new biometric-data exposure, secrets, network surface or licence obligations are introduced, or they are described above
- [ ] Generated artifacts regenerated and committed with their sources (indexes, generated docs, lockfiles), or no generated artifacts are affected because:
- [ ] Checks are green: this repo's AGENTS.md Commands/Verification checks were run (tests, lint, typecheck as applicable)
- [ ] ADR 0023 test-suite discipline (docs/test-suite-health.md): each new test names the behaviour and failure mode it protects (docstring + review); no snapshot-only, mock-call-only, `assert True` or self-comparison tests; no unquarantined skip/xfail; any new public operation/tool/export updates `tests/contract_surface.json`; new slow test is marked `pytest.mark.slow`; new flake has an owner and expiry in `tests/quarantine.json`
