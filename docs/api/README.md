# Public API contract (v1)

`public-v1.openapi.json` is the committed, machine-readable contract for
Dossier's public programmatic API: the additive `/api/v1` surface served by
`app/api/public_v1.py`. Existing UI/session routes under `/api` are not part
of it.

- **Allowlist only.** The contract contains exactly the operations in
  `PUBLIC_OPERATIONS` (stable explicit operation ids such as `shows_list`).
  Settings, setup, auth/OIDC, token management, editor capability sessions,
  multipart uploads, binary media/downloads, text exports and the WebSocket
  feed are never exposed.
- **Auth.** Every operation declares `bearerAuth` (`Authorization: Bearer
  dos_...`) and `cookieAuth` (the `dossier_session` browser session). Token
  management itself is session-only and lives outside this contract.
- **JSON only.** Request and success bodies are `application/json`; errors are
  RFC 9457 problem documents with a stable `code` member (see `ErrorOut`).
- **Generated, never hand-edited.** Regenerate after any route change:

  ```bash
  uv run python tools/export_openapi.py        # full UI snapshot
  uv run python tools/export_public_api.py     # this contract
  ```

  `--check` on both tools is the CI freshness gate; `oasdiff` guards the full
  snapshot against breaking changes. The client and MCP tasks generate their
  wire models from this public contract, never from the UI snapshot.

See DD4 in `../architecture.md` and hub ADR 0022
(`0022-api-token-client-mcp-program.md` in the ecosystem hub) for the token,
scope and forbidden-path policy.
