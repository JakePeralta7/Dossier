# dossier-mcp

An MCP server (stdio) for the Dossier REST API. It wraps the independent
[`dossier-client`](../../clients/python/README.md) Python client and exposes the
public `/api/v1` operation set - shows, seasons, episodes, people, identity
matching, jobs, tracks, turns, transcript, stats, resources, exports and
training - to an MCP client such as OpenCode.

Single Python package, one synchronous HTTP client created at startup,
configuration via environment variables only. Built on the official MCP SDK
(`mcp.server.MCPServer`). Tool names are the public contract's operation ids
(for example `shows_list`, `identity_merge_clusters`), so every tool maps to
exactly one documented API operation.

> **Safety model:** reads are always available. Write tools are only
> registered when `DOSSIER_READ_ONLY=false` **and** a token is configured.
> Destructive tools additionally require `confirm=true`, and every tool
> carries MCP annotations so clients can warn before mutating anything. These
> are defence-in-depth measures, not a substitute for access control in
> Dossier: use a dedicated API token with the smallest scope that works, and
> remember the Dossier server enforces the token's scope itself.

## Configuration

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `DOSSIER_URL` | yes | - | Dossier base URL, for example `https://dossier.example.test`; `/api/v1` is appended when missing |
| `DOSSIER_ALLOW_INSECURE_HTTP` | for `http://` URLs | `false` | Set `true` to allow a plain-http `DOSSIER_URL`; only for a trusted LAN/local connection without TLS |
| `DOSSIER_ALLOW_PRIVATE_NETWORK` | for private/LAN hosts | `false` | Set `true` to allow loopback/private/link-local `DOSSIER_URL` hosts (e.g. `127.0.0.1`, RFC1918); only for a private network you control |
| `DOSSIER_API_TOKEN` | for writes | - | API token (`dos_...`), sent as `Authorization: Bearer`; optional for read-only use |
| `DOSSIER_TIMEOUT` | no | `30` | HTTP request timeout in seconds (maximum 120) |
| `DOSSIER_READ_ONLY` | no | `true` | `true` registers read tools only; `false` enables write tools |
| `DOSSIER_MAX_ROWS` | no | `100` | Hard cap on rows returned by a list tool |

Missing `DOSSIER_URL`, an invalid value, a plain-`http://` URL without
`DOSSIER_ALLOW_INSECURE_HTTP=true`, or `DOSSIER_READ_ONLY=false` without
`DOSSIER_API_TOKEN` aborts startup with a clear error naming the variable.
Private/loopback hosts are also blocked by default; a self-hosted LAN Dossier
requires `DOSSIER_ALLOW_PRIVATE_NETWORK=true` (and `DOSSIER_ALLOW_INSECURE_HTTP=true`
when it is not served over TLS). Booleans accept `true/false/1/0/yes/no/on/off`
(case-insensitive). `.env.example` is the canonical list; no `.env` file is ever read.

### Network trust model

The MCP connects only to the operator-configured `DOSSIER_URL` origin (the URL
guard pins every request to that origin). Public HTTPS is the safe default:
plain HTTP and private/loopback/link-local addresses are refused unless the
operator explicitly opts in. Opt in only for a Dossier instance you control on a
trusted network; plain HTTP exposes the bearer token and API data to anyone on
the network path, and private-network access means the MCP can reach an internal
service at the configured origin.

## Dossier authentication posture

Dossier's optional OIDC gate is **off by default** (LAN-direct, no per-user
auth). In that posture:

- Read-only tools work with no token at all.
- A configured `DOSSIER_API_TOKEN` is required for writes by this MCP even
  though Dossier itself would ignore a bearer while the gate is off. That is
  deliberate fail-closed behavior: a write tool always needs a credential.
- Token management routes answer 404 while OIDC is off; mint the token after
  enabling OIDC or use a session-authenticated instance.

When OIDC is on, mint a `dos_` token in **Settings > API access tokens** and
give it the `read` scope for this server's read-only mode, or `write` when
writes are enabled. The MCP cannot inspect the token's scope (the session probe
does not report scopes), so a read-scope token with writes enabled registers the
write tools but each call fails with `FORBIDDEN` from the server. The server's
scope check is the authorization boundary.

## Running

```powershell
$env:DOSSIER_URL = "http://127.0.0.1:8080"
$env:DOSSIER_API_TOKEN = "dos_..."   # optional for read-only, required for writes
uv run python -m dossier_mcp
```

Entrypoint: `python -m dossier_mcp` (or the `dossier-mcp` script). stdio
transport only. Logs go to stderr; stdout is MCP stdio only.

Example MCP client configuration (adjust the project path). This example targets
a local plain-http Dossier on loopback, so it explicitly opts into insecure HTTP
and private-network access; for a public HTTPS deployment, omit both opt-ins.

```json
{
  "mcpServers": {
    "dossier": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "<path-to-dossier>/mcp/dossier-mcp",
        "python",
        "-m",
        "dossier_mcp"
      ],
      "env": {
        "DOSSIER_URL": "http://127.0.0.1:8080",
        "DOSSIER_ALLOW_INSECURE_HTTP": "true",
        "DOSSIER_ALLOW_PRIVATE_NETWORK": "true",
        "DOSSIER_API_TOKEN": "<your Dossier API token>",
        "DOSSIER_READ_ONLY": "true"
      }
    }
  }
}
```

With Docker, pass secrets through from your environment so they never appear
in the config file (`-e VAR` without a value forwards it):

```json
{
  "mcpServers": {
    "dossier": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm",
        "-e", "DOSSIER_URL",
        "-e", "DOSSIER_ALLOW_INSECURE_HTTP",
        "-e", "DOSSIER_ALLOW_PRIVATE_NETWORK",
        "-e", "DOSSIER_API_TOKEN",
        "-e", "DOSSIER_READ_ONLY",
        "dossier-mcp:local"
      ]
    }
  }
}
```

## Excluded routes

The server never exposes, and the operation table rejects, these families:

- editor capability sessions and the editor project/bundle routes
  (`POST /api/episodes/{id}/edit/session` and everything under `/edit`);
- binary media, thumbnails, captions/text exports, resource files and any
  download (`/media`, `/file`, `/thumb`, `/captions`, ...);
- multipart or octet-stream uploads (episode upload, resource create/replace,
  editor project PUT);
- settings and configuration, first-run setup, OIDC/login/logout and the auth
  lifecycle, token management, credential tests and WebSocket tickets.

The operation table is the public contract filtered to `mcp_exposed`
operations, with a fail-closed policy check on top: an operation in a
forbidden family refuses to start the server instead of becoming a tool.
Tests prove forbidden paths resolve to no operation in their plain, encoded
and double-encoded forms.

## Tools

64 tools: 27 read tools (always registered) and 37 write tools (registered
only when writes are enabled). 10 of the writes are `WRITE_DESTRUCTIVE` -
deletes, merges/splits, bulk auto-assignment, carryover confirmation and
biometric enrollment - and require `confirm=true`. All annotations are derived
from the client registry metadata (`destructive`, method safety), never
hand-maintained.

Read tools: `shows_list`, `shows_get`, `shows_list_people`, `stats_episode`,
`stats_season`, `stats_show`, `episodes_list`, `episodes_get`,
`resources_list`, `seasons_list`, `people_list`, `people_get`,
`people_list_voiceprints`, `identity_matches`, `identity_carryover_preview`,
`identity_face_clusters`, `identity_suggest_matches`,
`identity_seed_proposals`, `jobs_list`, `jobs_get`, `tracks_list`,
`turns_list`, `turns_speaker_audit`, `turns_list_unattributed`,
`transcript_get`, `training_list_runs`, `training_get_run`.

Write tools: create/update/delete for shows, seasons, episodes, people and
resources; episode ingest/analyze, season/source updates, job enqueue/cancel,
speaker resolution/override, the identity merge/split/assign/confirm/enroll/
auto-assign/seat operations, exports and training-run creation. Request bodies
are the generated `dossier-client` wire models, so each tool's input schema is
the same contract the API validates.

## Result shapes

Paginated list tools accept `limit`/`offset` and return a uniform envelope:

```json
{
  "items": [{"id": "..."}],
  "total": 12,
  "returned_count": 1,
  "has_more": true,
  "next_offset": 1,
  "query_id": "abc123def456"
}
```

`limit` defaults to 50 and is clamped to `DOSSIER_MAX_ROWS`; one extra probe row
keeps `has_more` reliable. Bare-array endpoints return
`{items, total_count, returned_count, truncated}` where `truncated` marks the
`DOSSIER_MAX_ROWS` cap. Single-object tools return the Dossier object; deletes
return `{deleted: true, status}` and writes that return no body return
`{success: true, status}`. `query_id` is the correlation id written to stderr,
so a tool call can be lined up with logs.

## Errors

Failures are MCP tool errors with a code prefix. The HTTP status maps to:
`INVALID_INPUT` (400/422), `AUTH_FAILED` (401), `FORBIDDEN` (403), `NOT_FOUND`
(404), `CONFLICT` (409), `PAYLOAD_TOO_LARGE` (413), `UNSUPPORTED_MEDIA_TYPE`
(415), `RANGE_NOT_SATISFIABLE` (416), `PRECONDITION_REQUIRED` (428),
`RATE_LIMITED` (429), `SERVER_ERROR` (500), `UPSTREAM_ERROR` (502/503/504 and
transport failures), `HTTP_ERROR` (any other status). Non-HTTP codes:
`READ_ONLY`, `CONFIRMATION_REQUIRED`, `CONFIG_ERROR`, `INTERNAL_ERROR`.

Dossier's RFC 9457 problem detail is preserved in the message: the envelope
`code`, `detail`, `request_id` and the field errors grouped into a `fields`
view. Tokens are redacted from messages and logs, including the `dos_` shape,
Bearer headers, URL userinfo and `key=value` secrets.

## High-privilege data

Dossier has no roles or per-user data isolation: a token can read every show,
person, transcript, speaker turn and biometric metadata (voiceprints, face
clusters) the instance holds, and a write token can mutate all of it. Treat
tool output as sensitive personal data, do not paste it into untrusted
contexts, and prefer a short-lived token. No embeddings, raw media or binary
downloads are exposed here.

## Development

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q          # no network, fake transports only
uv build                   # sdist + wheel
uv run python tests/test_golden_parity.py   # regenerate golden files after an intentional change
docker build -f docker/dossier-mcp.Dockerfile -t dossier-mcp:dev .   # from the repo root
```

Tests never touch a live server. The opt-in integration suite runs only with
`DOSSIER_INTEGRATION=1` and a `DOSSIER_URL` (read-only; it discovers rows
through the API and never hardcodes UUIDs):

```powershell
$env:DOSSIER_URL = "http://127.0.0.1:8080"
$env:DOSSIER_INTEGRATION = "1"
uv run pytest -q -m integration
```

## Image and gateway status

The Dockerfile is digest-pinned (the same `python:3.14-slim` and uv digests
already pinned elsewhere in this repository) and runs non-root. The GHCR
workflow (`publish-dossier-mcp.yml`) is tag-gated (`dossier-mcp-v*`) and
operator-gated by the `ghcr-dossier-mcp` environment; it has never been run and
no image is published. No mcp-gateway catalog entry exists yet: a catalog entry
needs a real, operator-approved published digest (never an invented one), and
the hub `ghcr` edge is added only after that. Until then, run the stdio server
from source or a locally built image.

## License

MIT (declared in `pyproject.toml`).