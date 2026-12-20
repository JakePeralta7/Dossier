# dossier-client

Python client for the Dossier public programmatic API (`/api/v1`),
maintained in `clients/python` in the
[Dossier](https://github.com/JakePeralta7/Dossier) repository.

The client is layered: a transport (httpx behind injectable protocols), a
typed RFC 9457 error hierarchy mapped to Dossier's `ErrorOut` envelope, a
retry policy and pagination helpers, a declarative operation registry, an
ordered plugin chain, an executor that owns retries and error mapping, typed
resources and the `DossierClient`/`AsyncDossierClient` facades.

The wire models are generated from the committed public contract
(`docs/api/public-v1.openapi.json`); the operation registry, transport,
errors, retry, pagination and resources are hand-written.

## Install

Python 3.14 or newer is required.

Distribution is tag-gated and operator-approved: `dossier-client` is set up
for PyPI Trusted Publishing, but it is a pre-release until a
`dossier-client-v<version>` tag runs that workflow with operator approval.
Nothing is claimed to be live on PyPI before then; build and consume the local
wheel (`uv build --no-sources` in this directory) until the release is
published.

Once the release is published, install the exact pin:

```console
uv add dossier-client==0.1.0
```

or with pip:

```console
pip install dossier-client==0.1.0
```

## Quick start

```python
from pydantic import SecretStr

from dossier_client import DossierClient

with DossierClient("https://dossier.example.com", SecretStr("dos_fake_token")) as client:
    shows = client.shows.list(limit=20)  # OperationResult, data is a Page
    for show in shows.page.items:
        print(show.name)

    detail = client.shows.get("0190f2c0-0000-7000-8000-000000000001")
    print(detail.data.title)
```

Every operation is also reachable through
`client.execute("<operation id>", ...)`; `python -m dossier_client.registry
--check` prints and validates the table. `AsyncDossierClient` mirrors the
facade with `execute`/`aclose` for async consumers.

## Coverage and exclusions

`dossier-client` targets the committed public contract
(`docs/api/public-v1.openapi.json`, 64 JSON operations): every one is
registered with the contract's own operation id and reachable through a typed
resource method or `execute()`.

Deliberate exclusions, all outside that contract:

- **Binary media, downloads and text exports** (media, thumbnails, file
  contents, captions/SRT, bundle, editor project files) are not typed. Use
  `request_raw()` for a download escape hatch; it keeps the origin, TLS,
  redirect, timeout and forbidden-path rules.
- **Multipart and octet-stream uploads** (episode upload, resource
  create/replace, editor project PUT) are not modelled: the public contract is
  JSON-only.
- **Editor capability sessions** (`POST /api/episodes/{id}/edit/session`) are
  never exposed: they mint a per-session token that bypasses scopes, and the
  path is token-forbidden in `request_raw()` too.
- **Settings, setup, auth/OIDC lifecycle and token management** are
  session-only server routes and are never part of the token-authenticated
  registry; `request_raw()` refuses their path families.

## Errors

Failures raise a subclass of `DossierClientError` that preserves the
server's `code`, `detail`, `request_id` and field `errors`:

```python
from dossier_client import DossierClient, NotFoundError, ValidationFailedError

try:
    client.episodes.get(episode_id)
except NotFoundError as exc:
    print(exc.code, exc.request_id)
except ValidationFailedError as exc:
    print(exc.fields)
```

Status mapping: 400/422 `ValidationFailedError`, 401
`AuthenticationError`, 403 `PermissionDeniedError`, 404 `NotFoundError`,
409 `ConflictError`, 413 `PayloadTooLargeError`, 415
`UnsupportedMediaTypeError`, 416 `RangeNotSatisfiableError`, 428
`PreconditionRequiredError`, 429 `RateLimitedError` (with `retry_after`),
5xx `ServerError`.

## Pagination

Dossier list endpoints mix shapes. `Page.from_result(result)` normalizes the
`Page[T]` envelope (`items`, `total`, `limit`, `offset`) and the helpers
`iter_all`/`aiter_all` iterate with a hard row cap:

```python
from dossier_client import Page, iter_all

first = Page.from_result(client.jobs.list())
for job in iter_all(lambda offset, limit: client.jobs.list(offset=offset, limit=limit)):
    print(job.id)
```

## Raw downloads

The public contract is JSON-only. For binary media or downloads that live
outside it, `client.request_raw("GET", "/api/...") ` returns the untouched
`RawResponse`; the same TLS, redirect, timeout, token-redaction and
forbidden-path rules apply, and only relative `/api/...` paths on the
configured origin are accepted.

## Transport

```python
from dossier_client import HttpxSyncTransport, PreparedRequest, Timeout, normalize_base_url

base_url = normalize_base_url("https://dossier.example.com")  # ends in /api/v1
transport = HttpxSyncTransport()  # TLS verification on, redirects off
try:
    response = transport.send(
        PreparedRequest(
            method="GET",
            url=f"{base_url}/healthz",
            headers={"Accept": "application/json"},
            content=None,
            timeout=Timeout(read=10),
        )
    )
finally:
    transport.close()
```

`FakeTransport` and `make_response` from `dossier_client.testing` exercise the
same code path without a network.

## Pinning for consumers

`dossier-client` is distributed through PyPI Trusted Publishing only after a
`dossier-client-v<version>` tag and operator approval, so treat it as a
pre-release until that workflow has run. Its major version tracks the Dossier
public API path major (1.x is `/api/v1`; this is 0.x before the first stable
release). Consumers declare an exact pin (`dossier-client==0.1.0`) and commit
their lockfile; no ranges, path sources or vendored copies.

## License

MIT. See [LICENSE](LICENSE).
