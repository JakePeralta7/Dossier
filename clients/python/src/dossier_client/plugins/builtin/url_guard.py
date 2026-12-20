"""Origin guard: pin every request to the configured origin.

Every request must stay on the origin of the configured base URL. Loopback,
link-local (including cloud metadata addresses), private, reserved and
unspecified addresses are rejected unless the caller explicitly allows a
private network (Dossier is often self-hosted on a LAN, but the secure default
is to refuse it). Literal non-public addresses, blocked local hostnames and
non-canonical numeric IPv4 forms (decimal, shorthand, octal or hex) are refused
without a lookup; any other hostname is resolved and every A/AAAA answer must be
public, failing closed when resolution fails or returns no addresses.

Residual risk: resolution happens at construction and again on every request
validation, before httpx connects. A malicious resolver can return a public
address during validation and a private one when httpx resolves again (DNS
rebinding). The validated-origin pin plus rejecting literal private addresses
bounds the exposure; a connect-time resolver pin would be the defence against
that rebinding window.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Iterable
from urllib.parse import SplitResult, urlsplit

from ...errors import ConfigurationError
from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["UrlGuardPlugin"]

#: Hostnames that always mean "this machine" or a metadata service.
_BLOCKED_HOSTNAMES = frozenset(
    {"localhost", "metadata", "metadata.google.internal", "metadata.goog"}
)

_DEFAULT_PORTS = {"http": 80, "https": 443}

Resolver = Callable[[str], Iterable[str]]

#: One label of a numeric IPv4 form: decimal, octal or hex, with shorthand.
_NUMERIC_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")


def _default_resolver(hostname: str) -> tuple[str, ...]:
    """Resolve all A/AAAA addresses for ``hostname``."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for family, _type, _proto, _canonname, sockaddr in infos:
        if family in (socket.AF_INET, socket.AF_INET6):
            addresses.append(str(sockaddr[0]))
    return tuple(addresses)


def _is_numeric_hostname(name: str) -> bool:
    """Whether ``name`` is a numeric IPv4 form (canonical or shorthand)."""
    labels = name.split(".")
    if not labels:
        return False
    return all(_NUMERIC_LABEL_RE.fullmatch(label) is not None for label in labels)


class UrlGuardPlugin(Plugin):
    """Pin every request to the configured origin and refuse non-public hosts."""

    id = "url_guard"
    slot = PluginSlot.SECURITY
    protected = True

    def __init__(
        self,
        base_url: str,
        *,
        allow_private_network: bool = False,
        resolver: Resolver | None = None,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
            raise ConfigurationError(
                f"URL guard needs an absolute http(s) base URL, got {base_url!r}"
            )
        if parts.username is not None or parts.password is not None:
            raise ConfigurationError("URL guard base URL must not contain userinfo")
        self._scheme = parts.scheme
        self._host = parts.hostname.lower()
        self._port = _port(parts)
        self._allow_private_network = allow_private_network
        self._resolver: Resolver = resolver if resolver is not None else _default_resolver
        self._check_network(self._host)
        self._origin = f"{self._scheme}://{self._host}:{self._port}"

    def before_request(self, ctx: RequestContext) -> None:
        self.validate_url(ctx.url)

    def validate_url(self, url: str) -> None:
        """Reject ``url`` unless it is on the configured origin and public enough."""
        parts = urlsplit(url)
        if parts.scheme not in _DEFAULT_PORTS:
            raise ConfigurationError(f"URL must be absolute http(s): {url!r}")
        if parts.username is not None or parts.password is not None:
            raise ConfigurationError("URL must not contain userinfo")
        if not parts.hostname:
            raise ConfigurationError(f"URL has no host: {url!r}")
        origin = (parts.scheme, parts.hostname.lower(), _port(parts))
        if origin != (self._scheme, self._host, self._port):
            raise ConfigurationError(f"URL {url!r} leaves the configured origin {self._origin}")
        self._check_network(parts.hostname)

    def _check_network(self, hostname: str) -> None:
        if self._allow_private_network:
            return
        name = hostname.lower().rstrip(".")
        if not name:
            raise ConfigurationError(f"URL guard blocks empty hostname {hostname!r}")
        if name in _BLOCKED_HOSTNAMES or name.endswith(".localhost"):
            raise ConfigurationError(f"URL guard blocks local hostname {hostname!r}")
        try:
            literal = ipaddress.ip_address(name)
        except ValueError:
            literal = None
        if literal is not None:
            if isinstance(literal, ipaddress.IPv4Address) and str(literal) != name:
                raise ConfigurationError(
                    f"URL guard blocks non-canonical numeric host {hostname!r}"
                )
            self._require_public(literal, hostname)
            return
        if _is_numeric_hostname(name):
            raise ConfigurationError(f"URL guard blocks non-canonical numeric host {hostname!r}")
        answers = self._resolve(name)
        if not answers:
            raise ConfigurationError(f"URL guard could not resolve hostname {hostname!r}")
        for answer in answers:
            try:
                address = ipaddress.ip_address(str(answer).split("%", 1)[0])
            except ValueError as exc:
                raise ConfigurationError(
                    f"URL guard got invalid address {answer!r} for hostname {hostname!r}"
                ) from exc
            self._require_public(address, hostname)

    def _resolve(self, hostname: str) -> tuple[str, ...]:
        try:
            return tuple(str(address) for address in self._resolver(hostname))
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"URL guard could not resolve hostname {hostname!r}: {type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _require_public(
        address: ipaddress.IPv4Address | ipaddress.IPv6Address, hostname: str
    ) -> None:
        candidates = [address]
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            candidates.append(address.ipv4_mapped)
        for candidate in candidates:
            if not candidate.is_global:
                raise ConfigurationError(
                    f"URL guard blocks {hostname!r} resolving to non-public address {candidate}"
                    " (set allow_private_network=True to opt in)"
                )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(origin={self._origin!r},"
            f" allow_private_network={self._allow_private_network!r})"
        )


def _port(parts: SplitResult) -> int:
    try:
        port = parts.port
    except ValueError as exc:
        raise ConfigurationError(f"invalid port in URL: {parts.netloc!r}") from exc
    if port is not None:
        return port
    return _DEFAULT_PORTS[parts.scheme]
