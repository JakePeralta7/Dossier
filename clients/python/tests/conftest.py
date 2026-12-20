"""Test-suite isolation: the URL guard's default resolver never hits DNS.

Unit tests use ``dossier.example.com`` as a stand-in public host. The URL guard
resolves hostnames by default, so this autouse fixture answers that name with a
fixed public address and fails every other lookup, keeping the suite offline.
Tests that exercise resolution inject their own resolver.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest

_PUBLIC_ADDRESSES = {
    "dossier.example.com": ("93.184.216.34",),
    "evil.example.com": ("93.184.216.34",),
}


@pytest.fixture(autouse=True)
def _offline_dns(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def fake_getaddrinfo(host, *_args, **_kwargs):
        if isinstance(host, str) and host.lower().rstrip(".") in _PUBLIC_ADDRESSES:
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    (address, 443),
                )
                for address in _PUBLIC_ADDRESSES[host.lower().rstrip(".")]
            ]
        raise socket.gaierror(socket.EAI_NONAME, f"unexpected DNS lookup for {host!r}")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    yield
