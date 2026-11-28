# SPDX-License-Identifier: Elastic-2.0
"""
Which outside sources an agent may reach.

A source is a URL a
club admin asks the agent to call, so without a check it is a way to point
the agent at the deployment's own network or a cloud metadata address. A
URL is accepted only when

  1. its scheme is https (a source may carry a secret header, which must
     never cross the wire in clear),
  2. its host (lowercased, port ignored) is on the deployment's approved
     list, and
  3. EVERY address the host resolves to is public: a private, loopback,
     link-local, site-local (fec0::/10), multicast, reserved, unspecified or
     otherwise non-global address (IPv4-mapped IPv6 unwrapped first) refuses
     it, and so does a host that does not resolve.

No host is waived as internal: SportsPicker's own data
reaches an agent through its tools, never as a source.

The check runs when a source is saved and before every run. Residual risk:
the check is before the connection, not inside it, so a DNS
answer that changes between the check and the connect (rebinding) is not
caught.
"""
import ipaddress
import re
import socket
from collections.abc import Callable
from typing import Literal
from urllib.parse import urlsplit

Reason = Literal["scheme", "host not approved", "private address", "host did not resolve"]


class SourceRefused(Exception):
    """`reason` says why; safe to show (no secrets, no URL)."""

    def __init__(self, reason: Reason):
        super().__init__(reason)
        self.reason = reason


def _system_resolve(host, port, *args, **kwargs):
    # Looked up at call time so a test can patch socket.getaddrinfo.
    return socket.getaddrinfo(host, port, *args, **kwargs)


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
            or ip.is_reserved or ip.is_unspecified):
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:
        return False
    return ip.is_global


def check_source_url(url: str, approved: set[str], *, resolve: Callable = _system_resolve) -> None:
    parts = urlsplit(url or "")
    if parts.scheme != "https":
        raise SourceRefused("scheme")
    host = (parts.hostname or "").lower()
    if not host or host not in approved:
        raise SourceRefused("host not approved")
    try:
        addresses = [a[4][0] for a in resolve(host, None)]
    except OSError:
        addresses = []
    if not addresses:
        raise SourceRefused("host did not resolve")
    if not all(_public(a) for a in addresses):
        raise SourceRefused("private address")


_HOST = re.compile(r"^(?=.{1,253}$)[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$")


def clean_host(value: str) -> str:
    """The lowercased bare hostname, or ValueError saying what is wrong."""
    host = (value or "").strip().lower()
    if not _HOST.match(host):
        raise ValueError(f"invalid host {value!r}: expected a bare hostname (no scheme, port, path or wildcard)")
    return host
