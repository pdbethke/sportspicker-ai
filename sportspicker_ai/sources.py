# SPDX-License-Identifier: Elastic-2.0
"""
Outside MCP sources for a run: each checked (hosts.check_source_url) before
it is opened, its secret read by reference and sent in the header the source
names. A refused source is skipped, with a note saying why; a run never fails
for a missing source. A secret's value is never put in a note or an error.
"""
from collections.abc import Callable

from .hosts import SourceRefused, check_source_url
from .ports import SourceSpec


def _mcp_client(url: str, headers: dict[str, str]):
    from strands.tools.mcp import MCPClient
    return MCPClient(url=url, headers=headers)


def open_sources(specs, *, secrets: Callable[[str], str], approved_hosts: set[str],
                 resolve=None, client_factory=_mcp_client) -> tuple[list, list[str]]:
    clients, notes = [], []
    for spec in specs:
        spec: SourceSpec
        try:
            if resolve is None:
                check_source_url(spec.url, approved_hosts)
            else:
                check_source_url(spec.url, approved_hosts, resolve=resolve)
        except SourceRefused as refused:
            notes.append(f"source {spec.slug} skipped: {refused.reason}")
            continue
        headers = {}
        if spec.secret_ref is not None:
            try:
                headers[spec.header_name] = secrets(spec.secret_ref)
            except Exception:
                notes.append(f"source {spec.slug} skipped: secret unavailable")
                continue
        clients.append(client_factory(spec.url, headers))
    return clients, notes
