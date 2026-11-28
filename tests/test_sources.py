# SPDX-License-Identifier: Elastic-2.0
import socket

from sportspicker_ai.ports import SourceSpec
from sportspicker_ai.sources import open_sources

PUBLIC = lambda host, port, *a, **k: [(socket.AF_INET, 0, 0, "", ("93.184.216.34", 0))]
ODDS = SourceSpec(slug="odds", url="https://odds.example.com/mcp", secret_ref="ODDS_KEY", header_name="X-Key")
OPEN = SourceSpec(slug="open", url="https://open.example.com/mcp", secret_ref=None, header_name=None)


def test_an_approved_source_opens_with_its_secret_in_its_header():
    made = []
    clients, notes = open_sources([ODDS, OPEN], secrets={"ODDS_KEY": "k1"}.__getitem__,
                                  approved_hosts={"odds.example.com", "open.example.com"}, resolve=PUBLIC,
                                  client_factory=lambda url, headers: made.append((url, headers)) or url)
    assert made == [("https://odds.example.com/mcp", {"X-Key": "k1"}), ("https://open.example.com/mcp", {})]
    assert notes == [] and len(clients) == 2


def test_a_missing_secret_skips_the_source_without_naming_its_value():
    clients, notes = open_sources([ODDS], secrets={}.__getitem__, approved_hosts={"odds.example.com"},
                                  resolve=PUBLIC, client_factory=lambda url, headers: url)
    assert clients == [] and notes == ["source odds skipped: secret unavailable"]
