# SPDX-License-Identifier: Elastic-2.0
import socket

import pytest

from sportspicker_ai.hosts import SourceRefused, check_source_url, clean_host

APPROVED = {"odds.example.com"}


def answers(*addresses):
    return lambda host, port, *a, **k: [(socket.AF_INET, 0, 0, "", (addr, 0)) for addr in addresses]


def refused(url, resolve, approved=APPROVED):
    with pytest.raises(SourceRefused) as caught:
        check_source_url(url, approved, resolve=resolve)
    return caught.value.reason


def test_an_approved_public_host_passes_whatever_its_case_and_port():
    check_source_url("https://Odds.Example.com:443/mcp", APPROVED, resolve=answers("93.184.216.34"))


@pytest.mark.parametrize("url", ["http://odds.example.com/mcp", "ftp://odds.example.com/", "odds.example.com", ""])
def test_only_https(url):
    assert refused(url, answers("93.184.216.34")) == "scheme"


def test_a_host_not_on_the_list():
    assert refused("https://evil.example.net/", answers("93.184.216.34")) == "host not approved"


@pytest.mark.parametrize("address", ["10.0.0.5", "127.0.0.1", "169.254.169.254", "fec0::1",
                                     "::ffff:10.0.0.1", "0.0.0.0", "224.0.0.1"])
def test_a_private_or_special_address(address):
    assert refused("https://odds.example.com/", answers(address)) == "private address"


def test_one_private_answer_among_public_ones_is_enough():
    assert refused("https://odds.example.com/", answers("93.184.216.34", "10.1.2.3")) == "private address"


def test_a_host_that_does_not_resolve():
    def fails(*a, **k):
        raise socket.gaierror("no such host")
    assert refused("https://odds.example.com/", fails) == "host did not resolve"


@pytest.mark.parametrize("value, expected", [("Odds.Example.com", "odds.example.com"), (" odds.example.com ", "odds.example.com")])
def test_clean_host(value, expected):
    assert clean_host(value) == expected


@pytest.mark.parametrize("value", ["https://odds.example.com", "odds.example.com:443", "*.example.com", "odds.example.com/x", ""])
def test_clean_host_refuses_anything_but_a_bare_name(value):
    with pytest.raises(ValueError, match="bare hostname"):
        clean_host(value)
