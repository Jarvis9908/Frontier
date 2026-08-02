#!/usr/bin/env python3
from __future__ import annotations

import pytest

from frontier.kv_cache.domain_resolver import resolve_cache_domain_id


def test_replica_policy_always_domain_zero() -> None:
    assert (
        resolve_cache_domain_id(
            "replica", request_id=5, session_id=7, num_domains=1
        )
        == 0
    )


def test_session_hash_policy_is_deterministic() -> None:
    assert (
        resolve_cache_domain_id(
            "session_hash", request_id=0, session_id=7, num_domains=8
        )
        == 7
    )
    assert (
        resolve_cache_domain_id(
            "session_hash", request_id=1, session_id=7, num_domains=8
        )
        == 7
    )
    assert (
        resolve_cache_domain_id(
            "session_hash", request_id=0, session_id=10, num_domains=8
        )
        == 2
    )


def test_session_hash_requires_session_id() -> None:
    with pytest.raises(ValueError, match="session_id"):
        resolve_cache_domain_id(
            "session_hash", request_id=1, session_id=None, num_domains=8
        )


def test_round_robin_policy() -> None:
    assert (
        resolve_cache_domain_id(
            "round_robin", request_id=3, session_id=7, num_domains=8
        )
        == 3
    )
    with pytest.raises(ValueError, match="request id"):
        resolve_cache_domain_id(
            "round_robin", request_id=None, session_id=7, num_domains=8
        )


def test_unknown_assignment_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_cache_domain_id(
            "random", request_id=1, session_id=7, num_domains=8
        )
