from __future__ import annotations

import zlib
from typing import Optional


def resolve_cache_domain_id(
    assignment: str,
    *,
    request_id: Optional[int],
    session_id: Optional[object],
    num_domains: int,
) -> int:
    """Map a request to a node-local cache domain.

    Policies:
      - "replica": always domain 0 (one domain per replica; DP deployments);
      - "session_hash": deterministic hash of session_id modulo domains;
      - "round_robin": request_id modulo domains.
    """
    num_domains = max(int(num_domains), 1)
    if assignment == "replica":
        return 0
    if assignment == "session_hash":
        if session_id is None:
            raise ValueError(
                "cache_domain_assignment='session_hash' requires a request "
                "session_id"
            )
        if isinstance(session_id, int):
            return int(session_id) % num_domains
        return zlib.crc32(str(session_id).encode("utf-8")) % num_domains
    if assignment == "round_robin":
        if request_id is None:
            raise ValueError(
                "cache_domain_assignment='round_robin' requires a request id"
            )
        return int(request_id) % num_domains
    raise ValueError(
        f"Unsupported cache_domain_assignment: {assignment!r}"
    )
