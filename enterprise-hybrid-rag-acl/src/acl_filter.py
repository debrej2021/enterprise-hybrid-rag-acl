from __future__ import annotations

from typing import Iterable, List
from src.models import DocumentChunk, UserContext


def prefilter_by_acl(
    corpus: Iterable[DocumentChunk], user: UserContext
) -> List[DocumentChunk]:
    """
    Enforce tenant isolation and role-based access BEFORE any retrieval scoring.

    A chunk is eligible only if:
    1. Its tenant_id matches the caller's tenant_id.
    2. At least one of its allowed_roles intersects with the caller's roles
       (or allowed_roles is empty, indicating tenant-wide visibility).
    """
    user_roles = set(user.roles)
    eligible: List[DocumentChunk] = []

    for chunk in corpus:
        if chunk.tenant_id != user.tenant_id:
            continue
        if not chunk.allowed_roles or user_roles.intersection(chunk.allowed_roles):
            eligible.append(chunk)

    return eligible
