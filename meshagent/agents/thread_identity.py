"""Thread ownership keys from authenticated account context."""

import hashlib
import json
import re

from meshagent.api import Participant

_ACCOUNT_PREFIX = "authenticated_"
_ACCOUNT_KEY = re.compile(r"authenticated_[0-9a-f]{64}")


def thread_owner_key(participant: Participant | None) -> str | None:
    if participant is None or not participant.id.strip():
        return None
    identity = participant.authenticated_identity
    room_name = participant.authenticated_room_name
    if identity is not None and isinstance(room_name, str) and room_name.strip():
        components = [
            identity.project_id,
            room_name,
            identity.subject_type,
            identity.subject_id,
        ]
        digest = hashlib.sha256(
            json.dumps(components, separators=(",", ":"), ensure_ascii=True).encode()
        ).hexdigest()
        return _ACCOUNT_PREFIX + digest
    # Caller-selected connection IDs must not impersonate account keys.
    if _ACCOUNT_KEY.fullmatch(participant.id):
        return None
    return participant.id


def participant_owns_thread(participant: Participant | None, owner: str | None) -> bool:
    if participant is None or owner is None:
        return False
    key = thread_owner_key(participant)
    if key is None:
        return False
    if owner == key:
        return True
    # Recorded connection ownership cannot be migrated from a display name
    # or from a different connection, even one with a verified account.
    return _ACCOUNT_KEY.fullmatch(owner) is None and owner == participant.id
