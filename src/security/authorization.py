from enum import Enum

from src.security.base import Principal


class Capability(str, Enum):
    INVENTORY_READ = "inventory.read"
    CHAT_EXECUTE = "chat.execute"
    AGENT_EXECUTE = "agent.execute"
    SESSION_READ = "session.read"
    SESSION_DELETE = "session.delete"
    TOOL_EXECUTE = "tool.execute"
    APPROVAL_DECIDE = "approval.decide"
    APPROVAL_READ = "approval.read"
    APPROVAL_MAINTAIN = "approval.maintain"


ROLE_CAPABILITIES: dict[
    str,
    frozenset[Capability],
] = {
    "operator": frozenset(Capability),
}


def principal_has_capability(
    principal: Principal,
    capability: Capability,
) -> bool:
    for role in principal.roles:
        capabilities = ROLE_CAPABILITIES.get(
            role.strip().lower(),
            frozenset(),
        )

        if capability in capabilities:
            return True

    return False
