from enum import Enum

from src.security.base import Principal


class Capability(str, Enum):
    INVENTORY_READ = "inventory.read"
    DOCUMENT_INGEST = "document.ingest"
    CHAT_EXECUTE = "chat.execute"
    AGENT_EXECUTE = "agent.execute"
    SESSION_READ = "session.read"
    SESSION_DELETE = "session.delete"
    TOOL_EXECUTE = "tool.execute"
    TOOL_COMPUTE = "tool.compute"
    TOOL_EXTERNAL_IO = "tool.external_io"
    TOOL_FILESYSTEM = "tool.filesystem"
    TOOL_ENTERPRISE = "tool.enterprise"
    TOOL_OTHER = "tool.other"
    APPROVAL_DECIDE = "approval.decide"
    APPROVAL_READ = "approval.read"
    APPROVAL_MAINTAIN = "approval.maintain"
    EXECUTION_MAINTAIN = "execution.maintain"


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
