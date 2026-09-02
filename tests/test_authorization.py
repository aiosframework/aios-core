from src.security.authorization import (
    ROLE_CAPABILITIES,
    Capability,
    principal_has_capability,
)
from src.security.base import Principal


def test_operator_has_complete_capability_set():
    operator = Principal(
        subject="operator-user",
        roles=frozenset({"operator"}),
    )

    assert ROLE_CAPABILITIES["operator"] == frozenset(Capability)

    for capability in Capability:
        assert principal_has_capability(
            operator,
            capability,
        )


def test_unknown_role_has_no_capabilities():
    viewer = Principal(
        subject="viewer-user",
        roles=frozenset({"viewer"}),
    )

    for capability in Capability:
        assert not principal_has_capability(
            viewer,
            capability,
        )


def test_role_lookup_is_normalized():
    operator = Principal(
        subject="normalized-user",
        roles=frozenset({" Operator "}),
    )

    assert principal_has_capability(
        operator,
        Capability.TOOL_EXECUTE,
    )
