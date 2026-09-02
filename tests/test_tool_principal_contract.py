from src.security.base import Principal
from src.tools.base import ToolRequest


def test_tool_request_keeps_trusted_principal_separate_from_context():
    principal = Principal(
        subject="operator-1",
        roles=frozenset(
            {
                "operator",
            }
        ),
    )

    untrusted_context = {
        "subject": "spoofed-user",
        "roles": [
            "approver",
        ],
        "approved": True,
    }

    request = ToolRequest(
        arguments={
            "operation": "multiply",
            "a": 6,
            "b": 7,
        },
        principal=principal,
        context=untrusted_context,
    )

    assert request.principal is principal
    assert request.principal.subject == "operator-1"
    assert request.principal.roles == frozenset(
        {
            "operator",
        }
    )

    assert request.context == untrusted_context
    assert request.context["subject"] == "spoofed-user"
    assert request.context["approved"] is True


def test_tool_request_has_no_trusted_principal_by_default():
    request = ToolRequest(
        context={
            "subject": "spoofed-user",
            "roles": [
                "approver",
            ],
        }
    )

    assert request.principal is None
    assert request.context["subject"] == "spoofed-user"
