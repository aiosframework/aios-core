from dataclasses import dataclass, field
from typing import Protocol


class PrincipalConfigurationError(
    ValueError
):
    pass


class AuthenticationError(
    RuntimeError
):
    pass


@dataclass(frozen=True)
class Principal:
    subject: str
    roles: frozenset[str] = field(
        default_factory=frozenset
    )

    def __post_init__(self):
        if (
            not isinstance(self.subject, str)
            or not self.subject.strip()
        ):
            raise PrincipalConfigurationError(
                "principal subject must not be empty."
            )

        normalized_roles = set()

        for role in self.roles:
            if (
                not isinstance(role, str)
                or not role.strip()
            ):
                raise PrincipalConfigurationError(
                    "principal roles must be "
                    "non-empty strings."
                )

            normalized_roles.add(
                role.strip()
            )

        object.__setattr__(
            self,
            "subject",
            self.subject.strip(),
        )
        object.__setattr__(
            self,
            "roles",
            frozenset(normalized_roles),
        )


class Authenticator(Protocol):
    def authenticate(
        self,
        credential: str | None,
    ) -> Principal: ...
