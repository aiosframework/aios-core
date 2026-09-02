from src.connectors.base import (
    Connector,
)


class ConnectorRegistryError(RuntimeError):
    pass


class ConnectorRegistry:
    def __init__(self):
        self._connectors: dict[
            str,
            Connector,
        ] = {}

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        if not isinstance(name, str):
            raise ConnectorRegistryError("connector name must be a string.")

        normalized = name.strip().lower()

        if not normalized:
            raise ConnectorRegistryError("connector name must not be empty.")

        return normalized

    def register(
        self,
        connector: Connector,
    ) -> None:
        name = self._normalize_name(connector.name)

        description = getattr(
            connector,
            "description",
            None,
        )

        if (
            not isinstance(
                description,
                str,
            )
            or not description.strip()
        ):
            raise ConnectorRegistryError(f"connector '{name}' must have a description.")

        for method_name in (
            "start",
            "close",
            "invoke",
        ):
            if not callable(
                getattr(
                    connector,
                    method_name,
                    None,
                )
            ):
                raise ConnectorRegistryError(f"connector '{name}' must implement {method_name}().")

        if name in self._connectors:
            raise ConnectorRegistryError(f"connector already registered: {name}")

        self._connectors[name] = connector

    def get(
        self,
        name: str,
    ) -> Connector:
        normalized = self._normalize_name(name)

        try:
            return self._connectors[normalized]
        except KeyError as exc:
            raise ConnectorRegistryError(f"connector not registered: {normalized}") from exc

    def names(self) -> list[str]:
        return sorted(self._connectors)

    @property
    def count(self) -> int:
        return len(self._connectors)
