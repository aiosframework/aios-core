from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from src.connectors.base import (
    Connector,
    ConnectorError,
    ConnectorRequest,
    ConnectorResult,
)
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolCategory,
    ToolError,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
)


class ConnectorToolConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class ConnectorToolConfig:
    name: str
    description: str
    parameters: Mapping[
        str,
        object,
    ]
    category: ToolCategory
    risk_level: ToolRiskLevel
    required_capability: Capability
    decision: ToolPolicyDecision

    def __post_init__(self) -> None:
        if (
            not isinstance(
                self.name,
                str,
            )
            or not self.name.strip()
        ):
            raise (ConnectorToolConfigurationError("connector tool name must not be empty."))

        if (
            not isinstance(
                self.description,
                str,
            )
            or not self.description.strip()
        ):
            raise (ConnectorToolConfigurationError("connector tool description must not be empty."))

        if not isinstance(
            self.parameters,
            Mapping,
        ):
            raise (ConnectorToolConfigurationError("connector tool parameters must be a mapping."))

        if not isinstance(
            self.category,
            ToolCategory,
        ):
            raise (
                ConnectorToolConfigurationError("connector tool category must be a ToolCategory.")
            )

        if not isinstance(
            self.risk_level,
            ToolRiskLevel,
        ):
            raise (ConnectorToolConfigurationError("connector tool risk must be a ToolRiskLevel."))

        if not isinstance(
            self.required_capability,
            Capability,
        ):
            raise (
                ConnectorToolConfigurationError("connector tool capability must be a Capability.")
            )

        if not isinstance(
            self.decision,
            ToolPolicyDecision,
        ):
            raise (
                ConnectorToolConfigurationError(
                    "connector tool decision must be a ToolPolicyDecision."
                )
            )

        object.__setattr__(
            self,
            "name",
            self.name.strip().lower(),
        )

        object.__setattr__(
            self,
            "description",
            self.description.strip(),
        )

        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(dict(self.parameters)),
        )


class ConnectorToolAdapter:
    def __init__(
        self,
        connector: Connector,
        config: ConnectorToolConfig,
    ):
        self._connector = connector
        self._config = config

    @property
    def connector_name(self) -> str:
        return self._connector.name

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def description(self) -> str:
        return self._config.description

    @property
    def parameters(
        self,
    ) -> Mapping[str, object]:
        return self._config.parameters

    @property
    def category(
        self,
    ) -> ToolCategory:
        return self._config.category

    @property
    def risk_level(
        self,
    ) -> ToolRiskLevel:
        return self._config.risk_level

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        connector_request = ConnectorRequest(arguments=(request.arguments))

        try:
            result = self._connector.invoke(connector_request)
        except ConnectorError as exc:
            raise ToolError(str(exc)) from exc

        if not isinstance(
            result,
            ConnectorResult,
        ):
            raise ToolError("connector returned an invalid result.")

        return ToolResult(
            output=result.output,
            metadata={
                "connector": (self._connector.name),
            },
        )


def build_connector_tool_registration(
    connector: Connector,
    config: ConnectorToolConfig,
) -> ToolSecurityRegistration:
    adapter = ConnectorToolAdapter(
        connector,
        config,
    )

    return ToolSecurityRegistration(
        tool=adapter,
        required_capability=(config.required_capability),
        decision=config.decision,
    )
