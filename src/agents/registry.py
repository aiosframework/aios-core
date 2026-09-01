from src.agents.base import Agent


class AgentRegistryError(RuntimeError):
    pass


class AgentRegistry:
    def __init__(self):
        self._agents: dict[str, Agent] = {}

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        normalized = name.strip().lower()

        if not normalized:
            raise AgentRegistryError(
                "agent name must not be empty."
            )

        return normalized

    def register(
        self,
        agent: Agent,
    ) -> None:
        name = self._normalize_name(
            agent.name
        )

        if not callable(
            getattr(agent, "run", None)
        ):
            raise AgentRegistryError(
                f"agent '{name}' must implement run()."
            )

        if name in self._agents:
            raise AgentRegistryError(
                f"agent already registered: {name}"
            )

        self._agents[name] = agent

    def get(
        self,
        name: str,
    ) -> Agent:
        normalized = self._normalize_name(
            name
        )

        try:
            return self._agents[normalized]
        except KeyError as exc:
            raise AgentRegistryError(
                f"agent not registered: {normalized}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._agents)

    @property
    def count(self) -> int:
        return len(self._agents)
