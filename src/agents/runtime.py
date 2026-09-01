from src.agents.echo import EchoAgent
from src.agents.registry import AgentRegistry

agent_registry = AgentRegistry()
agent_registry.register(EchoAgent())
