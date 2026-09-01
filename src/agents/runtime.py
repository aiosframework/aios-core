from src.agents.echo import EchoAgent
from src.agents.llm import LLMAgent
from src.agents.registry import AgentRegistry
from src.llm.gateway import llm_gateway
from src.llm.router import model_router

agent_registry = AgentRegistry()

agent_registry.register(
    EchoAgent()
)

agent_registry.register(
    LLMAgent(
        name="assistant",
        gateway=llm_gateway,
        router=model_router,
        profile="free",
    )
)
