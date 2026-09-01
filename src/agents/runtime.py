from src.agents.echo import EchoAgent
from src.agents.langgraph import LangGraphToolAgent
from src.agents.llm import LLMAgent
from src.agents.registry import AgentRegistry
from src.core.settings import settings
from src.llm.gateway import llm_gateway
from src.llm.router import model_router
from src.memory.runtime import memory_store
from src.sessions.conversation_service import ConversationService
from src.sessions.runtime import (
    conversation_repository,
    session_repository,
)
from src.tools.llm_adapter import LLMToolAdapter
from src.tools.runtime import (
    tool_registry,
    tool_service,
)

conversation_service = ConversationService(
    memory_store=memory_store,
    conversation_repository=conversation_repository,
    session_repository=session_repository,
    max_messages=settings.MEMORY_MAX_MESSAGES,
)

assistant_agent = LLMAgent(
    name="assistant",
    gateway=llm_gateway,
    router=model_router,
    profile="free",
    conversation_service=conversation_service,
)

assistant_graph_agent = LangGraphToolAgent(
    name="assistant",
    agent=assistant_agent,
    tool_service=tool_service,
    tool_adapter=LLMToolAdapter(
        tool_registry
    ),
    max_tool_rounds=3,
)

agent_registry = AgentRegistry()

agent_registry.register(
    EchoAgent()
)

agent_registry.register(
    assistant_graph_agent
)
