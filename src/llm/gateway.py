import json
from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from src.core.settings import settings


@dataclass(frozen=True)
class LLMToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, object]


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments: Mapping[str, object]


class LLMGatewayError(RuntimeError):
    pass


class LiteLLMGateway:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
        }

    def is_ready(self) -> bool:
        try:
            response = httpx.get(
                f"{self.base_url}/v1/models",
                headers=self._headers(),
                timeout=2,
            )
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    @staticmethod
    def _tool_payload(
        tools: list[LLMToolDefinition],
    ) -> list[dict[str, object]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": dict(
                        tool.parameters
                    ),
                },
            }
            for tool in tools
        ]

    @staticmethod
    def _parse_tool_calls(
        raw_tool_calls: object,
    ) -> list[LLMToolCall]:
        if not isinstance(
            raw_tool_calls,
            list,
        ):
            raise LLMGatewayError(
                "LiteLLM returned an invalid tool call."
            )

        parsed_calls = []

        for raw_call in raw_tool_calls:
            if not isinstance(
                raw_call,
                Mapping,
            ):
                raise LLMGatewayError(
                    "LiteLLM returned an invalid tool call."
                )

            call_id = raw_call.get("id")
            function = raw_call.get("function")

            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or not isinstance(
                    function,
                    Mapping,
                )
            ):
                raise LLMGatewayError(
                    "LiteLLM returned an invalid tool call."
                )

            name = function.get("name")
            raw_arguments = function.get(
                "arguments"
            )

            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(
                    raw_arguments,
                    str,
                )
            ):
                raise LLMGatewayError(
                    "LiteLLM returned an invalid tool call."
                )

            try:
                arguments = json.loads(
                    raw_arguments
                )
            except json.JSONDecodeError as exc:
                raise LLMGatewayError(
                    "LiteLLM returned invalid tool arguments."
                ) from exc

            if not isinstance(
                arguments,
                dict,
            ):
                raise LLMGatewayError(
                    "LiteLLM returned invalid tool arguments."
                )

            parsed_calls.append(
                LLMToolCall(
                    id=call_id,
                    name=name,
                    arguments=arguments,
                )
            )

        return parsed_calls

    def chat(
        self,
        messages: list[dict[str, object]],
        model: str | None = None,
        tools: list[LLMToolDefinition] | None = None,
    ) -> dict[str, object]:
        selected_model = model or self.model

        request_payload: dict[str, object] = {
            "model": selected_model,
            "messages": messages,
            "max_tokens": 300,
            "reasoning": {
                "enabled": False,
                "exclude": True,
            },
        }

        if tools:
            request_payload["tools"] = (
                self._tool_payload(tools)
            )
            request_payload["tool_choice"] = (
                "auto"
            )

        try:
            response = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                headers={
                    **self._headers(),
                    "Content-Type": "application/json",
                },
                json=request_payload,
                timeout=60,
            )
        except httpx.RequestError as exc:
            raise LLMGatewayError(
                "LiteLLM gateway is unreachable."
            ) from exc

        if response.status_code != 200:
            try:
                payload = response.json()
                detail = payload.get(
                    "error",
                    {},
                ).get(
                    "message",
                    "Upstream model request failed.",
                )
            except ValueError:
                detail = (
                    "Upstream model request failed."
                )

            raise LLMGatewayError(
                f"LiteLLM returned HTTP "
                f"{response.status_code}: {detail}"
            )

        try:
            payload = response.json()
            message = payload[
                "choices"
            ][0]["message"]
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as exc:
            raise LLMGatewayError(
                "LiteLLM returned an unexpected response."
            ) from exc

        if not isinstance(
            message,
            Mapping,
        ):
            raise LLMGatewayError(
                "LiteLLM returned an unexpected response."
            )

        raw_tool_calls = message.get(
            "tool_calls"
        )

        if raw_tool_calls:
            tool_calls = (
                self._parse_tool_calls(
                    raw_tool_calls
                )
            )

            raw_content = message.get(
                "content"
            )

            content = None

            if isinstance(
                raw_content,
                str,
            ):
                normalized = (
                    raw_content.strip()
                )

                if normalized:
                    content = normalized

            return {
                "model": selected_model,
                "response": content,
                "tool_calls": tool_calls,
            }

        content = message.get("content")

        if not isinstance(content, str):
            raise LLMGatewayError(
                "LiteLLM returned an empty response."
            )

        content = content.strip()

        if not content:
            raise LLMGatewayError(
                "LiteLLM returned an empty response."
            )

        return {
            "model": selected_model,
            "response": content,
        }


llm_gateway = LiteLLMGateway(
    base_url=settings.LITELLM_URL,
    api_key=settings.LITELLM_MASTER_KEY,
    model=settings.LITELLM_MODEL,
)
