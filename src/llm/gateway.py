import httpx

from src.core.settings import settings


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

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> dict[str, str]:
        selected_model = model or self.model

        try:
            response = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                headers={
                    **self._headers(),
                    "Content-Type": "application/json",
                },
                json={
                    "model": selected_model,
                    "messages": messages,
                    "max_tokens": 300,
                    "reasoning": {
                        "enabled": False,
                        "exclude": True,
                    },
                },
                timeout=60,
            )
        except httpx.RequestError as exc:
            raise LLMGatewayError(
                "LiteLLM gateway is unreachable."
            ) from exc

        if response.status_code != 200:
            try:
                payload = response.json()
                detail = payload.get("error", {}).get(
                    "message",
                    "Upstream model request failed.",
                )
            except ValueError:
                detail = "Upstream model request failed."

            raise LLMGatewayError(
                f"LiteLLM returned HTTP {response.status_code}: {detail}"
            )

        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMGatewayError(
                "LiteLLM returned an unexpected response."
            ) from exc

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
