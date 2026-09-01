import tomllib
from collections.abc import Mapping
from pathlib import Path


class ModelRoutingError(ValueError):
    pass


class ModelRouter:
    def __init__(self, routes: Mapping[str, str]):
        if not routes:
            raise ModelRoutingError("Model routing configuration is empty.")

        normalized_routes: dict[str, str] = {}

        for profile, model in routes.items():
            if not isinstance(profile, str) or not profile.strip():
                raise ModelRoutingError("Model profile names must be non-empty strings.")

            if not isinstance(model, str) or not model.strip():
                raise ModelRoutingError(
                    f"Model name for profile '{profile}' must be a non-empty string."
                )

            normalized_routes[profile.strip()] = model.strip()

        self._routes = normalized_routes

    @classmethod
    def from_toml(cls, path: str | Path) -> "ModelRouter":
        config_path = Path(path)

        try:
            with config_path.open("rb") as file:
                config = tomllib.load(file)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ModelRoutingError(
                f"Unable to load model routing config: {config_path}"
            ) from exc

        routes = config.get("routes")

        if not isinstance(routes, dict):
            raise ModelRoutingError(
                "Model routing config must contain a [routes] table."
            )

        return cls(routes)

    def select(self, profile: str = "free") -> str:
        try:
            return self._routes[profile]
        except KeyError as exc:
            raise ModelRoutingError(
                f"Unknown model profile: {profile}"
            ) from exc

    def profiles(self) -> dict[str, str]:
        return dict(self._routes)


ROUTING_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "llm_routes.toml"
)

model_router = ModelRouter.from_toml(ROUTING_CONFIG_PATH)
