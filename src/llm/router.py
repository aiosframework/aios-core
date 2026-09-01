import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


class ModelRoutingError(ValueError):
    pass


@dataclass(frozen=True)
class ModelRoute:
    model: str
    description: str


class ModelRouter:
    def __init__(self, routes: Mapping[str, Mapping[str, str]]):
        if not routes:
            raise ModelRoutingError("Model routing configuration is empty.")

        normalized_routes: dict[str, ModelRoute] = {}

        for profile, route in routes.items():
            if not isinstance(profile, str) or not profile.strip():
                raise ModelRoutingError(
                    "Model profile names must be non-empty strings."
                )

            if not isinstance(route, Mapping):
                raise ModelRoutingError(
                    f"Route '{profile}' must be a table."
                )

            model = route.get("model")
            description = route.get("description", "")

            if not isinstance(model, str) or not model.strip():
                raise ModelRoutingError(
                    f"Model name for profile '{profile}' must be a non-empty string."
                )

            if not isinstance(description, str):
                raise ModelRoutingError(
                    f"Description for profile '{profile}' must be a string."
                )

            normalized_routes[profile.strip()] = ModelRoute(
                model=model.strip(),
                description=description.strip(),
            )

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
            return self._routes[profile].model
        except KeyError as exc:
            raise ModelRoutingError(
                f"Unknown model profile: {profile}"
            ) from exc

    def profiles(self) -> dict[str, str]:
        return {
            profile: route.model
            for profile, route in self._routes.items()
        }

    def profile_details(self) -> dict[str, dict[str, str]]:
        return {
            profile: {
                "model": route.model,
                "description": route.description,
            }
            for profile, route in self._routes.items()
        }


ROUTING_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "llm_routes.toml"
)

model_router = ModelRouter.from_toml(ROUTING_CONFIG_PATH)
