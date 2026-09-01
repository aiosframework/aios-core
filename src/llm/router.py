class ModelRoutingError(ValueError):
    pass


class ModelRouter:
    def __init__(self):
        self._routes = {
            "free": "aios-free",
            "default": "aios-default",
        }

    def select(self, profile: str = "free") -> str:
        try:
            return self._routes[profile]
        except KeyError as exc:
            raise ModelRoutingError(
                f"Unknown model profile: {profile}"
            ) from exc


model_router = ModelRouter()
