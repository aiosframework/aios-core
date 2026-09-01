import pytest

from src.llm.router import ModelRouter, ModelRoutingError


def build_router():
    return ModelRouter(
        {
            "free": {
                "model": "aios-free",
                "description": "Free routing",
            },
            "default": {
                "model": "aios-default",
                "description": "Default routing",
            },
        }
    )


def test_free_profile():
    assert build_router().select("free") == "aios-free"


def test_default_profile():
    assert build_router().select("default") == "aios-default"


def test_unknown_profile():
    with pytest.raises(
        ModelRoutingError,
        match="Unknown model profile",
    ):
        build_router().select("does-not-exist")


def test_load_routes_from_toml(tmp_path):
    config_path = tmp_path / "routes.toml"
    config_path.write_text(
        '[routes.free]\n'
        'model = "aios-free"\n'
        'description = "Free routing"\n'
    )

    router = ModelRouter.from_toml(config_path)

    assert router.select("free") == "aios-free"


def test_rejects_missing_routes_table(tmp_path):
    config_path = tmp_path / "routes.toml"
    config_path.write_text(
        '[models.free]\n'
        'model = "aios-free"\n'
    )

    with pytest.raises(
        ModelRoutingError,
        match=r"\[routes\]",
    ):
        ModelRouter.from_toml(config_path)


def test_rejects_empty_routes():
    with pytest.raises(
        ModelRoutingError,
        match="configuration is empty",
    ):
        ModelRouter({})


def test_profiles():
    assert build_router().profiles() == {
        "free": "aios-free",
        "default": "aios-default",
    }


def test_profile_details():
    assert build_router().profile_details() == {
        "free": {
            "model": "aios-free",
            "description": "Free routing",
        },
        "default": {
            "model": "aios-default",
            "description": "Default routing",
        },
    }
