import pytest

from src.llm.router import ModelRouter, ModelRoutingError


def test_free_profile():
    router = ModelRouter(
        {
            "free": "aios-free",
            "default": "aios-default",
        }
    )

    assert router.select("free") == "aios-free"


def test_default_profile():
    router = ModelRouter(
        {
            "free": "aios-free",
            "default": "aios-default",
        }
    )

    assert router.select("default") == "aios-default"


def test_unknown_profile():
    router = ModelRouter(
        {
            "free": "aios-free",
        }
    )

    with pytest.raises(
        ModelRoutingError,
        match="Unknown model profile",
    ):
        router.select("does-not-exist")


def test_load_routes_from_toml(tmp_path):
    config_path = tmp_path / "routes.toml"
    config_path.write_text(
        '[routes]\n'
        'free = "aios-free"\n'
        'default = "aios-default"\n'
    )

    router = ModelRouter.from_toml(config_path)

    assert router.select("free") == "aios-free"
    assert router.select("default") == "aios-default"


def test_rejects_missing_routes_table(tmp_path):
    config_path = tmp_path / "routes.toml"
    config_path.write_text(
        '[models]\n'
        'free = "aios-free"\n'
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
    router = ModelRouter(
        {
            "free": "aios-free",
            "default": "aios-default",
        }
    )

    assert router.profiles() == {
        "free": "aios-free",
        "default": "aios-default",
    }
