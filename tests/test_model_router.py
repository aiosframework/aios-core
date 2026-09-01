import pytest

from src.llm.router import ModelRouter, ModelRoutingError


def test_free_profile():
    router = ModelRouter()

    assert router.select("free") == "aios-free"


def test_default_profile():
    router = ModelRouter()

    assert router.select("default") == "aios-default"


def test_unknown_profile():
    router = ModelRouter()

    with pytest.raises(
        ModelRoutingError,
        match="Unknown model profile",
    ):
        router.select("does-not-exist")
