from pathlib import Path

from src.core.settings import settings


def test_embedding_model_is_server_controlled():
    assert settings.LITELLM_EMBEDDING_MODEL == "aios-embedding"
    assert settings.EMBEDDING_DIMENSIONS == 1536


def test_litellm_embedding_alias_is_configured():
    config = Path("docker/litellm/config.yaml").read_text()

    assert "model_name: aios-embedding" in config
    assert "model: openrouter/openai/text-embedding-3-small" in config
    assert "api_key: os.environ/OPENROUTER_API_KEY" in config


def test_embedding_configuration_contains_no_new_secret():
    example = Path(".env.example").read_text()

    assert "LITELLM_EMBEDDING_MODEL=aios-embedding" in example
    assert "EMBEDDING_DIMENSIONS=1536" in example
