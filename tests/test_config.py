import pytest

from agentic_rag.config import ConfigError, load_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no real .env
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "TAVILY_API_KEY", "MAX_TOOL_CALLS"):
        monkeypatch.delenv(name, raising=False)


def test_loads_env_file_and_blank_base_url_is_none(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=a\nOPENAI_BASE_URL=\nTAVILY_API_KEY=b\n")
    settings = load_settings()
    assert settings.openai_api_key.get_secret_value() == "a"
    assert settings.openai_base_url is None
    assert settings.max_tool_calls == 5


def test_names_every_missing_or_blank_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "   ")
    with pytest.raises(ConfigError) as info:
        load_settings()
    assert "missing OPENAI_API_KEY" in str(info.value)
    assert "missing TAVILY_API_KEY" in str(info.value)


def test_error_never_shows_values(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("MAX_TOOL_CALLS", "bad-value")
    with pytest.raises(ConfigError) as info:
        load_settings()
    assert "invalid MAX_TOOL_CALLS" in str(info.value)
    assert "sk-secret" not in str(info.value)
    assert "bad-value" not in str(info.value)
    assert info.value.__suppress_context__
