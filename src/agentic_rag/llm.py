"""OpenAI model factories."""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from pydantic import BaseModel

from agentic_rag.config import ConfigError, Settings

MAX_RETRIES = 2


def get_chat_model(settings: Settings) -> ChatOpenAI:
    # A runaway reply would fill the context for many minutes. Other OpenAI-compatible servers
    # (Ollama) ignore the field ChatOpenAI sends for max_tokens, so set theirs directly.
    cap = settings.model_max_tokens
    limit = {"extra_body": {"max_tokens": cap}} if settings.openai_base_url else {"max_tokens": cap}
    return ChatOpenAI(
        **limit,
        reasoning_effort=settings.reasoning_effort,
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
        timeout=settings.model_timeout_seconds,
        max_retries=MAX_RETRIES,
    )


def check_tool_calling(model) -> None:
    """The research agent needs tool calls; fail at startup instead of degrading silently."""

    class ping(BaseModel):
        """Reply by calling this."""

    if not model.bind_tools([ping], tool_choice="any").invoke("Call ping.").tool_calls:
        raise ConfigError(f"Model {model.model_name!r} cannot call tools. Set CHAT_MODEL.")


def get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=settings.model_timeout_seconds,
        max_retries=MAX_RETRIES,
        # other OpenAI-compatible servers (Ollama) take text, not OpenAI token ids
        check_embedding_ctx_length=settings.openai_base_url is None,
    )
