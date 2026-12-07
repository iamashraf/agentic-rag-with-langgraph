from types import SimpleNamespace

import pytest

from agentic_rag.config import ConfigError
from agentic_rag.llm import check_tool_calling


class Model:
    model_name = "fake"

    def __init__(self, tool_calls):
        self.reply = SimpleNamespace(tool_calls=tool_calls)

    def bind_tools(self, tools, tool_choice):
        return self

    def invoke(self, prompt):
        return self.reply


def test_model_without_tool_calls_is_refused():
    with pytest.raises(ConfigError):
        check_tool_calling(Model([]))
    check_tool_calling(Model([{"name": "ping"}]))
