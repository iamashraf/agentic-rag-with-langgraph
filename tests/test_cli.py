"""cli.main end to end in a child process: only the chat model, embeddings and Tavily are faked.

The child runs in tmp_path with its own environment, so no .env file or shell setting leaks in.
Run as a script, this file is that child.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

CORPUS = Path(__file__).parent.parent / "corpus"


def log(event: str) -> None:
    with open("calls.log", "a") as file:
        file.write(event + "\n")


class FakeModel(BaseChatModel):
    model_name: str = "fake"

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.bind(tool_names=names, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, tool_names=(), **kwargs):
        log("model")
        name, args = "", {}
        if "ping" in tool_names:
            name = "ping"
        elif "CompanyProfile" in tool_names:
            name = "CompanyProfile"
            args = {"is_real": True, "canonical_name": "Amazon", "sector": "Technology",
                    "competitors": ["Google", "Microsoft", "Apple"]}  # fmt: skip
        elif "Grade" in tool_names:
            log("grade")
            time.sleep(float(os.environ.get("GRADE_SECONDS", 0)))
            name, args = "Grade", {"sufficient": False, "missing": ["tactics"]}
        calls = [{"name": name, "args": args, "id": "1"}] if name else []
        return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=calls))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        quote = re.search(r"\[1\] [^\n]*\n\n(.{30,200}?\.)", messages[-1].content)[1]
        line = json.dumps({"section": "summary", "cite": 1, "quote": quote}) + "\n"
        yield ChatGenerationChunk(message=AIMessageChunk(content=line))
        if os.environ.get("FAIL_REPORT"):
            raise TimeoutError("report stream")


class FakeTavily:
    def __init__(self, api_key, session):
        pass

    def search(self, query, max_results=5, timeout=20):
        log("search")
        text = "Google, Microsoft and Apple compete with Amazon."
        return {
            "results": [
                {"title": "t", "url": f"https://site{i}.test/a", "content": text} for i in (1, 2)
            ]
        }


def start(tmp_path, company="Amazon", **env):
    base = {
        "PATH": os.environ["PATH"],
        "OPENAI_API_KEY": "k",
        "TAVILY_API_KEY": "k",
        "CORPUS_DIR": str(CORPUS),
        "CHROMA_DIR": str(tmp_path / "chroma"),
    }
    return subprocess.Popen(
        [sys.executable, __file__, company],
        cwd=tmp_path,
        env=base | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(process, timeout=60):
    """A deadlock fails the test instead of hanging it."""
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        pytest.fail("the command did not finish")
    return process.returncode, out, err


@pytest.mark.parametrize("parallel", ["1", "4"])
def test_ask_writes_a_report(tmp_path, parallel):
    code, out, err = finish(start(tmp_path, MAX_PARALLEL_RESEARCH=parallel))
    assert code == 0, err
    stages = re.findall(r"^\[(\w+)\]", err, re.M)
    assert stages[:4] == ["ingest", "check", "profile", "profile"]
    assert stages[4] == "research" and stages.count("research") == 5
    for part in ('- "', "## Comparison", "## Data sources", "## Sources"):
        assert part in out


def test_report_model_failure_keeps_the_report_and_exits_non_zero(tmp_path):
    code, out, err = finish(start(tmp_path, FAIL_REPORT="1"))
    assert code == 1, err
    assert '- "' in out  # the claim verified before the failure
    assert "## Comparison" in out and "## Sources" in out
    assert "- report model failed (TimeoutError)" in out.split("## Data sources")[1]


@pytest.mark.parametrize("name", [" ", "x" * 101])
def test_bad_company_name_is_rejected_before_any_work(tmp_path, name):
    code, _, err = finish(start(tmp_path, company=name))
    assert code == 1 and "Company name must be" in err
    assert "[ingest]" not in err and not (tmp_path / "calls.log").exists()


@pytest.mark.parametrize("parallel", ["1", "4"])
def test_ctrl_c_exits_at_once_and_makes_no_more_calls(tmp_path, parallel):
    process = start(tmp_path, GRADE_SECONDS="30", MAX_PARALLEL_RESEARCH=parallel)
    calls = tmp_path / "calls.log"
    deadline = time.monotonic() + 30
    while not (calls.exists() and calls.read_text().count("grade\n") >= int(parallel)):
        assert process.poll() is None and time.monotonic() < deadline, "research did not start"
        time.sleep(0.05)
    before = calls.read_text()
    process.send_signal(signal.SIGINT)
    code, _, err = finish(process, timeout=2)
    assert code == 130, err
    assert calls.read_text() == before


if __name__ == "__main__":
    from agentic_rag import cli

    cli.get_chat_model = lambda settings: FakeModel()
    cli.get_embeddings = lambda settings: DeterministicFakeEmbedding(size=16)
    cli.TavilyClient = FakeTavily
    cli.main(["ask", sys.argv[1]])
