import threading
import time

import pytest

from agentic_rag import graph as graph_module
from agentic_rag.cli import run_ask
from agentic_rag.contracts import CompanyProfile, CompanyResearch


def _app(monkeypatch, profile):
    monkeypatch.setattr(graph_module, "profile_company", lambda *a: profile)
    monkeypatch.setattr(
        graph_module, "research_company", lambda model, company, *a: CompanyResearch(company=company)
    )

    def report(model, found, research, writer, errors):
        writer("report:" + ",".join(sorted(research)))
        return "done"

    monkeypatch.setattr(graph_module, "write_report", report)
    return graph_module.build_graph(None, None, None)


def test_every_company_is_researched_before_the_report(monkeypatch, capsys):
    profile = CompanyProfile(is_real=True, canonical_name="A", competitors=["B", "C"])
    run_ask(_app(monkeypatch, profile), "a")
    assert capsys.readouterr().out == "report:A,B,C\n"


def test_fake_company_skips_research(monkeypatch, capsys):
    profile = CompanyProfile(is_real=False, canonical_name="Zzq")
    run_ask(_app(monkeypatch, profile), "Zzq")
    assert "Could not confirm" in capsys.readouterr().out


@pytest.mark.parametrize("limit", [1, 3])
def test_parallel_research_is_limited(monkeypatch, limit):
    running, peak, lock = [0], [0], threading.Lock()

    def slow(model, company, *args):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return CompanyResearch(company=company)

    profile = CompanyProfile(is_real=True, canonical_name="A", competitors=["B", "C"])
    _app(monkeypatch, profile)  # installs the fakes
    monkeypatch.setattr(graph_module, "research_company", slow)
    app = graph_module.build_graph(None, None, None, max_parallel=limit)
    # stream like the CLI does, on a daemon thread so a deadlock fails instead of hanging
    run = threading.Thread(target=run_ask, args=(app, "a"), daemon=True)
    run.start()
    run.join(timeout=10)
    assert not run.is_alive(), "graph deadlocked"
    assert peak[0] == limit
