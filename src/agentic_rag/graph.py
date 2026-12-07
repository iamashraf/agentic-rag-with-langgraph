"""profile -> one research agent per company, in parallel -> report."""

from collections.abc import Callable
from threading import BoundedSemaphore

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentic_rag.agent.research import research_company
from agentic_rag.contracts import Chunk, ToolError, WebResult
from agentic_rag.nodes.company import profile_company
from agentic_rag.nodes.report import write_report
from agentic_rag.state import AgentState


def build_graph(
    model,
    kb_search: Callable[[str, str], list[Chunk]],
    web_search: Callable[[str], list[WebResult]],
    max_tool_calls: int = 5,
    max_parallel: int = 4,
):
    # Not LangGraph's max_concurrency: at 1, stream() takes the only worker and no node runs.
    slots = BoundedSemaphore(max_parallel)

    def in_kb(company: str) -> bool:
        try:
            return bool(kb_search(company, company))
        except ToolError:
            return False

    def profile(state: AgentState):
        return {"profile": profile_company(model, web_search, state["company_name"], in_kb)}

    def fan_out(state: AgentState):
        found = state["profile"]
        if not found.is_real:
            return "reject"
        return [
            Send("research", {"company": company, "sector": found.sector})
            for company in [found.canonical_name, *found.competitors]
        ]

    def research(task: dict):
        with slots:  # waiting here, not at the model, so requests do not time out in its queue
            result = research_company(
                model, task["company"], task["sector"], kb_search, web_search, max_tool_calls
            )
        return {"research": {task["company"]: result}}

    def reject(state: AgentState):
        return {
            "final_report": f"Could not confirm '{state['company_name']}' is a real company."
        }

    def report(state: AgentState):
        writer = get_stream_writer()
        errors: list[str] = []
        text = write_report(
            model, state["profile"], state["research"], writer=writer, errors=errors
        )
        return {"final_report": text, "report_errors": errors}

    graph = StateGraph(AgentState)
    graph.add_node("profile", profile)
    graph.add_node("research", research)
    graph.add_node("reject", reject)
    graph.add_node("report", report)
    graph.add_edge(START, "profile")
    graph.add_conditional_edges("profile", fan_out, ["research", "reject"])
    graph.add_edge("research", "report")
    graph.add_edge("reject", END)
    graph.add_edge("report", END)
    return graph.compile()
