"""The data every graph node reads from and writes to."""

from typing import Annotated, TypedDict

from agentic_rag.contracts import CompanyProfile, CompanyResearch


class AgentState(TypedDict, total=False):
    company_name: str
    profile: CompanyProfile
    # `|` merges the results of research nodes that run in parallel
    research: Annotated[dict[str, CompanyResearch], lambda a, b: a | b]
    final_report: str
    report_errors: list[str]  # set if the report model failed
