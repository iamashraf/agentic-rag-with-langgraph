"""Types shared by every module."""

from datetime import date
from typing import Literal

from pydantic import BaseModel


class ToolError(Exception):
    """A tool could not produce data. The message is safe to show the model and the user."""


class Chunk(BaseModel):
    text: str
    company: str  # canonical name, e.g. "Apple"
    source: str  # file name
    title: str
    section: str
    published: date | None = None


class WebResult(BaseModel):
    title: str
    url: str
    content: str


class Evidence(BaseModel):
    """One citable piece of research."""

    origin: Literal["internal_kb", "web"]
    text: str
    citation: str  # "title, section, date" for the KB, URL for the web


class CompanyResearch(BaseModel):
    company: str
    evidence: list[Evidence] = []
    sufficient: bool = False
    missing: list[str] = []  # report fields the evidence cannot answer
    errors: list[str] = []


class CompanyProfile(BaseModel):
    is_real: bool
    canonical_name: str
    sector: str = ""
    competitors: list[str] = []
