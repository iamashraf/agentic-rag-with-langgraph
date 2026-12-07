"""Types shared by every module."""

from datetime import date
from typing import Literal, get_args

from pydantic import BaseModel, field_validator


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


# the sector goes into web queries, so it is one of these and never free text
Sector = Literal[
    "Technology",
    "E-commerce and retail",
    "Financial services",
    "Healthcare",
    "Automotive",
    "Energy",
    "Telecommunications",
    "Media and entertainment",
    "Consumer goods",
    "Industrial and manufacturing",
    "Transport and logistics",
    "Travel and hospitality",
    "Real estate and construction",
    "Food and agriculture",
    "Professional services",
    "other",
]


class CompanyProfile(BaseModel):
    is_real: bool
    canonical_name: str  # code replaces it with the user's input
    sector: Sector = "other"
    competitors: list[str] = []

    @field_validator("sector", mode="before")
    @classmethod
    def _known_sector(cls, value: object) -> object:
        return value if value in get_args(Sector) else "other"
