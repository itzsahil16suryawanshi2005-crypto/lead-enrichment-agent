"""Pydantic schemas for structured lead enrichment output."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Leader(BaseModel):
    """A leadership team member found on the company's website."""

    name: str
    role: str | None = None
    linkedin_url: str | None = None


class ExtractedLeadData(BaseModel):
    """Structured fields extracted by the LLM from cleaned website markdown."""

    company_overview: str | None = Field(
        default=None,
        description="Exactly 2 concise sentences summarizing what the company does.",
    )
    target_audience: str | None = Field(
        default=None,
        description="The primary customers, developers, or businesses the company serves.",
    )
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """LLM token counts and estimated USD cost for a single domain."""

    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LeadEnrichmentResult(BaseModel):
    """Final enrichment record for a single company domain."""

    domain: str
    company_overview: str | None = None
    target_audience: str | None = None
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    confidence_score: float = 0.0
    pages_fetched: int = 0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None
