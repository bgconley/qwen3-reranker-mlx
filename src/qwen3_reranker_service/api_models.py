"""Pydantic models for API request/response contracts.

These models define the stable API contract that is compatible
with wekadocs-matrix's local_bge_service reranker provider.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RerankRequest(BaseModel):
    """Request body for POST /v1/rerank.

    Compatible with wekadocs-matrix local_bge_service provider.
    """

    model_config = ConfigDict(extra="allow")  # Accept unknown fields gracefully

    query: str = Field(..., description="The query to rank documents against")
    documents: list[str] = Field(..., description="List of documents to rank")
    model: str = Field(
        default="",
        description="Model identifier (accepted but ignored; uses loaded model)",
    )

    # Optional request-time overrides
    instruction: str | None = Field(
        default=None,
        description="Custom instruction for ranking (overrides profile default)",
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        description="Return only top N results (default: return all)",
    )
    return_documents: bool = Field(
        default=False,
        description="Include document text in results",
    )
    max_length: int | None = Field(
        default=None,
        ge=128,
        le=32768,
        description="Override max sequence length (within profile limits)",
    )


class RerankResult(BaseModel):
    """A single rerank result."""

    index: int = Field(..., description="Index into the original documents list")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score (0-1)")
    document: str | None = Field(
        default=None,
        description="Document text (only if return_documents=True)",
    )


class RerankResponseMeta(BaseModel):
    """Metadata about the rerank operation."""

    max_length: int = Field(..., description="Max sequence length used")
    batch_size: int = Field(..., description="Batch size used")
    scoring: str = Field(
        default="p_yes_softmax(no,yes)",
        description="Scoring method description",
    )
    truncated_docs: int = Field(
        default=0,
        description="Number of documents that were truncated",
    )
    elapsed_ms: float = Field(..., description="Total processing time in milliseconds")


class RerankResponse(BaseModel):
    """Response body for POST /v1/rerank.

    Compatible with wekadocs-matrix local_bge_service provider.
    The 'results' field is the primary contract; other fields are informational.
    """

    results: list[RerankResult] = Field(
        ..., description="Ranked results sorted by score descending"
    )
    model: str = Field(..., description="Model identifier used for ranking")
    meta: RerankResponseMeta | None = Field(
        default=None,
        description="Optional metadata about the operation",
    )


class HealthResponse(BaseModel):
    """Response for GET /health (wekadocs-compatible)."""

    status: str = Field(..., description="Health status: ok, loading, error")


class HealthzResponse(BaseModel):
    """Response for GET /healthz (detailed health check)."""

    status: str = Field(..., description="Health status: ok, loading, error")
    model_id: str = Field(..., description="Loaded model identifier")
    profile: str = Field(..., description="Active profile name")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    warmup_complete: bool = Field(..., description="Whether warmup is complete")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
    version: str = Field(..., description="Service version")


class ReadyResponse(BaseModel):
    """Response for GET /ready."""

    ready: bool = Field(..., description="Whether service is ready to accept requests")
    message: str = Field(default="", description="Status message")


class ConfigResponse(BaseModel):
    """Response for GET /v1/config."""

    profile_name: str = Field(..., description="Active profile name")
    model_id: str = Field(..., description="Model identifier")
    max_length: int = Field(..., description="Effective max sequence length")
    batch_size: int = Field(..., description="Effective batch size")
    max_concurrent_forwards: int = Field(..., description="Max concurrent forwards")
    max_docs_per_request: int = Field(..., description="Max documents per request")
    max_query_chars: int = Field(..., description="Max query character length")
    max_doc_chars: int = Field(..., description="Max document character length")
    default_instruction: str = Field(..., description="Default instruction")
    scoring_method: str = Field(..., description="Scoring method")


class ErrorResponse(BaseModel):
    """Standard error response format."""

    error: str = Field(..., description="Error code")
    message: str = Field(..., description="Human-readable error message")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional error details",
    )
