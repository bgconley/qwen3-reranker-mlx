"""FastAPI application for Qwen3 Reranker Service.

Provides:
- POST /v1/rerank (wekadocs-compatible)
- GET /health (wekadocs-compatible)
- GET /healthz (detailed health)
- GET /ready (readiness probe)
- GET /v1/config (configuration introspection)
"""

import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from qwen3_reranker_service.api_models import (
    ConfigResponse,
    ErrorResponse,
    HealthResponse,
    HealthzResponse,
    ReadyResponse,
    RerankRequest,
    RerankResponse,
    RerankResponseMeta,
    RerankResult,
)
from qwen3_reranker_service.batching import init_concurrency_guard, rerank_documents
from qwen3_reranker_service.config import AppConfig, get_config
from qwen3_reranker_service.errors import (
    DocumentTooLongError,
    EmptyDocumentsError,
    EmptyQueryError,
    ModelAliasNotAllowedError,
    QueryTooLongError,
    RerankerError,
    TooManyDocumentsError,
)
from qwen3_reranker_service.logging import (
    bind_correlation_id,
    clear_contextvars,
    configure_logging,
    get_logger,
    log_rerank_complete,
    log_rerank_error,
    log_rerank_request,
    log_request_complete,
    log_request_start,
)
from qwen3_reranker_service.mlx_backend import (
    get_loaded_model,
    get_model_info,
    is_model_loaded,
    is_warmup_complete,
    load_model,
)
from qwen3_reranker_service.version import __version__
from qwen3_reranker_service.warmup import run_warmup

logger = get_logger("api")

# Global state
_config: AppConfig | None = None
_start_time: float = 0.0


def get_app_config() -> AppConfig:
    """Get the application configuration."""
    global _config
    if _config is None:
        _config = get_config()
    return _config


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    global _config, _start_time

    # Startup
    _start_time = time.time()

    # Load configuration
    config = get_app_config()

    # Configure logging
    configure_logging(
        log_level=config.settings.log_level,
        log_format=config.settings.log_format,
    )

    logger.info(
        event="startup",
        version=__version__,
        profile=config.profile_name,
        model_id=config.model_id,
    )

    # Initialize concurrency guard
    init_concurrency_guard(config.max_concurrent_forwards)

    # Load model
    try:
        load_model(config)
    except Exception as e:
        logger.error(event="startup_model_load_failed", error=str(e))
        raise

    # Run warmup
    try:
        warmup_ms = run_warmup()
        logger.info(event="startup_warmup_complete", warmup_ms=warmup_ms)
    except Exception as e:
        logger.error(event="startup_warmup_failed", error=str(e))
        raise

    logger.info(event="startup_complete")

    yield

    # Shutdown
    logger.info(event="shutdown")


# Create FastAPI app
app = FastAPI(
    title="Qwen3 Reranker Service",
    description="MLX-native Qwen3-Reranker-4B HTTP service for macOS Apple Silicon",
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def request_middleware(request: Request, call_next) -> Response:
    """Middleware for request logging and correlation ID handling."""
    config = get_app_config()

    # Get or generate correlation ID
    correlation_id = request.headers.get(config.settings.correlation_header)
    if not correlation_id:
        correlation_id = str(uuid.uuid4())

    # Persist correlation id on request state for downstream handlers
    request.state.correlation_id = correlation_id

    # Bind to logging context
    bind_correlation_id(correlation_id)

    # Log request start
    log_request_start(
        method=request.method,
        path=request.url.path,
        correlation_id=correlation_id,
    )

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        # Add correlation ID to response
        response.headers[config.settings.correlation_header] = correlation_id

        # Log request completion
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        log_request_complete(
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=elapsed_ms,
            correlation_id=correlation_id,
        )

        return response

    finally:
        clear_contextvars()


@app.exception_handler(RerankerError)
async def reranker_error_handler(request: Request, exc: RerankerError) -> JSONResponse:
    """Handle RerankerError exceptions."""
    config = get_app_config()
    correlation_id = getattr(request.state, "correlation_id", None) or request.headers.get(
        config.settings.correlation_header, "unknown"
    )

    log_rerank_error(
        error=exc.message,
        error_code=exc.error_code,
        correlation_id=correlation_id,
        details=exc.details,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_dict(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="HTTP_ERROR",
            message=str(exc.detail),
            details={},
        ).model_dump(),
    )


def validate_rerank_request(request: RerankRequest, config: AppConfig) -> None:
    """Validate a rerank request against configuration limits.

    Raises:
        ValidationError subclasses for invalid requests
    """
    limits = config.profile.limits

    # Check empty query
    if not request.query or not request.query.strip():
        raise EmptyQueryError("Query cannot be empty")

    # Check empty documents
    if not request.documents:
        raise EmptyDocumentsError("Documents list cannot be empty")

    # Check document count
    if len(request.documents) > limits.max_docs_per_request:
        raise TooManyDocumentsError(
            f"Too many documents: {len(request.documents)} > {limits.max_docs_per_request}",
            {"count": len(request.documents), "max": limits.max_docs_per_request},
        )

    # Optional model alias allowlist enforcement (only when configured)
    allowed_aliases = config.settings.get_model_aliases()
    if allowed_aliases is not None and request.model and request.model not in allowed_aliases:
        raise ModelAliasNotAllowedError(
            f"Model alias not allowed: {request.model}",
            {"model": request.model, "allowed": sorted(allowed_aliases)},
        )

    # Check query length
    if len(request.query) > limits.max_query_chars:
        raise QueryTooLongError(
            f"Query too long: {len(request.query)} > {limits.max_query_chars} chars",
            {"length": len(request.query), "max": limits.max_query_chars},
        )

    # Check document lengths
    for i, doc in enumerate(request.documents):
        if len(doc) > limits.max_doc_chars:
            raise DocumentTooLongError(
                f"Document {i} too long: {len(doc)} > {limits.max_doc_chars} chars",
                {"index": i, "length": len(doc), "max": limits.max_doc_chars},
            )


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(
    request: RerankRequest,
    http_request: Request,
    x_correlation_id: str | None = Header(None, alias="X-Correlation-Id"),
) -> RerankResponse:
    """Rerank documents for a query.

    This endpoint is compatible with wekadocs-matrix local_bge_service provider.
    """
    config = get_app_config()
    correlation_id = (
        getattr(http_request.state, "correlation_id", None)
        or x_correlation_id
        or str(uuid.uuid4())
    )

    # Validate request
    validate_rerank_request(request, config)

    # Determine effective max_length
    effective_max_length = config.max_length
    if request.max_length is not None:
        # Apply request override within limits
        effective_max_length = min(
            request.max_length,
            config.profile.limits.max_length_hard_cap,
        )

    # Log rerank request
    log_rerank_request(
        doc_count=len(request.documents),
        query_chars=len(request.query),
        max_length=effective_max_length,
        batch_size=config.batch_size,
        correlation_id=correlation_id,
    )

    # Get model and components
    model, tokenizer, prompt_formatter = get_loaded_model()

    # Apply max_length override without mutating global tokenizer state
    request_tokenizer = tokenizer
    if tokenizer.max_length != effective_max_length:
        request_tokenizer = tokenizer.clone_with_max_length(effective_max_length)

    # Run reranking
    ranked_results, stats = await rerank_documents(
        model=model,
        tokenizer=request_tokenizer,
        prompt_formatter=prompt_formatter,
        query=request.query,
        documents=request.documents,
        batch_size=config.batch_size,
        instruction=request.instruction,
        top_n=request.top_n,
        forward_timeout=config.settings.request_timeout,
    )

    # Log completion
    log_rerank_complete(
        doc_count=stats.doc_count,
        batches_processed=stats.batches_processed,
        elapsed_ms=stats.elapsed_ms,
        truncated_docs=stats.truncated_docs,
        correlation_id=correlation_id,
    )

    # Build results
    results = []
    for idx, score in ranked_results:
        result = RerankResult(
            index=idx,
            score=score,
            document=request.documents[idx] if request.return_documents else None,
        )
        results.append(result)

    # Build response
    response = RerankResponse(
        results=results,
        model=config.model_id,
        meta=RerankResponseMeta(
            max_length=effective_max_length,
            batch_size=config.batch_size,
            scoring="p_yes_softmax(no,yes)",
            truncated_docs=stats.truncated_docs,
            elapsed_ms=round(stats.elapsed_ms, 2),
        ),
    )

    return response


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Basic health check (wekadocs-compatible).

    Returns 200 if the service is running and model is loaded.
    """
    if is_model_loaded():
        return HealthResponse(status="ok")
    else:
        return HealthResponse(status="loading")


@app.get("/healthz", response_model=HealthzResponse)
async def healthz() -> HealthzResponse:
    """Detailed health check with diagnostics."""
    config = get_app_config()
    model_info = get_model_info()

    status = "ok"
    if not model_info["loaded"]:
        status = "loading" if model_info["error"] is None else "error"
    elif not model_info["warmup_complete"]:
        status = "warming_up"

    uptime = time.time() - _start_time

    return HealthzResponse(
        status=status,
        model_id=model_info["model_id"] or config.model_id,
        profile=config.profile_name,
        model_loaded=model_info["loaded"],
        warmup_complete=model_info["warmup_complete"],
        uptime_seconds=round(uptime, 2),
        version=__version__,
    )


@app.get("/ready", response_model=ReadyResponse)
async def ready() -> ReadyResponse:
    """Readiness probe.

    Returns 200 only when model is loaded AND warmup is complete.
    """
    model_loaded = is_model_loaded()
    warmup_complete = is_warmup_complete()

    if model_loaded and warmup_complete:
        return ReadyResponse(ready=True, message="Service is ready")

    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not warmup_complete:
        raise HTTPException(status_code=503, detail="Warmup not complete")

    # Should not reach here
    raise HTTPException(status_code=503, detail="Service not ready")


@app.get("/v1/config", response_model=ConfigResponse)
async def get_service_config() -> ConfigResponse:
    """Get current service configuration."""
    config = get_app_config()

    return ConfigResponse(
        profile_name=config.profile_name,
        model_id=config.model_id,
        max_length=config.max_length,
        batch_size=config.batch_size,
        max_concurrent_forwards=config.max_concurrent_forwards,
        max_docs_per_request=config.profile.limits.max_docs_per_request,
        max_query_chars=config.profile.limits.max_query_chars,
        max_doc_chars=config.profile.limits.max_doc_chars,
        default_instruction=config.profile.defaults.instruction,
        scoring_method=config.profile.scoring.method,
    )


def main() -> None:
    """Entry point for the service."""
    config = get_config()

    uvicorn.run(
        "qwen3_reranker_service.api:app",
        host=config.settings.host,
        port=config.settings.port,
        workers=1,  # Always single worker for MLX
        reload=False,
        log_level=config.settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
