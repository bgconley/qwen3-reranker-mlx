"""Structured logging setup for Qwen3 Reranker Service.

Uses structlog for JSON-formatted logs compatible with
wekadocs-matrix observability patterns.
"""

import logging
import sys
from typing import Any

import structlog
from structlog.types import Processor


def add_service_context(
    logger: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Add service-specific context to all log entries."""
    event_dict["service"] = "qwen3-reranker"
    return event_dict


def configure_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """Configure structured logging for the service.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Output format ("json" for production, "console" for development)
    """
    # Shared processors for both formats
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        add_service_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if log_format == "json":
        # Production: JSON output
        processors: list[Processor] = [
            *shared_processors,
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Development: colored console output
        processors = [
            *shared_processors,
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Also configure standard library logging to use structlog
    # This captures logs from uvicorn, fastapi, etc.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper()),
    )

    # Quiet down noisy loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a structured logger instance.

    Args:
        name: Optional logger name for categorization

    Returns:
        A bound structlog logger
    """
    logger = structlog.get_logger()
    if name:
        logger = logger.bind(logger_name=name)
    return logger


def bind_correlation_id(correlation_id: str) -> None:
    """Bind a correlation ID to the current context.

    This ID will be included in all subsequent log entries
    within the same async context.
    """
    structlog.contextvars.bind_contextvars(correlation_id=correlation_id)


def clear_contextvars() -> None:
    """Clear all context variables (call at end of request)."""
    structlog.contextvars.clear_contextvars()


def log_request_start(
    method: str,
    path: str,
    correlation_id: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Log the start of an HTTP request."""
    logger = get_logger("request")
    log_data = {
        "event": "request_start",
        "method": method,
        "path": path,
        "correlation_id": correlation_id,
    }
    if extra:
        log_data.update(extra)
    logger.info(**log_data)


def log_request_complete(
    method: str,
    path: str,
    status_code: int,
    elapsed_ms: float,
    correlation_id: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Log the completion of an HTTP request."""
    logger = get_logger("request")
    log_data = {
        "event": "request_complete",
        "method": method,
        "path": path,
        "status_code": status_code,
        "elapsed_ms": round(elapsed_ms, 2),
        "correlation_id": correlation_id,
    }
    if extra:
        log_data.update(extra)
    logger.info(**log_data)


def log_rerank_request(
    doc_count: int,
    query_chars: int,
    max_length: int,
    batch_size: int,
    correlation_id: str,
) -> None:
    """Log the start of a rerank operation."""
    logger = get_logger("rerank")
    logger.info(
        event="rerank_request",
        doc_count=doc_count,
        query_chars=query_chars,
        max_length=max_length,
        batch_size=batch_size,
        correlation_id=correlation_id,
    )


def log_rerank_complete(
    doc_count: int,
    batches_processed: int,
    elapsed_ms: float,
    truncated_docs: int,
    correlation_id: str,
) -> None:
    """Log completion of a rerank operation."""
    logger = get_logger("rerank")
    logger.info(
        event="rerank_complete",
        doc_count=doc_count,
        batches_processed=batches_processed,
        elapsed_ms=round(elapsed_ms, 2),
        truncated_docs=truncated_docs,
        correlation_id=correlation_id,
    )


def log_rerank_error(
    error: str,
    error_code: str,
    correlation_id: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Log a rerank operation error."""
    logger = get_logger("rerank")
    log_data = {
        "event": "rerank_error",
        "error": error,
        "error_code": error_code,
        "correlation_id": correlation_id,
    }
    if details:
        log_data["details"] = details
    logger.error(**log_data)


def log_model_load_start(model_id: str, profile: str) -> None:
    """Log start of model loading."""
    logger = get_logger("model")
    logger.info(
        event="model_load_start",
        model_id=model_id,
        profile=profile,
    )


def log_model_load_complete(model_id: str, elapsed_ms: float) -> None:
    """Log completion of model loading."""
    logger = get_logger("model")
    logger.info(
        event="model_load_complete",
        model_id=model_id,
        elapsed_ms=round(elapsed_ms, 2),
    )


def log_model_load_error(model_id: str, error: str) -> None:
    """Log model loading error."""
    logger = get_logger("model")
    logger.error(
        event="model_load_error",
        model_id=model_id,
        error=error,
    )


def log_warmup_start() -> None:
    """Log start of warmup."""
    logger = get_logger("warmup")
    logger.info(event="warmup_start")


def log_warmup_complete(elapsed_ms: float) -> None:
    """Log completion of warmup."""
    logger = get_logger("warmup")
    logger.info(
        event="warmup_complete",
        elapsed_ms=round(elapsed_ms, 2),
    )


def log_warmup_error(error: str) -> None:
    """Log warmup error."""
    logger = get_logger("warmup")
    logger.error(
        event="warmup_error",
        error=error,
    )
