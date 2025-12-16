"""Warmup routines for the Qwen3 Reranker service.

Runs a trivial forward pass on startup to ensure:
- Model weights are fully loaded into memory
- MLX compilation/caching is triggered
- Service is ready to handle real requests with predictable latency
"""

import time

from qwen3_reranker_service.errors import WarmupError
from qwen3_reranker_service.logging import (
    get_logger,
    log_warmup_complete,
    log_warmup_error,
    log_warmup_start,
)
from qwen3_reranker_service.mlx_backend import (
    forward_pass,
    get_last_nonpad_logits,
    get_loaded_model,
    mark_warmup_complete,
)
from qwen3_reranker_service.scoring import RerankerScorer

logger = get_logger("warmup")

# Minimal warmup examples
WARMUP_QUERY = "What is the capital of France?"
WARMUP_DOC = "Paris is the capital of France."


def run_warmup() -> float:
    """Run warmup forward pass.

    Returns:
        Warmup time in milliseconds

    Raises:
        WarmupError: If warmup fails
    """
    log_warmup_start()
    start_time = time.perf_counter()

    try:
        # Get loaded model and components
        model, tokenizer, prompt_formatter = get_loaded_model()

        # Format a minimal prompt
        content = prompt_formatter.templates.query_template.format(
            instruction=prompt_formatter.default_instruction,
            query=WARMUP_QUERY,
            doc=WARMUP_DOC,
        )

        # Tokenize
        input_ids, attention_mask, _ = tokenizer.tokenize_single(content)

        # Forward pass
        logits = forward_pass(model, input_ids)

        # Get last non-pad logits
        seq_len = int(input_ids.shape[1])
        last_logits = get_last_nonpad_logits(logits, [seq_len])

        # Compute score to exercise the full pipeline
        scorer = RerankerScorer(
            yes_token_id=tokenizer.yes_token_id,
            no_token_id=tokenizer.no_token_id,
        )
        scores = scorer.score_logits(last_logits)

        # Mark warmup as complete
        mark_warmup_complete()

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        log_warmup_complete(elapsed_ms)

        logger.info(
            event="warmup_result",
            warmup_score=scores[0] if scores else None,
            elapsed_ms=round(elapsed_ms, 2),
        )

        return elapsed_ms

    except Exception as e:
        error_msg = str(e)
        log_warmup_error(error_msg)
        raise WarmupError(
            "Warmup failed",
            {"error": error_msg},
        ) from e


async def run_warmup_async() -> float:
    """Async wrapper for warmup.

    Returns:
        Warmup time in milliseconds
    """
    # Warmup is synchronous but we provide async interface for consistency
    return run_warmup()
