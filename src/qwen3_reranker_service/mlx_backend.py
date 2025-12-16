"""MLX backend for loading and running the Qwen3 Reranker model.

Uses mlx-lm for efficient model loading and inference on Apple Silicon.
"""

import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_load

from qwen3_reranker_service.config import AppConfig
from qwen3_reranker_service.errors import ModelLoadError, ModelNotLoadedError
from qwen3_reranker_service.logging import (
    get_logger,
    log_model_load_complete,
    log_model_load_error,
    log_model_load_start,
)
from qwen3_reranker_service.prompt import PromptFormatter
from qwen3_reranker_service.tokenization import RerankerTokenizer, setup_tokenizer

logger = get_logger("mlx_backend")


@dataclass
class ModelState:
    """Holds the loaded model state."""

    model: Any = None  # MLX model
    tokenizer: Any = None  # HuggingFace tokenizer
    reranker_tokenizer: RerankerTokenizer | None = None
    prompt_formatter: PromptFormatter | None = None
    model_id: str = ""
    loaded: bool = False
    warmup_complete: bool = False
    load_time_ms: float = 0.0
    error: str | None = None

    # Token IDs for scoring
    yes_token_id: int = 0
    no_token_id: int = 0


# Global model state (singleton)
_model_state: ModelState | None = None


def get_model_state() -> ModelState:
    """Get the global model state."""
    global _model_state
    if _model_state is None:
        _model_state = ModelState()
    return _model_state


def load_model(config: AppConfig) -> ModelState:
    """Load the MLX model and tokenizer.

    Args:
        config: Application configuration

    Returns:
        ModelState with loaded model and tokenizer

    Raises:
        ModelLoadError: If model loading fails
    """
    global _model_state
    state = get_model_state()

    model_id = config.model_id
    profile_name = config.profile_name
    scoring_config = config.profile.scoring

    log_model_load_start(model_id, profile_name)
    start_time = time.perf_counter()

    try:
        # Load model and tokenizer using mlx-lm
        model, tokenizer = mlx_load(model_id)

        # Set up the reranker tokenizer with validation
        reranker_tokenizer = setup_tokenizer(
            tokenizer=tokenizer,
            prefix=scoring_config.prefix,
            suffix=scoring_config.suffix,
            yes_token=scoring_config.yes_token,
            no_token=scoring_config.no_token,
            max_length=config.max_length,
        )

        # Set up prompt formatter
        prompt_formatter = PromptFormatter.from_config(
            scoring_config=scoring_config,
            default_instruction=config.profile.defaults.instruction,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Update global state
        state.model = model
        state.tokenizer = tokenizer
        state.reranker_tokenizer = reranker_tokenizer
        state.prompt_formatter = prompt_formatter
        state.model_id = model_id
        state.yes_token_id = reranker_tokenizer.yes_token_id
        state.no_token_id = reranker_tokenizer.no_token_id
        state.loaded = True
        state.load_time_ms = elapsed_ms
        state.error = None

        log_model_load_complete(model_id, elapsed_ms)

        return state

    except Exception as e:
        error_msg = str(e)
        state.loaded = False
        state.error = error_msg
        log_model_load_error(model_id, error_msg)
        raise ModelLoadError(
            f"Failed to load model '{model_id}'",
            {"model_id": model_id, "error": error_msg},
        ) from e


def get_loaded_model() -> tuple[Any, RerankerTokenizer, PromptFormatter]:
    """Get the loaded model, tokenizer wrapper, and formatter.

    Returns:
        Tuple of (model, reranker_tokenizer, prompt_formatter)

    Raises:
        ModelNotLoadedError: If model is not loaded
    """
    state = get_model_state()

    if not state.loaded:
        raise ModelNotLoadedError(
            "Model not loaded",
            {"error": state.error} if state.error else {},
        )

    if state.reranker_tokenizer is None or state.prompt_formatter is None:
        raise ModelNotLoadedError(
            "Model components not initialized",
            {},
        )

    return state.model, state.reranker_tokenizer, state.prompt_formatter


def forward_pass(
    model: Any,
    input_ids: mx.array,
    attention_mask: mx.array | None = None,
) -> mx.array:
    """Run a forward pass through the model.

    Args:
        model: MLX model
        input_ids: Input token IDs [batch_size, seq_len]
        attention_mask: Optional attention mask [batch_size, seq_len]

    Returns:
        Logits array [batch_size, seq_len, vocab_size]
    """
    # MLX models typically just take input_ids
    # The attention mask handling depends on the specific model implementation
    logits = model(input_ids)

    # Ensure computation is complete
    mx.eval(logits)

    return logits


def get_last_position_logits(logits: mx.array) -> mx.array:
    """Extract logits at the last position for next-token prediction.

    Args:
        logits: Full logits [batch_size, seq_len, vocab_size]

    Returns:
        Last position logits [batch_size, vocab_size]
    """
    return logits[:, -1, :]


def get_last_nonpad_logits(
    logits: mx.array,
    sequence_lengths: list[int],
) -> mx.array:
    """Extract last-token logits per row using the non-padded sequence length.

    For a transformer LM, logits[b, t] corresponds to the next-token distribution
    after token t in the input. For a sequence length L, we want logits at t=L-1.

    This is robust when batches are right-padded.
    """
    if not sequence_lengths:
        raise ValueError("sequence_lengths cannot be empty")

    batch_size = logits.shape[0]
    if batch_size != len(sequence_lengths):
        raise ValueError(
            f"sequence_lengths size mismatch: batch={batch_size} lengths={len(sequence_lengths)}"
        )

    idx = mx.array([max(0, int(l) - 1) for l in sequence_lengths], dtype=mx.int32)
    rows = mx.arange(batch_size, dtype=mx.int32)
    return logits[rows, idx, :]


def is_model_loaded() -> bool:
    """Check if the model is loaded."""
    return get_model_state().loaded


def is_warmup_complete() -> bool:
    """Check if warmup is complete."""
    return get_model_state().warmup_complete


def mark_warmup_complete() -> None:
    """Mark warmup as complete."""
    get_model_state().warmup_complete = True


def get_model_info() -> dict[str, Any]:
    """Get information about the loaded model."""
    state = get_model_state()
    return {
        "model_id": state.model_id,
        "loaded": state.loaded,
        "warmup_complete": state.warmup_complete,
        "load_time_ms": state.load_time_ms,
        "error": state.error,
        "yes_token_id": state.yes_token_id,
        "no_token_id": state.no_token_id,
    }
