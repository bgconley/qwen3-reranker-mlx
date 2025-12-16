"""Scoring computation for Qwen3 Reranker.

Implements the official yes/no next-token probability scoring method
from the Qwen3 model card.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from qwen3_reranker_service.errors import ScoringError


@dataclass
class ScoringResult:
    """Result of scoring a batch of documents."""

    scores: list[float]  # Relevance scores [0, 1]
    truncated_count: int  # Number of truncated inputs


def compute_yes_no_scores(
    logits: mx.array,
    yes_token_id: int,
    no_token_id: int,
) -> mx.array:
    """Compute yes/no probability scores from logits.

    Implements the official Qwen3 reranker scoring:
    1. Extract logits for "no" and "yes" tokens
    2. Compute log_softmax over [no, yes]
    3. Return exp(log_prob_yes) = P(yes | prompt)

    Args:
        logits: Logits at the last position [batch_size, vocab_size]
        yes_token_id: Token ID for "yes"
        no_token_id: Token ID for "no"

    Returns:
        Scores array [batch_size] with values in [0, 1]
    """
    # Extract logits for no and yes tokens
    # Shape: [batch_size]
    logit_no = logits[:, no_token_id]
    logit_yes = logits[:, yes_token_id]

    # Stack into [batch_size, 2] where dim 1 is [no, yes]
    stacked = mx.stack([logit_no, logit_yes], axis=1)

    # Convert to float32 for numerical stability in softmax
    stacked = stacked.astype(mx.float32)

    # Compute log_softmax along the last dimension
    log_probs = nn.log_softmax(stacked, axis=-1)

    # Extract the "yes" probability (index 1)
    log_prob_yes = log_probs[:, 1]

    # Convert to probability
    scores = mx.exp(log_prob_yes)

    return scores


def scores_to_list(scores: mx.array) -> list[float]:
    """Convert MLX scores array to Python list.

    Args:
        scores: MLX array of scores

    Returns:
        Python list of floats
    """
    # Ensure computation is complete and convert to Python
    mx.eval(scores)
    return scores.tolist()


class RerankerScorer:
    """Scores query-document pairs using the Qwen3 reranker model.

    This class encapsulates the scoring logic and provides
    a clean interface for batch scoring.
    """

    def __init__(
        self,
        yes_token_id: int,
        no_token_id: int,
    ) -> None:
        """Initialize the scorer.

        Args:
            yes_token_id: Token ID for "yes"
            no_token_id: Token ID for "no"
        """
        self.yes_token_id = yes_token_id
        self.no_token_id = no_token_id

    def score_logits(self, logits: mx.array) -> list[float]:
        """Score a batch of logits.

        Args:
            logits: Logits at last position [batch_size, vocab_size]

        Returns:
            List of scores in [0, 1]

        Raises:
            ScoringError: If scoring computation fails
        """
        try:
            scores = compute_yes_no_scores(
                logits=logits,
                yes_token_id=self.yes_token_id,
                no_token_id=self.no_token_id,
            )
            return scores_to_list(scores)
        except Exception as e:
            raise ScoringError(
                "Failed to compute scores",
                {"error": str(e)},
            ) from e


def rank_by_scores(
    scores: list[float],
    top_n: int | None = None,
) -> list[tuple[int, float]]:
    """Rank documents by scores in descending order.

    Args:
        scores: List of scores for each document
        top_n: Return only top N results (None for all)

    Returns:
        List of (original_index, score) tuples sorted by score descending
    """
    # Create (index, score) pairs
    indexed_scores = list(enumerate(scores))

    # Sort by score descending
    ranked = sorted(indexed_scores, key=lambda x: x[1], reverse=True)

    # Apply top_n limit if specified
    if top_n is not None and top_n > 0:
        ranked = ranked[:top_n]

    return ranked
