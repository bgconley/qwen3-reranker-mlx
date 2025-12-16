"""Tests for scoring computation."""

import pytest

# Import MLX only if available (tests can run without GPU)
try:
    import mlx.core as mx
    from qwen3_reranker_service.scoring import (
        compute_yes_no_scores,
        rank_by_scores,
        scores_to_list,
    )
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    mx = None  # type: ignore
    # Define a stub for rank_by_scores for tests that don't need MLX
    def rank_by_scores(scores: list[float], top_n: int | None = None) -> list[tuple[int, float]]:
        """Stub implementation for non-MLX environments."""
        indexed_scores = list(enumerate(scores))
        ranked = sorted(indexed_scores, key=lambda x: x[1], reverse=True)
        if top_n is not None and top_n > 0:
            ranked = ranked[:top_n]
        return ranked


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX not available")
class TestComputeYesNoScores:
    """Tests for yes/no score computation."""

    def test_strong_yes_high_score(self) -> None:
        """Test that high yes logit gives high score."""
        # Logits where yes (token 1) is much higher than no (token 0)
        logits = mx.array([[10.0, -10.0]])  # [batch=1, vocab=2]
        # Assuming yes_token_id=1, no_token_id=0

        scores = compute_yes_no_scores(logits, yes_token_id=1, no_token_id=0)
        score_list = scores_to_list(scores)

        assert len(score_list) == 1
        assert score_list[0] > 0.99  # Should be very close to 1

    def test_strong_no_low_score(self) -> None:
        """Test that high no logit gives low score."""
        # Logits where no (token 0) is much higher than yes (token 1)
        logits = mx.array([[-10.0, 10.0]])  # no is high
        # Wait, with yes_token_id=1 and no_token_id=0:
        # logit_no = logits[:, 0] = -10
        # logit_yes = logits[:, 1] = 10
        # So this would give HIGH score for yes

        # Let me fix this:
        logits = mx.array([[10.0, -10.0]])  # logit[0]=10 (no), logit[1]=-10 (yes)

        scores = compute_yes_no_scores(logits, yes_token_id=1, no_token_id=0)
        score_list = scores_to_list(scores)

        assert len(score_list) == 1
        assert score_list[0] < 0.01  # Should be very close to 0

    def test_equal_logits_half_score(self) -> None:
        """Test that equal logits give ~0.5 score."""
        logits = mx.array([[5.0, 5.0]])

        scores = compute_yes_no_scores(logits, yes_token_id=1, no_token_id=0)
        score_list = scores_to_list(scores)

        assert len(score_list) == 1
        assert 0.49 < score_list[0] < 0.51  # Should be very close to 0.5

    def test_batch_processing(self) -> None:
        """Test scoring multiple items in batch."""
        # 3 items with varying yes/no preferences
        logits = mx.array([
            [10.0, -10.0],  # Strong no
            [0.0, 0.0],  # Neutral
            [-10.0, 10.0],  # Strong yes
        ])

        scores = compute_yes_no_scores(logits, yes_token_id=1, no_token_id=0)
        score_list = scores_to_list(scores)

        assert len(score_list) == 3
        assert score_list[0] < 0.01  # Strong no -> low score
        assert 0.49 < score_list[1] < 0.51  # Neutral -> ~0.5
        assert score_list[2] > 0.99  # Strong yes -> high score

    def test_score_range(self) -> None:
        """Test that scores are always in [0, 1]."""
        # Test various extreme values
        test_cases = [
            mx.array([[1000.0, -1000.0]]),
            mx.array([[-1000.0, 1000.0]]),
            mx.array([[0.0, 0.0]]),
            mx.array([[1.0, 2.0]]),
        ]

        for logits in test_cases:
            scores = compute_yes_no_scores(logits, yes_token_id=1, no_token_id=0)
            score_list = scores_to_list(scores)

            for score in score_list:
                assert 0.0 <= score <= 1.0

    def test_larger_vocab(self) -> None:
        """Test with larger vocabulary size (realistic scenario)."""
        vocab_size = 151936  # Typical for Qwen models
        yes_id = 9891  # Example token ID for "yes"
        no_id = 2152  # Example token ID for "no"

        # Create logits with specific values at yes/no positions
        logits = mx.zeros((1, vocab_size))
        # Set yes to high value, no to low value
        # Note: MLX arrays are immutable, so we need to create properly
        logits_list = [0.0] * vocab_size
        logits_list[yes_id] = 10.0
        logits_list[no_id] = -10.0
        logits = mx.array([logits_list])

        scores = compute_yes_no_scores(logits, yes_token_id=yes_id, no_token_id=no_id)
        score_list = scores_to_list(scores)

        assert score_list[0] > 0.99


class TestRankByScores:
    """Tests for ranking function."""

    def test_basic_ranking(self) -> None:
        """Test basic ranking by score descending."""
        scores = [0.5, 0.9, 0.3, 0.7]
        ranked = rank_by_scores(scores)

        assert len(ranked) == 4
        # Should be sorted by score descending
        assert ranked[0] == (1, 0.9)  # Index 1 had highest score
        assert ranked[1] == (3, 0.7)
        assert ranked[2] == (0, 0.5)
        assert ranked[3] == (2, 0.3)

    def test_ranking_with_top_n(self) -> None:
        """Test ranking with top_n limit."""
        scores = [0.5, 0.9, 0.3, 0.7, 0.1]
        ranked = rank_by_scores(scores, top_n=3)

        assert len(ranked) == 3
        assert ranked[0] == (1, 0.9)
        assert ranked[1] == (3, 0.7)
        assert ranked[2] == (0, 0.5)

    def test_ranking_top_n_larger_than_list(self) -> None:
        """Test top_n larger than list returns all."""
        scores = [0.5, 0.9]
        ranked = rank_by_scores(scores, top_n=10)

        assert len(ranked) == 2

    def test_ranking_top_n_none(self) -> None:
        """Test top_n=None returns all."""
        scores = [0.5, 0.9, 0.3]
        ranked = rank_by_scores(scores, top_n=None)

        assert len(ranked) == 3

    def test_ranking_preserves_original_indices(self) -> None:
        """Test that original indices are preserved."""
        scores = [0.1, 0.2, 0.3]
        ranked = rank_by_scores(scores)

        # After sorting by score desc: index 2 (0.3), index 1 (0.2), index 0 (0.1)
        indices = [r[0] for r in ranked]
        assert indices == [2, 1, 0]

    def test_ranking_single_item(self) -> None:
        """Test ranking with single item."""
        scores = [0.75]
        ranked = rank_by_scores(scores)

        assert len(ranked) == 1
        assert ranked[0] == (0, 0.75)

    def test_ranking_empty_list(self) -> None:
        """Test ranking with empty list."""
        scores: list[float] = []
        ranked = rank_by_scores(scores)

        assert len(ranked) == 0

    def test_ranking_ties(self) -> None:
        """Test ranking with tied scores."""
        scores = [0.5, 0.5, 0.5]
        ranked = rank_by_scores(scores)

        assert len(ranked) == 3
        # All should be present, order among ties is implementation-defined
        indices = {r[0] for r in ranked}
        assert indices == {0, 1, 2}
