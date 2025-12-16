"""Version information for qwen3-reranker-service."""

__version__ = "0.1.0"

# Build metadata (can be populated by CI/CD)
BUILD_COMMIT = "unknown"
BUILD_DATE = "unknown"


def get_version_info() -> dict[str, str]:
    """Return version info dictionary for health endpoints."""
    return {
        "version": __version__,
        "build_commit": BUILD_COMMIT,
        "build_date": BUILD_DATE,
    }
