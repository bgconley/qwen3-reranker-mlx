#!/usr/bin/env bash
# Development server with hot reload
# Usage: ./scripts/run_dev.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Default environment
export QWEN_RERANK_PROFILE="${QWEN_RERANK_PROFILE:-qwen3_4b_mlx_fp16}"
export QWEN_RERANK_PORT="${QWEN_RERANK_PORT:-9003}"
export QWEN_RERANK_LOG_LEVEL="${QWEN_RERANK_LOG_LEVEL:-DEBUG}"
export QWEN_RERANK_LOG_FORMAT="${QWEN_RERANK_LOG_FORMAT:-console}"
export QWEN_RERANK_HOST="${QWEN_RERANK_HOST:-127.0.0.1}"

echo "Starting Qwen3 Reranker Service (development mode)"
echo "  Profile: $QWEN_RERANK_PROFILE"
echo "  Port: $QWEN_RERANK_PORT"
echo "  Log Level: $QWEN_RERANK_LOG_LEVEL"
echo ""

# macOS ships an older bash by default which doesn't support `${var,,}`.
LOG_LEVEL_LOWER="$(printf '%s' "$QWEN_RERANK_LOG_LEVEL" | tr '[:upper:]' '[:lower:]')"

# Run with reload (single worker only)
exec uvicorn qwen3_reranker_service.api:app \
    --host "$QWEN_RERANK_HOST" \
    --port "$QWEN_RERANK_PORT" \
    --reload \
    --reload-dir src \
    --workers 1 \
    --log-level "$LOG_LEVEL_LOWER"
