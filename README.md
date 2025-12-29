# Qwen3 Reranker Service

MLX-native HTTP reranker service running **Qwen3-Reranker** models on macOS Apple Silicon.

## Overview

This service provides a standalone reranker API that is **drop-in compatible** with the `wekadocs-matrix` reranker provider interface. It uses:

- **Default model**: local MLX BF16 conversion of [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) at `./Qwen3-Reranker-0.6B-mlx-bf16`
- **Optional model**: [Lipdog/Qwen3-Reranker-4B-mlx-fp16](https://huggingface.co/Lipdog/Qwen3-Reranker-4B-mlx-fp16) (MLX FP16 format)
- **Framework**: MLX-LM for efficient inference on Apple Silicon
- **API**: FastAPI with the same interface as `bge-reranker-service`

### Key Features

- **Yes/No probability scoring**: Uses the official Qwen3 reranker scoring method
- **Left-padded tokenization**: Matches Qwen's official implementation
- **Batched inference**: Processes documents in configurable batch sizes
- **Concurrency guard**: Prevents memory spikes from concurrent requests
- **Structured logging**: JSON logs with correlation IDs

## Requirements

- **macOS** on Apple Silicon (M1/M2/M3)
- **Python 3.11+**
- **Memory**: depends on profile; 0.6B uses substantially less than the 4B model (~10-12 GB)

## Installation

```bash
# Clone the repository
cd /path/to/qwen3-reranker

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"
```

## Model Conversion (Default Profile)

The default profile expects a local MLX BF16 conversion at
`./Qwen3-Reranker-0.6B-mlx-bf16`. Convert it once:

```bash
mlx_lm.convert \
  --hf-path Qwen/Qwen3-Reranker-0.6B \
  --mlx-path ./Qwen3-Reranker-0.6B-mlx-bf16
```

## Quick Start

### 1. Start the service

```bash
# Development mode (with hot reload, console logs)
./scripts/run_dev.sh

# Production mode (JSON logs, no reload)
./scripts/run_prod.sh
```

### 2. Verify it's running

```bash
# Run smoke tests
./scripts/smoke_test.sh

# Or manually check health
curl http://127.0.0.1:9003/health
```

### 3. Send a rerank request

```bash
curl -X POST http://127.0.0.1:9003/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the capital of France?",
    "documents": [
      "Paris is the capital of France.",
      "Berlin is the capital of Germany.",
      "The Eiffel Tower is in Paris."
    ],
    "model": "qwen3-reranker-0.6b"
  }'
```

Response:
```json
{
  "results": [
    {"index": 0, "score": 0.9876},
    {"index": 2, "score": 0.8234},
    {"index": 1, "score": 0.0123}
  ],
  "model": "./Qwen3-Reranker-0.6B-mlx-bf16",
  "meta": {
    "max_length": 4096,
    "batch_size": 8,
    "scoring": "p_yes_softmax(no,yes)",
    "truncated_docs": 0,
    "elapsed_ms": 42.5
  }
}
```

## API Endpoints

### POST /v1/rerank

Rerank documents for a query. **Compatible with wekadocs-matrix**.

**Request:**
```json
{
  "query": "string",
  "documents": ["doc1", "doc2", ...],
  "model": "string (optional, ignored)",
  "instruction": "string (optional)",
  "top_n": 10,
  "return_documents": false,
  "max_length": 4096
}
```

**Response:**
```json
{
  "results": [
    {"index": 0, "score": 0.95},
    {"index": 2, "score": 0.82}
  ],
  "model": "./Qwen3-Reranker-0.6B-mlx-bf16",
  "meta": {...}
}
```

### GET /health

Basic health check (wekadocs-compatible).

### GET /ready

Readiness probe (returns 200 only after warmup).

### GET /healthz

Detailed health with diagnostics.

### GET /v1/config

Current service configuration.

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `QWEN_RERANK_PROFILE` | `qwen3_06b_bf16` | Profile from `reranker_profiles.yaml` |
| `QWEN_RERANK_PORT` | `9003` | Service port |
| `QWEN_RERANK_HOST` | `127.0.0.1` | Bind host |
| `QWEN_RERANK_LOG_LEVEL` | `INFO` | Log level (DEBUG, INFO, WARNING, ERROR) |
| `QWEN_RERANK_LOG_FORMAT` | `json` | Log format (json, console) |
| `QWEN_RERANK_MAX_LENGTH` | (from profile) | Override max sequence length |
| `QWEN_RERANK_BATCH_SIZE` | (from profile) | Override batch size |

### Profiles

Profiles are defined in `config/reranker_profiles.yaml`:

- `qwen3_06b_bf16`: Default 0.6B MLX BF16 model at `./Qwen3-Reranker-0.6B-mlx-bf16`
- `qwen3_4b_mlx_fp16`: 4B FP16 model with 4096 max length
- `qwen3_4b_mlx_fp16_8k`: Extended 8k context for longer documents
- `qwen3_4b_mlx_4bit`: 4-bit quantized for lower memory usage

To use the 4B model at startup:
```bash
export QWEN_RERANK_PROFILE=qwen3_4b_mlx_fp16
```

## Integration with wekadocs-matrix

This service is designed as a drop-in replacement for the existing reranker. To use it:

1. Start this service on port 9003 (or configure a different port)
2. In wekadocs-matrix, set:
   ```bash
   export RERANK_PROVIDER=bge-reranker-service
   export RERANKER_BASE_URL=http://127.0.0.1:9003
   ```

No code changes to wekadocs-matrix are required.

## Scoring Method

The service implements the official Qwen3 reranker scoring method:

1. **Prompt Format**: Uses the official system/user/assistant template with `<think>` tags
2. **Next Token Prediction**: Extracts logits at the final position
3. **Yes/No Probability**: Computes `softmax([logit_no, logit_yes])[yes]`
4. **Score Range**: Output is `P(yes)` in [0, 1], where higher = more relevant

## Performance Tuning

### Memory

- **0.6B BF16 model**: lower memory footprint; exact usage depends on max_length and batch_size
- **4B FP16 model**: ~8 GB for weights, ~10-12 GB total working set
- **4-bit model**: ~2-3 GB for weights, ~4-6 GB total working set

### Throughput

Default settings (conservative):
- `max_length=4096`
- `batch_size=8`
- `max_concurrent_forwards=1`

For higher throughput (with sufficient memory):
```bash
export QWEN_RERANK_BATCH_SIZE=16
```

### macOS Wired Memory (Optional)

If you see MLX memory warnings, you can increase the GPU wired memory limit:

```bash
# Check current limit
sysctl iogpu.wired_limit_mb

# Increase to 16 GB (requires sudo, reboot to persist)
sudo sysctl iogpu.wired_limit_mb=16000
```

## Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=qwen3_reranker_service
```

### Code Quality

```bash
# Format
ruff format src tests

# Lint
ruff check src tests

# Type check
mypy src
```

## Architecture

```
src/qwen3_reranker_service/
├── api.py              # FastAPI routes and application
├── api_models.py       # Pydantic request/response models
├── batching.py         # Batch processing and concurrency
├── config.py           # Configuration loading
├── errors.py           # Typed exceptions
├── logging.py          # Structured logging
├── mlx_backend.py      # MLX model loading
├── prompt.py           # Prompt template formatting
├── scoring.py          # Yes/no probability scoring
├── tokenization.py     # Tokenization with truncation
├── version.py          # Version info
└── warmup.py           # Startup warmup
```

## License

MIT
