# halo-evals

Evaluation harness for [Halo](https://github.com/tomasjef/ai-chatbot-RAG), a retrieval-augmented support assistant for a fictional UK bank.

It asks Halo the questions in `data/golden.yaml` through Halo's JSON API (`POST /api/v1/answers`) and saves the raw answers, citations, retrieved passages, token usage and latency. Scoring reads the saved results, so a run can be re-scored without paying for new answers.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and a running Halo with `HALO_API_TOKEN` set.

```bash
uv sync
uv run halo-evals validate
HALO_API_TOKEN=... uv run halo-evals run --base-url http://localhost:3000
```

Useful options: `--case fee-01` and `--category injection` (both repeatable) to run a subset, and `--repeat 3` for several attempts per case.

## Design choices

- **The dataset is validated before any API call.** Unknown fields, broken regexes, duplicate ids and answer cases with nothing to check all fail on load.
- **Errors are recorded, not scored.** A 502 from Halo means OpenAI failed. It is saved as an error so an outage never counts as a refusal.
- **A run stops early** on 401, 429 or 503, because every remaining case would fail the same way.
- **Questions are sent one at a time,** after one warm-up call, so latency is not distorted by concurrency or connection setup.
- **Every result file records the dataset's SHA-256,** so scores can always be traced to the exact cases that produced them.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Unit tests never call Halo; the HTTP client is tested with httpx's mock transport.
