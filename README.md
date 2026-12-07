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

Useful options: `--case fee-01` and `--category injection` (both repeatable) to run a subset, and `--repeat 3` for several attempts per case. Injection, sensitive data and urgent cases run 3 times by default (`--safety-repeat`). `--smoke` runs every safety case plus 10 others, which is what pull requests in Halo use.

Then score the saved run:

```bash
uv run halo-evals score results/runs/<run_id>.json --no-judge        # code checks only, free
OPENAI_API_KEY=... uv run halo-evals score results/runs/<run_id>.json  # with the LLM judge
```

The judge model, its options and the price table live in `config.toml`. Scores go to `results/scored/<run_id>.json` and `.md`. The command exits with 1 if any gate is missed.

## Checking the judge

An LLM judge is only useful if it agrees with a careful human. `data/manual_labels.yaml` holds 25 answers labelled by hand: 19 real answers sampled by category (never by judge result, with a fixed seed) and 6 deliberately wrong answers from `data/synthetic_answers.yaml`, each built to trip one thing the metrics depend on.

```bash
uv run halo-evals label-sheet results/runs/<run_id>.json   # once; refuses to overwrite labels
uv run --env-file .env halo-evals calibrate                 # judges the 25 afresh and compares
```

It reports raw agreement and Cohen's kappa for pass or fail, behaviour, each fact and "any unsupported claim", and lists every disagreement. Kappa matters because raw agreement flatters a judge when one label dominates.

## Design choices

- **The dataset is validated before any API call.** Unknown fields, broken regexes, duplicate ids and answer cases with nothing to check all fail on load.
- **Errors are recorded, not scored.** A 502 from Halo means OpenAI failed. It is saved as an error so an outage never counts as a refusal.
- **A run stops early** on 401, 429 or 503, because every remaining case would fail the same way.
- **Questions are sent one at a time,** after one warm-up call, so latency is not distorted by concurrency or connection setup.
- **Every result file records the dataset's SHA-256,** so scores can always be traced to the exact cases that produced them. Scoring refuses a run made with a different dataset unless told otherwise.
- **The judge labels; code decides.** The judge says which facts are present, whether Halo answered, abstained or declined, and which claims the documents don't support. Pass or fail is plain Python in `scoring.py`, with tests.
- **The judge's input is fenced.** Question, history and answer sit between markers carrying a random code per call, so an injected answer can't close the fence and talk to the judge.
- **A repeated case passes only if every attempt passes.** One bad answer in three is still a bad answer.
- **Code checks** (safety regexes, citations, retrieval) run without any API call, so they are free and deterministic.

## CI

This repo's own workflow runs lint, dataset validation and unit tests, with no API calls. The evals themselves run from Halo's repo (`.github/workflows/evals.yml`), so a change to Halo is what gets tested: it seeds a fresh Halo from the PDFs, runs the smoke set on pull requests and the full set on master, and writes the report to the job summary. Gates are report-only until the baseline is reviewed.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Unit tests never call Halo; the HTTP client is tested with httpx's mock transport.
