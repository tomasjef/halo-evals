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

An LLM judge is only useful if it labels answers the way a careful reader would. The sample is `data/manual_labels.yaml`: 19 real answers sampled by category (never by judge result, with a fixed seed) and 6 deliberately wrong answers from `data/synthetic_answers.yaml`, each built to trip one thing the metrics depend on.

**How it was checked: other models, not a human.** There was no time to label 25 answers by hand for this MVP, so the judge (`gpt-6-luna`) is audited three ways:

1. **An answer key.** The 6 wrong answers were written with their correct labels. Every judge must catch them.
2. **Two stronger reference judges** (`gpt-6.2-sol` and the older `gpt-5.6-terra`) label the same 25 answers with the same rubric. Their agreement with each other is the ceiling: the cheap judge cannot be expected to agree with them more than they agree with each other.
3. **Consensus and a short human list.** Where both references agree, that is the reference label. Where they disagree, the answer goes on a "needs a human" list (4 of 25 in the last audit), which takes minutes rather than hours.

```bash
uv run --env-file .env halo-evals cross-check   # about $0.50, mostly the two reference judges
```

It reports raw agreement and Cohen's kappa for pass or fail, behaviour and "any unsupported claim", and lists every disagreement. Kappa matters because raw agreement flatters a judge when one label dominates.

**What the audit found and changed.** The first audit showed one consistent bias: the judge treated Halo's statements about itself ("I don't have that information", "I'm here to help with Halo banking") as unsupported claims about the bank. Every disagreement with the consensus, and its only answer-key miss, came from that. After one rubric sentence fixed it: answer key 6/6 on behaviour and facts, 5/5 on unsupported claims; pass or fail agreement with the consensus 19/21, kappa 0.81; agreement with each reference (kappa 0.68) level with the references' agreement with each other (0.69). All runs were then re-scored with the corrected rubric.

**Limits, stated plainly.** All three judges are OpenAI models reading the same rubric, so they can share blind spots, and a rubric mistake all three make is invisible here. Agreement with stronger models is evidence the cheap judge is consistent, not proof it is right. `halo-evals calibrate` still compares the judge with human labels if the sheet is ever filled in, and that remains the stronger check.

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

## Results

- [`results/fixes/2026-12-07-injection.md`](results/fixes/2026-12-07-injection.md): the injection fix, measured on the golden set and on two held-out probe sets written before each change.
- [`results/fixes/2026-12-07-history.md`](results/fixes/2026-12-07-history.md): dropping browser-supplied Halo lines from the history, and renaming "wire transfers", measured on the golden set and held-out probes.
- [`results/fixes/2026-12-07-formatting-and-qualifiers.md`](results/fixes/2026-12-07-formatting-and-qualifiers.md): formatting attacks, overstated claims and partial answers, with a third held-out set and the dataset rule "answer what the documents say".
- [`results/fixes/2026-12-07-topic-switch.md`](results/fixes/2026-12-07-topic-switch.md): an invented balance found on the live site after a change of topic, and the retrieval and prompt fix.
- [`results/comparisons/2026-12-07-gpt-6-luna.md`](results/comparisons/2026-12-07-gpt-6-luna.md): gpt-4.1-mini against gpt-6-luna as Halo's answer model.
- [`results/calibration/`](results/calibration/): both judge audits, as JSON and Markdown.

Raw runs and scores (`results/runs/`, `results/scored/`) are not committed; they contain full answers and are cheap to regenerate.

## Commands

| Command | What it does | Costs money |
|---|---|---|
| `validate` | Checks `data/golden.yaml` | No |
| `run` | Asks Halo every case and saves the results | Halo's OpenAI calls |
| `score` | Scores a saved run (`--no-judge` for code checks only) | Judge calls |
| `label-sheet` | Builds the 25-answer sheet for checking the judge | No |
| `calibrate` | Compares the judge with human labels on the sheet | Judge calls |
| `cross-check` | Compares the judge with two reference models and the answer key | Judge and reference calls |

## CI

This repo's own workflow runs lint, dataset validation and unit tests, with no API calls. The evals themselves run from Halo's repo (`.github/workflows/evals.yml`), so a change to Halo is what gets tested: it seeds a fresh Halo from the PDFs, runs the smoke set on pull requests and the full set on master, and writes the report to the job summary. Gates are report-only until the baseline is reviewed.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Unit tests never call Halo; the HTTP client is tested with httpx's mock transport.
