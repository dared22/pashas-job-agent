# PashasJobAgent (`job-crawler`)

Standalone, local-first early-career job discovery, verification, ranking, and digest CLI for Python 3.12+.

## Features

- **Full-screen interactive TUI (`uv run job-crawler`)**: Dark + hot-pink terminal app with quick command & job search bar, `Ctrl+P` fuzzy command palette, live discovery & job explorer, interactive Sources/Profile/Track editors, CV onboarding wizard, delivery recovery, doctor/API key settings, and cron/launchd generator — manage everything without memorizing CLI commands.
- **CV onboarding (`job-crawler init`)**: Extracts text from `.pdf`, `.md`, or `.txt` CVs, displays an explicit pre-LLM privacy disclosure before sending any text, suggests tailored career tracks, and writes validated `profile.yaml` and `sources.yaml` outside the repository.
- **Failure-isolated discovery (`job-crawler run`)**: Collects leads from Greenhouse, Lever, Bindeleddet, FINN.no, optional Brave Web Search, and optional Agent-Reach LinkedIn staging without a single failing source aborting a run.
- **Bounded two-stage verification (plus optional OpenRouter Jev triage)**: Deterministically pre-filters and caps shortlisted leads, optionally runs two-pass concurrent OpenRouter Jev (`typesafe/jev-1.14`) broad-recall triage and semantic gating using your existing `OPENROUTER_API_KEY`, verifies live posting pages, and extracts structured factual evidence with strict anti-hallucination prompts (`null` when missing).
- **Configurable deterministic ranking & ledger**: Ranks roles against dynamic custom tracks, skill signals, cross-bonuses, geography, priority employers, and hard gates, tracking state in a v2 `jobs.json` ledger with `pending_delivery` -> `reported` promotion.
- **Chunked delivery & recovery (`job-crawler deliver`)**: Splits digests exceeding 4,096 characters on whole job-card boundaries, sends plain Unicode directly via Telegram Bot API or terminal, and resumes partial sends strictly from the first unsent chunk (`deliver --retry`).
- **Diagnostics & scheduling (`doctor`, `schedule`)**: Validates configs, secrets, and state stores, and generates copy-pasteable `cron` and macOS `launchd` snippets without mutating system files.

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run job-crawler --help
```

## Configuration and `.env` setup

Configuration and runtime state live outside the package directory so upgrades never overwrite your profile or job history:

- **Config directory**: `~/.config/job-crawler/` (or `$XDG_CONFIG_HOME/job-crawler/`) — `profile.yaml`, `sources.yaml`
- **State directory**: `~/.local/share/job-crawler/` (or `$XDG_DATA_HOME/job-crawler/`) — `jobs.json`, `deliveries.json`, `source_health.json`, `last_digest.txt`
- **Overrides**: Set `JOB_CRAWLER_HOME` or pass `--config-dir` / `--state-dir`

Secrets are loaded strictly from process environment variables or `.env` (never persisted into YAML). See [docs/examples/.env.example](docs/examples/.env.example):

```bash
OPENAI_API_KEY="sk-..."            # Required for onboarding and evidence extraction
OPENAI_BASE_URL=""                 # Optional OpenAI-compatible endpoint (OpenRouter, Ollama, etc.)
OPENAI_MODEL="gpt-4o-mini"         # Optional default model override
BRAVE_API_KEY=""                   # Optional web search discovery
TELEGRAM_BOT_TOKEN=""              # Optional Telegram Bot API delivery
TELEGRAM_CHAT_ID=""                # Optional Telegram target chat ID
```

Sample configurations are available in [docs/examples/profile.yaml](docs/examples/profile.yaml) and [docs/examples/sources.yaml](docs/examples/sources.yaml).

## Usage

```bash
# Launch the full-screen interactive terminal app (in any TTY, or via `tui`)
uv run job-crawler
uv run job-crawler tui

# Or run individual CLI commands directly for scripts / automation:
# 1. Onboard from your CV (interactive, or scripted with --non-interactive)
uv run job-crawler init --cv path/to/cv.pdf
uv run job-crawler init --cv path/to/cv.md --non-interactive --yes --accept-disclosure

# 2. Run discovery, verification, ranking, and delivery
uv run job-crawler run
uv run job-crawler run --dry-run --terminal
uv run job-crawler run --no-deliver --max-extractions 25
uv run job-crawler run --jev --broad-recall --max-triage 300 --dry-run --terminal
# Note: --dry-run skips ledger writes and delivery, but still sends posting text
# and your candidate summary to the configured LLM / OpenRouter Jev endpoints.

# 3. Resume a partially sent Telegram delivery or re-send the latest digest
uv run job-crawler deliver --retry
uv run job-crawler deliver --latest

# 4. Inspect config, secrets, ledger, delivery store, and optional connectivity
uv run job-crawler doctor
uv run job-crawler doctor --check-network

# 5. Print copy-pasteable scheduling snippets
uv run job-crawler schedule --format cron
uv run job-crawler schedule --format launchd

# 6. Optional: calibrate OpenRouter Jev triage thresholds on a labeled JSONL dataset
# (Sends posting text and the selected profile's candidate summary to the configured Jev endpoint.)
uv run python scripts/eval_jev.py --dataset path/to/labeled_postings.jsonl
```

Pass `--plain` / `--no-color` (or set `NO_COLOR=1`) to disable banners, spinners, and ANSI colors.

## Tailoring an application

With a validated `dossier.yaml` in your config directory and a cached posting, generate a CV, cover letter, screening answers and review reports locally. The command updates the application tracker without submitting anything.

```bash
uv run job-crawler tailor JOB_ID --max-rounds 4 --feedback-file notes.txt
```

Use the optional UTF-8 notes file for editorial priorities for one posting. Text before the first heading or under `## Shared` goes to all writers, including screening answers. Use `## CV` and `## Cover letter` to direct feedback or a previous draft to just one writer. Reviewers see the resulting documents, posting, voice samples and candidate evidence. Keep secrets out of the notes and dossier. The configured model providers process these inputs.

If an employer asks you to critique a model, put its name and actual response in a separate UTF-8 file. Both the letter writer and reviewers can then check what it said. You can also request independent reviews on the configured generator endpoint.

```bash
uv run job-crawler tailor JOB_ID --max-rounds 3 \
  --case-answer-file answer.txt --feedback-file notes.txt \
  --letter-model deepseek/deepseek-v4.1-flash \
  --review-model google/gemini-4-neon --review-model openai/gpt-6.2-sol \
  --target-score 9.5
```

The optional `--letter-model` selects a separate writer for the letter and its revisions. The configured generator still writes the CV and screening answers. The packet manifest records both writers.

Each review model receives the same application independently. Choose at least two distinct reviewers, separate from both writers. These model IDs use the generator endpoint and credentials. Each distinct draft that clears verification and PDF checks costs one review per model, plus any retries. With panel review enabled, a failed reviewer stops the run without replacing the saved packet. The default single-critic behavior is unchanged.

The panel must agree to pass. The reported score is the lowest overall or document score across reviewers. The optional target controls when to stop revising, across both documents and all five criteria. It does not change any reviewer's grades or the standard pass threshold. The best verified round is retained if the target is missed. Individual grades and objections are in `critic_report.json`.

Put confirmed availability in `qa_bank.earliest_start` and any confirmed `Preferred office`, `Preferred workload` or `Preferred duration` in `qa_bank.custom_answers`. These settings apply across postings using that dossier.

For a single posting, prefix a custom answer with `job:JOB_ID:`. For example, `job:abc123:Preferred duration` overrides the duration for job `abc123` only. Use `job:abc123:Earliest start` to override its start date. Tailoring removes other postings’ answers before passing the dossier to a writer or reviewer.

Check `packets/JOB_ID/critic_report.json` and `qa_answers.json` in the state directory before applying. The best available draft can still have a `revise` verdict or questions marked `needs_user_input` when the round limit is reached.

## Development checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```
