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

## OpenClaw compatibility

The existing OpenClaw skill and deterministic scripts remain fully supported without regression:

- `scripts/job_pipeline.py` wraps `job_crawler.pipeline` using the built-in legacy OpenClaw persona profile (`legacy_default_profile()`).
- `fetch_bindeleddet.py` and `scripts/fetch_linkedin.py` continue to work as standalone entrypoints. The default `linkedin_staging.path` (`state/linkedin_candidates.json`) resolves against the repository checkout root first (matching `scripts/fetch_linkedin.py`), while custom relative paths resolve against the current working directory first (or use an absolute path).

## Testing

```bash
uv run python -m unittest discover -s tests -v
uv run pytest -v
```
