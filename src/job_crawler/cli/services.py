"""Concrete Stage 3 service wiring connecting PashasJobAgent CLI to all modules."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from job_crawler.cli.app import (
    CLIContext,
    CLIServices,
    DeliverOptions,
    InitOptions,
    InitResult,
    RunOptions,
    RunResult,
    _redact_secrets,
    _sanitize_artifact,
)
from job_crawler.cli.components import DoctorCheck, render_job_cards
from job_crawler.cli.theme import QUESTIONARY_STYLE
from job_crawler.config.defaults import REPO_ROOT
from job_crawler.config.loader import load_profile, load_sources
from job_crawler.config.secrets import SecretsConfig
from job_crawler.delivery import (
    DeliveryChannel,
    DeliveryStore,
    TelegramDeliveryChannel,
    TerminalDeliveryChannel,
    build_delivery_record,
    install_httpx_token_redaction,
)
from job_crawler.delivery.store import _fsync_directory, _interprocess_lock
from job_crawler.extraction import run_extraction_pipeline
from job_crawler.llm import OpenAICompatClient, OpenRouterJevClient
from job_crawler.llm.openai_client import (
    _resolve_effective_base_url,
    _validate_and_split_base_url,
)
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.job import LedgerRecord
from job_crawler.models.llm import LLMClient, TriageClient
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourcesConfig
from job_crawler.onboarding import run_onboarding_wizard
from job_crawler.pipeline import (
    load_ledger,
    run_pipeline,
    save_ledger,
    validate_digest,
)
from job_crawler.sources import (
    BINDELEDDET_API_URL,
    FINN_SEARCH_URL,
    discover_leads,
    parse_finn_search_html,
)

LLMClientFactory = Callable[[SecretsConfig], LLMClient]
TriageClientFactory = Callable[[SecretsConfig, CandidateProfile], TriageClient | None]
HTTPClientFactory = Callable[[], httpx.Client | None]
TelegramChannelFactory = Callable[[SecretsConfig, DeliveryStore], DeliveryChannel]
NowFactory = Callable[[], datetime]

_PENDING_COMMIT_FILENAME = ".pending_ledger_commit.json"
_DEFAULT_LINKEDIN_STAGING_PATH = Path("state/linkedin_candidates.json")


def _default_llm_client_factory(secrets: SecretsConfig) -> LLMClient:
    return OpenAICompatClient.from_secrets(secrets)


def _default_triage_client_factory(
    secrets: SecretsConfig,
    profile: CandidateProfile,
) -> TriageClient | None:
    if not secrets.has_jev:
        return None
    return OpenRouterJevClient.from_secrets(
        secrets,
        profile_model=profile.jev.model,
    )


def _default_telegram_channel_factory(
    secrets: SecretsConfig,
    store: DeliveryStore,
) -> DeliveryChannel:
    return TelegramDeliveryChannel.from_secrets(secrets, store=store)


def _default_network_http_client_factory() -> httpx.Client:
    return httpx.Client(timeout=10.0, follow_redirects=False)


def _default_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class RuntimeFactories:
    """Injectable runtime factories for LLM, Jev triage, HTTP, Telegram, and clock dependencies."""

    llm_client_factory: LLMClientFactory = _default_llm_client_factory
    triage_client_factory: TriageClientFactory = _default_triage_client_factory
    discovery_http_client_factory: HTTPClientFactory = lambda: None
    extraction_http_client_factory: HTTPClientFactory = lambda: None
    telegram_channel_factory: TelegramChannelFactory = _default_telegram_channel_factory
    network_http_client_factory: Callable[[], httpx.Client] = _default_network_http_client_factory
    jev_probe_transport_factory: Callable[[], httpx.BaseTransport | None] = lambda: None
    now_fn: NowFactory = _default_now


def _atomic_write_text(path: Path, content: str, *, fsync_dir: bool = False) -> Path:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = parent.resolve()
    target_path = resolved_parent / path.name

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved_parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        if fsync_dir:
            _fsync_directory(resolved_parent)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _unlink_durable(path: Path) -> None:
    parent = path.parent.resolve()
    path.unlink(missing_ok=True)
    _fsync_directory(parent)


def _close_if_closable(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _ledger_lock_path(ledger_path: Path) -> Path:
    return ledger_path.parent / f".{ledger_path.name}.lock"


def _pending_commit_path(ledger_path: Path) -> Path:
    return ledger_path.parent / _PENDING_COMMIT_FILENAME


def _load_ledger_strict(ledger_path: Path, legacy_seen_path: Path) -> dict[str, Any]:
    """Load and validate every jobs.json record strictly; initialize only if absent."""
    try:
        raw_text = ledger_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return load_ledger(ledger_path, legacy_seen_path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"failed to read ledger at {ledger_path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"ledger at {ledger_path} contains malformed JSON (refusing to overwrite): {exc}"
        ) from exc

    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise ValueError(
            f"ledger at {ledger_path} must be a JSON object with a 'jobs' mapping "
            "(refusing to overwrite)"
        )

    for key, entry in data["jobs"].items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"ledger at {ledger_path} has non-object entry for {key!r} (refusing to overwrite)"
            )
        try:
            LedgerRecord.model_validate(entry)
        except ValidationError as exc:
            raise ValueError(
                f"ledger at {ledger_path} has invalid record for {key!r} "
                f"(refusing to overwrite): {exc}"
            ) from exc

    return data


def _reconcile_pending_commit_unlocked(
    store: DeliveryStore,
    ledger_path: Path,
    legacy_seen_path: Path,
) -> None:
    """Apply any interrupted journaled outbox+ledger commit while holding the ledger lock."""
    journal_path = _pending_commit_path(ledger_path)
    if not journal_path.exists():
        return

    raw_journal = json.loads(journal_path.read_text(encoding="utf-8"))
    if not isinstance(raw_journal, dict):
        _fsync_directory(ledger_path.parent.resolve())
        _unlink_durable(journal_path)
        return

    raw_record = raw_journal.get("record")
    if isinstance(raw_record, dict):
        record = DeliveryRecord.model_validate(raw_record)
        if store.get(record.delivery_id) is None:
            store.upsert(record)

    pending_entries = raw_journal.get("entries")
    expected_prior_hashes = raw_journal.get("expected_prior_hashes")
    removed_keys = raw_journal.get("removed_keys")
    if not isinstance(expected_prior_hashes, dict):
        expected_prior_hashes = {}
    if not isinstance(removed_keys, dict):
        removed_keys = {}

    if isinstance(pending_entries, dict) or removed_keys:
        ledger = _load_ledger_strict(ledger_path, legacy_seen_path)
        jobs = ledger.setdefault("jobs", {})
        changed = False
        # 1. Apply pending / replacement entries FIRST (including merging alias metadata
        #    onto an already-reported same-hash entry) before deleting any superseded alias.
        if isinstance(pending_entries, dict):
            for key, entry in pending_entries.items():
                if not isinstance(entry, dict):
                    continue
                existing = jobs.get(key)
                new_hash = entry.get("content_hash")
                prior_hash = expected_prior_hashes.get(key)
                if existing is None:
                    jobs[key] = entry
                    changed = True
                elif existing.get("status") == "reported" and existing.get("content_hash") == new_hash:
                    # Preserve reported status while merging any learned aliases/history.
                    merged_alts = sorted(
                        set(existing.get("alternate_urls") or ())
                        | set(entry.get("alternate_urls") or ())
                    )
                    if merged_alts != list(existing.get("alternate_urls") or ()):
                        existing["alternate_urls"] = merged_alts
                        changed = True
                    if entry.get("first_seen") and (
                        not existing.get("first_seen")
                        or entry["first_seen"] < existing["first_seen"]
                    ):
                        existing["first_seen"] = entry["first_seen"]
                        changed = True
                elif (
                    existing.get("status") != "pending_delivery"
                    and (prior_hash is None or existing.get("content_hash") == prior_hash)
                ):
                    jobs[key] = entry
                    changed = True

        # 2. Remove superseded alias keys ONLY AFTER their replacement exists in jobs.
        removed_targets = raw_journal.get("removed_targets")
        if not isinstance(removed_targets, dict):
            removed_targets = {}
        for rem_key, expected_rem_hash in removed_keys.items():
            target_key = removed_targets.get(rem_key)
            if target_key is not None and target_key not in jobs:
                continue
            existing_rem = jobs.get(rem_key)
            if isinstance(existing_rem, dict) and (
                expected_rem_hash is None or existing_rem.get("content_hash") == expected_rem_hash
            ):
                jobs.pop(rem_key, None)
                changed = True

        if changed or not ledger_path.exists():
            save_ledger(ledger_path, ledger)

    # Always fsync the ledger parent directory before unlinking the journal (including
    # record-only journals or already-saved ledgers) so any prior replacement is durable.
    _fsync_directory(ledger_path.parent.resolve())
    _unlink_durable(journal_path)


def _resolve_linkedin_base_dir(
    sources_cfg: SourcesConfig,
    state_dir: Path,
    cwd: Path | None = None,
) -> Path:
    """Resolve base directory for relative linkedin_staging.path values.

    For the default `state/linkedin_candidates.json` path written by
    `scripts/fetch_linkedin.py`, prefers `REPO_ROOT` before the caller's
    working directory. For explicit custom relative paths, prefers `cwd`.
    """
    working_dir = cwd if cwd is not None else Path.cwd()
    raw_path = Path(sources_cfg.linkedin_staging.path).expanduser()
    if raw_path.is_absolute():
        return working_dir
    if raw_path == _DEFAULT_LINKEDIN_STAGING_PATH:
        if (REPO_ROOT / raw_path).exists():
            return REPO_ROOT
        if (working_dir / raw_path).exists():
            return working_dir
        if (state_dir / raw_path).exists():
            return state_dir
        return REPO_ROOT
    if (working_dir / raw_path).exists():
        return working_dir
    if (REPO_ROOT / raw_path).exists():
        return REPO_ROOT
    if (state_dir / raw_path).exists():
        return state_dir
    return working_dir


def _write_and_flush_terminal(cli_ctx: CLIContext, text: str) -> None:
    safe_text = _redact_secrets(text, cli_ctx.secrets)
    cli_ctx.console.file.write(safe_text + ("\n" if not safe_text.endswith("\n") else ""))
    cli_ctx.console.file.flush()


def _resolve_channel(
    channel_type: DeliveryChannelType,
    cli_ctx: CLIContext,
    store: DeliveryStore,
    factories: RuntimeFactories,
    *,
    terminal_render_fn: Callable[[str], None] | None = None,
) -> DeliveryChannel:
    if channel_type == "telegram":
        return factories.telegram_channel_factory(cli_ctx.secrets, store)
    if terminal_render_fn is not None:
        return TerminalDeliveryChannel(render_fn=terminal_render_fn, store=store)
    return TerminalDeliveryChannel(
        render_fn=lambda text: _write_and_flush_terminal(cli_ctx, text),
        store=store,
    )


def _handle_init(
    cli_ctx: CLIContext,
    options: InitOptions,
    factories: RuntimeFactories,
) -> InitResult:
    cv_path = options.cv_path
    if cv_path is None:
        if options.non_interactive:
            raise ValueError("--cv PATH is required when running with --non-interactive.")
        import questionary

        answer = questionary.path(
            "Path to your CV file (.pdf, .md, or .txt):",
            style=None if cli_ctx.plain else QUESTIONARY_STYLE,
        ).ask()
        if not answer or not str(answer).strip():
            raise ValueError("CV path is required to run onboarding.")
        cv_path = Path(str(answer).strip()).expanduser()

    llm_client = factories.llm_client_factory(cli_ctx.secrets)
    try:
        result = run_onboarding_wizard(
            cv_path,
            llm_client=llm_client,
            paths=cli_ctx.paths,
            non_interactive=options.non_interactive,
            yes=options.yes,
            accept_disclosure=options.accept_disclosure,
            primary_countries=options.countries or None,
            seniority_targets=options.seniority or None,
            delivery_channel=options.delivery,
            plain=cli_ctx.plain,
            console=cli_ctx.console,
            questionary_style=None if cli_ctx.plain else QUESTIONARY_STYLE,
        )
    finally:
        _close_if_closable(llm_client)

    return InitResult(
        profile=result.profile,
        sources=result.sources,
        profile_path=result.profile_path,
        sources_path=result.sources_path,
    )


def _handle_run(
    cli_ctx: CLIContext,
    options: RunOptions,
    factories: RuntimeFactories,
) -> RunResult:
    profile = load_profile(cli_ctx.paths.profile_path)
    sources_cfg = load_sources(cli_ctx.paths.sources_path)
    now = factories.now_fn()

    # Reconcile any interrupted prior commit and validate existing ledger strictly up front.
    if not options.dry_run:
        cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
        preflight_store = DeliveryStore(cli_ctx.paths.deliveries_path)
        with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
            _reconcile_pending_commit_unlocked(
                preflight_store,
                cli_ctx.paths.ledger_path,
                cli_ctx.paths.legacy_seen_path,
            )
            _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)

    discovery_client = factories.discovery_http_client_factory()
    extraction_client = factories.extraction_http_client_factory()
    llm_client = factories.llm_client_factory(cli_ctx.secrets)
    effective_use_jev = profile.jev.enabled if options.use_jev is None else options.use_jev
    raw_triage_cap = (
        profile.jev.max_triage_leads if options.max_triage is None else options.max_triage
    )
    effective_max_triage = min(2000, max(0, int(raw_triage_cap)))
    if effective_max_triage == 0:
        effective_use_jev = False
    effective_broad = (
        profile.jev.broad_recall if options.broad_recall is None else options.broad_recall
    )
    discovery_profile = (
        profile.model_copy(
            update={"jev": profile.jev.model_copy(update={"broad_recall": effective_broad})}
        )
        if effective_broad != profile.jev.broad_recall
        else profile
    )
    triage_client: TriageClient | None = (
        factories.triage_client_factory(cli_ctx.secrets, discovery_profile)
        if effective_use_jev
        else None
    )
    jev_warning: str | None = None
    if effective_use_jev and triage_client is None:
        jev_warning = (
            "Jev triage was requested, but OPENROUTER_API_KEY is not configured; "
            "falling back to standard Stage A/B extraction."
        )
    linkedin_base_dir = _resolve_linkedin_base_dir(sources_cfg, cli_ctx.paths.state_dir)

    try:
        leads, attempts = discover_leads(
            discovery_profile,
            sources_cfg,
            secrets=cli_ctx.secrets,
            client=discovery_client,
            base_dir=linkedin_base_dir,
            now=now,
        )
        extraction_result = run_extraction_pipeline(
            leads,
            discovery_profile,
            llm_client,
            ledger_path=cli_ctx.paths.ledger_path,
            legacy_seen_path=cli_ctx.paths.legacy_seen_path,
            http_client=extraction_client,
            max_extractions=options.max_extractions,
            triage_client=triage_client,
            broad_recall=effective_broad,
            max_triage_leads=effective_max_triage,
        )
    finally:
        _close_if_closable(triage_client)
        _close_if_closable(llm_client)
        _close_if_closable(discovery_client)
        _close_if_closable(extraction_client)

    triage_summary: str | None = None
    if extraction_result.triage is not None:
        tr = extraction_result.triage
        triage_summary = (
            f"Discovered {extraction_result.prefilter.input_count} -> "
            f"Stage A {len(extraction_result.prefilter.shortlist)} "
            f"(pre-cap +{extraction_result.prefilter.relaxed_keyword_count} broad-recall) -> "
            f"Pass 1 {tr.pass1_calls} calls ({tr.pass1_rejected} dropped) -> "
            f"Fetched {tr.fetched_count} -> "
            f"Pass 2 {tr.pass2_calls} calls ({tr.pass2_rejected} dropped) -> "
            f"Stage B {extraction_result.llm_calls} extracted"
        )
        if tr.jev_warning:
            jev_warning = tr.jev_warning

    will_deliver = not options.dry_run and not options.no_deliver
    outbox_channel: DeliveryChannelType = (
        "terminal" if options.terminal else profile.delivery.default_channel
    )
    channel_type: DeliveryChannelType | None = outbox_channel if will_deliver else None

    store: DeliveryStore | None = None
    outbox_record: DeliveryRecord | None = None

    if options.dry_run:
        ledger = _load_ledger_strict(
            cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path
        )
        pipeline_result = run_pipeline(
            extraction_result.candidates,
            attempts,
            profile,
            ledger,
            now=now,
            strict_coverage=options.strict_coverage,
            commit_ledger=False,
            selected_status="pending_delivery",
        )
        artifact = pipeline_result.artifact
    else:
        cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
        store = DeliveryStore(cli_ctx.paths.deliveries_path)
        # Hold the shared ledger lock across reconciliation, fresh read, selection,
        # durable journal-first write, outbox upsert, ledger save + dir fsync, and
        # journal removal so crash/interruption at any point is cleanly recoverable.
        with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
            _reconcile_pending_commit_unlocked(
                store,
                cli_ctx.paths.ledger_path,
                cli_ctx.paths.legacy_seen_path,
            )
            ledger = _load_ledger_strict(
                cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path
            )
            prior_hashes = {
                url: entry.get("content_hash")
                for url, entry in ledger.get("jobs", {}).items()
                if isinstance(entry, dict)
            }
            pipeline_result = run_pipeline(
                extraction_result.candidates,
                attempts,
                profile,
                ledger,
                now=now,
                strict_coverage=options.strict_coverage,
                commit_ledger=True,
                selected_status="pending_delivery",
            )
            artifact = pipeline_result.artifact
            safe_message = _redact_secrets(artifact.message, cli_ctx.secrets)

            journal_path = _pending_commit_path(cli_ctx.paths.ledger_path)
            if will_deliver or artifact.selected_urls:
                outbox_record = build_delivery_record(
                    safe_message,
                    channel=outbox_channel,
                    selected_urls=artifact.selected_urls,
                    created_at=now.isoformat(),
                )
                current_jobs = ledger.get("jobs", {})
                pending_entries = {
                    url: current_jobs[url]
                    for url in artifact.selected_urls
                    if url in current_jobs
                }
                removed_keys: dict[str, Any] = {}
                removed_targets: dict[str, str] = {}
                for proc in pipeline_result.processed:
                    final_url = proc.get("url")
                    if not isinstance(final_url, str) or final_url not in current_jobs:
                        continue
                    for prev_key in proc.get("_previous_keys", ()):
                        if (
                            isinstance(prev_key, str)
                            and prev_key != final_url
                            and prev_key in prior_hashes
                            and prev_key not in current_jobs
                        ):
                            pending_entries[final_url] = current_jobs[final_url]
                            removed_keys[prev_key] = prior_hashes[prev_key]
                            removed_targets[prev_key] = final_url
                expected_prior = {
                    url: prior_hashes.get(url)
                    for url in pending_entries
                }
                # 1. Persist durable journal (with complete outbox record + pending ledger entries
                #    + superseded alias removals) BEFORE exposing the outbox record in deliveries.json.
                _atomic_write_text(
                    journal_path,
                    json.dumps(
                        {
                            "record": outbox_record.model_dump(mode="json"),
                            "entries": pending_entries,
                            "expected_prior_hashes": expected_prior,
                            "removed_keys": removed_keys,
                            "removed_targets": removed_targets,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    fsync_dir=True,
                )
                # 2. Persist outbox record idempotently by delivery_id.
                store.upsert(outbox_record)

            # 3. Persist ledger durably (including parent dir fsync), then durably unlink journal.
            save_ledger(cli_ctx.paths.ledger_path, ledger)
            _fsync_directory(cli_ctx.paths.ledger_path.parent.resolve())
            if journal_path.exists():
                _unlink_durable(journal_path)

            _atomic_write_text(cli_ctx.paths.last_digest_path, safe_message + "\n")
            _atomic_write_text(
                cli_ctx.paths.source_health_path,
                json.dumps(
                    {
                        "generated_at": now.isoformat(),
                        "sources": [attempt.model_dump(mode="json") for attempt in attempts],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )

    delivery_result: DeliveryResult | None = None
    rendered_terminal = False
    if will_deliver and channel_type is not None and store is not None and outbox_record is not None:
        if channel_type == "terminal":
            rendered_terminal = True

            def _render_terminal_digest(text: str) -> None:
                if cli_ctx.plain:
                    _write_and_flush_terminal(cli_ctx, text)
                else:
                    safe_artifact = _sanitize_artifact(artifact, cli_ctx.secrets)
                    render_job_cards(
                        cli_ctx.console,
                        safe_artifact.selected_jobs,
                        profile=profile,
                        plain=False,
                        plain_digest_text=_redact_secrets(text, cli_ctx.secrets),
                    )
                    cli_ctx.console.file.flush()

            channel = _resolve_channel(
                channel_type,
                cli_ctx,
                store,
                factories,
                terminal_render_fn=_render_terminal_digest,
            )
        else:
            channel = _resolve_channel(channel_type, cli_ctx, store, factories)

        delivery_result = store.deliver_record(
            outbox_record,
            channel,
            ledger_path=cli_ctx.paths.ledger_path,
            now=now,
        )

    return RunResult(
        artifact=artifact,
        profile=profile,
        delivery_result=delivery_result,
        dry_run=options.dry_run,
        delivered_via=channel_type,
        rendered_terminal=rendered_terminal,
        triage_summary=triage_summary,
        jev_warning=jev_warning,
    )


def _handle_deliver(
    cli_ctx: CLIContext,
    options: DeliverOptions,
    factories: RuntimeFactories,
) -> DeliveryResult:
    store = DeliveryStore(cli_ctx.paths.deliveries_path)
    now = factories.now_fn()

    if options.latest:
        # Require a valid profile so a broken config never redirects a local digest to Telegram,
        # and validate against the profile's configured max_digest_chars limit.
        # Pass selected_urls=() so replay records never promote pending jobs even if retried later.
        profile = load_profile(cli_ctx.paths.profile_path)
        digest_path = cli_ctx.paths.last_digest_path
        if not digest_path.is_file():
            raise ValueError(f"No saved digest found at {digest_path}. Run `job-crawler run` first.")
        digest_text = _redact_secrets(
            digest_path.read_text(encoding="utf-8").strip(),
            cli_ctx.secrets,
        )
        if not digest_text:
            raise ValueError(f"Saved digest at {digest_path} is empty.")
        validate_digest(digest_text, max_chars=profile.limits.max_digest_chars)

        channel_type = profile.delivery.default_channel
        record = store.create_record(
            digest_text,
            channel=channel_type,
            selected_urls=(),
            created_at=now.isoformat(),
        )
        channel = _resolve_channel(channel_type, cli_ctx, store, factories)
        return store.deliver_record(
            record,
            channel,
            ledger_path=None,
            now=now,
        )

    # Reconcile any interrupted journaled commit, select retry target, and validate ledger
    # strictly under the shared ledger lock before releasing the lock to send.
    cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
    with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
        _reconcile_pending_commit_unlocked(
            store,
            cli_ctx.paths.ledger_path,
            cli_ctx.paths.legacy_seen_path,
        )
        pending = store.list_pending()
        if not pending:
            raise ValueError("No pending or partially sent deliveries found to retry.")
        target = pending[-1]
        if target.selected_urls:
            _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)

    channel = _resolve_channel(target.channel, cli_ctx, store, factories)
    return store.deliver_record(
        target,
        channel,
        ledger_path=cli_ctx.paths.ledger_path if target.selected_urls else None,
        now=now,
    )


def _handle_doctor_network(
    cli_ctx: CLIContext,
    _profile: CandidateProfile | None,
    sources: SourcesConfig | None,
    factories: RuntimeFactories,
) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    client = factories.network_http_client_factory()
    try:
        if cli_ctx.secrets.has_llm:
            try:
                effective_base = _resolve_effective_base_url(
                    cli_ctx.secrets.effective_llm_base_url()
                )
                clean_base, basic_auth = _validate_and_split_base_url(effective_base)
            except Exception:
                checks.append(
                    DoctorCheck("Network: LLM", "error", "Invalid OPENAI_BASE_URL configuration")
                )
            else:
                try:
                    req_kwargs: dict[str, Any] = {
                        "headers": {
                            "Authorization": f"Bearer {cli_ctx.secrets.effective_llm_api_key()}"
                        }
                    }
                    if basic_auth is not None:
                        req_kwargs["auth"] = httpx.BasicAuth(basic_auth[0], basic_auth[1])
                    resp = client.get(f"{clean_base.rstrip('/')}/models", **req_kwargs)
                    if resp.status_code == 200:
                        checks.append(
                            DoctorCheck("Network: LLM", "ok", f"Reachable (HTTP {resp.status_code})")
                        )
                    elif resp.status_code in {401, 403}:
                        checks.append(
                            DoctorCheck(
                                "Network: LLM",
                                "error",
                                f"Authentication rejected (HTTP {resp.status_code})",
                            )
                        )
                    else:
                        checks.append(
                            DoctorCheck(
                                "Network: LLM",
                                "warn",
                                f"Responded with HTTP {resp.status_code}",
                            )
                        )
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    checks.append(
                        DoctorCheck("Network: LLM", "error", f"Connection failed: {type(exc).__name__}")
                    )

        if cli_ctx.secrets.has_jev:
            from job_crawler.llm.jev_client import (
                JevAuthenticationError,
                JevError,
                _parse_noul_answer,
                _validate_jev_api_url,
            )
            from job_crawler.llm.openai_client import LLMResponseError

            raw_jev_url = cli_ctx.secrets.effective_jev_api_url()
            try:
                _validate_jev_api_url(raw_jev_url)
            except JevError:
                checks.append(
                    DoctorCheck("Network: Jev (OpenRouter)", "error", "Invalid JEV_API_URL configuration")
                )
            else:
                probe_model = cli_ctx.secrets.effective_jev_model(
                    _profile.jev.model if _profile is not None else None
                )
                probe_transport = factories.jev_probe_transport_factory()
                try:
                    with OpenRouterJevClient(
                        api_key=cli_ctx.secrets.effective_jev_api_key(),
                        api_url=raw_jev_url,
                        model=probe_model,
                        timeout=10.0,
                        max_retries=0,
                        transport=probe_transport,
                    ) as jev_probe:
                        answers = jev_probe.decide(
                            state="Junior Python ML Engineer",
                            questions={
                                "ping": {
                                    "type": "noul",
                                    "instructions": "Is this a technical role?",
                                }
                            },
                        )
                except JevAuthenticationError:
                    checks.append(
                        DoctorCheck(
                            "Network: Jev (OpenRouter)",
                            "error",
                            "Authentication rejected by Jev Decisions API",
                        )
                    )
                except LLMResponseError:
                    checks.append(
                        DoctorCheck(
                            "Network: Jev (OpenRouter)",
                            "warn",
                            "Decisions API returned invalid JSON or missing 'answers'",
                        )
                    )
                except JevError as exc:
                    checks.append(
                        DoctorCheck(
                            "Network: Jev (OpenRouter)",
                            "error",
                            _redact_secrets(str(exc), cli_ctx.secrets),
                        )
                    )
                else:
                    if _parse_noul_answer(answers, "ping") is not None:
                        checks.append(
                            DoctorCheck(
                                "Network: Jev (OpenRouter)",
                                "ok",
                                f"Decisions API reachable (HTTP 200, model={probe_model})",
                            )
                        )
                    else:
                        checks.append(
                            DoctorCheck(
                                "Network: Jev (OpenRouter)",
                                "warn",
                                "Decisions API returned HTTP 200 without a usable probe answer",
                            )
                        )

        if cli_ctx.secrets.has_telegram:
            token = cli_ctx.secrets.get_telegram_bot_token()
            install_httpx_token_redaction()
            try:
                resp = client.get(f"https://api.telegram.org/bot{token}/getMe")
                if resp.status_code == 200:
                    checks.append(DoctorCheck("Network: Telegram", "ok", "Bot API reachable (HTTP 200)"))
                elif resp.status_code in {401, 403}:
                    checks.append(
                        DoctorCheck(
                            "Network: Telegram",
                            "error",
                            f"Bot token rejected (HTTP {resp.status_code})",
                        )
                    )
                else:
                    checks.append(
                        DoctorCheck(
                            "Network: Telegram",
                            "warn",
                            f"Bot API returned HTTP {resp.status_code}",
                        )
                    )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                checks.append(
                    DoctorCheck("Network: Telegram", "error", f"Connection failed: {type(exc).__name__}")
                )

        if sources is None or sources.bindeleddet.enabled:
            try:
                resp = client.get(BINDELEDDET_API_URL, headers={"User-Agent": "job-crawler/1.0"})
                if resp.status_code == 200:
                    checks.append(DoctorCheck("Network: Bindeleddet", "ok", "API reachable (HTTP 200)"))
                else:
                    checks.append(
                        DoctorCheck("Network: Bindeleddet", "warn", f"Returned HTTP {resp.status_code}")
                    )
            except (httpx.HTTPError, OSError) as exc:
                checks.append(
                    DoctorCheck("Network: Bindeleddet", "warn", f"Unreachable: {type(exc).__name__}")
                )

        if sources is not None and sources.finn.enabled:
            try:
                resp = client.get(
                    FINN_SEARCH_URL,
                    params={"q": "developer"},
                    headers={"User-Agent": "job-crawler/1.0"},
                )
                if resp.status_code == 200:
                    _, found_state = parse_finn_search_html(resp.text)
                    if found_state:
                        checks.append(
                            DoctorCheck("Network: FINN.no", "ok", "Job search reachable (HTTP 200)")
                        )
                    else:
                        checks.append(
                            DoctorCheck(
                                "Network: FINN.no",
                                "warn",
                                "HTTP 200 without FINN search state (possible challenge page)",
                            )
                        )
                else:
                    checks.append(
                        DoctorCheck("Network: FINN.no", "warn", f"Returned HTTP {resp.status_code}")
                    )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                checks.append(
                    DoctorCheck("Network: FINN.no", "warn", f"Unreachable: {type(exc).__name__}")
                )
    finally:
        _close_if_closable(client)

    return checks


def build_default_services(factories: RuntimeFactories | None = None) -> CLIServices:
    """Build the default CLIServices container wired to real Stage 2 modules."""
    resolved = factories or RuntimeFactories()
    return CLIServices(
        init_handler=lambda ctx, opts: _handle_init(ctx, opts, resolved),
        run_handler=lambda ctx, opts: _handle_run(ctx, opts, resolved),
        deliver_handler=lambda ctx, opts: _handle_deliver(ctx, opts, resolved),
        doctor_network_checker=lambda ctx, prof, srcs: _handle_doctor_network(
            ctx, prof, srcs, resolved
        ),
    )


__all__ = [
    "HTTPClientFactory",
    "LLMClientFactory",
    "NowFactory",
    "RuntimeFactories",
    "TelegramChannelFactory",
    "TriageClientFactory",
    "build_default_services",
]
