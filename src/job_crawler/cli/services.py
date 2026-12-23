"""Concrete Stage 3 service wiring connecting PashasJobAgent CLI to all modules."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import typer
from pydantic import ValidationError

from job_crawler._common import atomic_write_text
from job_crawler.apply import (
    AssistedApplyResult, CopyClipboardFn, OpenBrowserFn, RevealFolderFn, run_assisted_apply,
)
from job_crawler.cli.app import (
    ApplyOptions, CLIContext, CLIServices, DeliverOptions, DossierInitOptions, DossierInitResult,
    InitOptions, InitResult, RunOptions, RunResult, TailorItemResult, TailorOptions,
    _redact_secrets, _sanitize_artifact,
)
from job_crawler.cli.components import DoctorCheck, render_job_cards
from job_crawler.cli.theme import QUESTIONARY_STYLE
from job_crawler.config.defaults import REPO_ROOT
from job_crawler.config.loader import load_profile, load_sources
from job_crawler.config.secrets import SecretsConfig
from job_crawler.delivery import (
    DeliveryChannel, DeliveryStore, TelegramDeliveryChannel, TerminalDeliveryChannel,
    build_delivery_record, install_httpx_token_redaction,
)
from job_crawler.delivery.store import _fsync_directory, _interprocess_lock
from job_crawler.dossier import (
    bootstrap_dossier_from_cv, load_dossier, save_dossier, validate_dossier,
)
from job_crawler.extraction import run_extraction_pipeline
from job_crawler.llm import OpenAICompatClient, OpenRouterJevClient
from job_crawler.llm.openai_client import _resolve_effective_base_url, _validate_and_split_base_url
from job_crawler.models.delivery import DeliveryChannelType, DeliveryRecord, DeliveryResult
from job_crawler.models.job import LedgerRecord
from job_crawler.models.llm import LLMClient, TriageClient
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourcesConfig
from job_crawler.onboarding import (
    DisclosureDeclinedError, build_privacy_disclosure, display_privacy_disclosure,
    extract_cv, prepare_cv_text_for_llm, run_onboarding_wizard,
)
from job_crawler.pipeline import load_ledger, run_pipeline, save_ledger, validate_digest
from job_crawler.pipeline.postings import list_posting_snapshots, load_posting_snapshot
from job_crawler.sources import BINDELEDDET_API_URL, FINN_SEARCH_URL, discover_leads, parse_finn_search_html
from job_crawler.tailor.critic import build_critic_client, build_panel_client
from job_crawler.tailor.pipeline import tailor_application_packet
from job_crawler.tracker.store import ApplicationStore

LLMClientFactory = Callable[[SecretsConfig], LLMClient]
TriageClientFactory = Callable[[SecretsConfig, CandidateProfile], TriageClient | None]
HTTPClientFactory = Callable[[], httpx.Client | None]
TelegramChannelFactory = Callable[[SecretsConfig, DeliveryStore], DeliveryChannel]
NowFactory = Callable[[], datetime]

_PENDING_COMMIT_FILENAME = ".pending_ledger_commit.json"
_DEFAULT_LINKEDIN_STAGING_PATH = Path("state/linkedin_candidates.json")


@dataclass(frozen=True)
class RuntimeFactories:
    """Injectable runtime factories for LLM, Jev triage, HTTP, Telegram, and clock dependencies."""
    llm_client_factory: LLMClientFactory = lambda secrets: OpenAICompatClient.from_secrets(secrets)
    triage_client_factory: TriageClientFactory = lambda secrets, profile: OpenRouterJevClient.from_secrets(secrets, profile_model=profile.jev.model) if secrets.has_jev else None
    critic_client_factory: LLMClientFactory = lambda secrets: build_critic_client(secrets)
    panel_client_factory: Callable[[SecretsConfig, str], LLMClient] = build_panel_client
    discovery_http_client_factory: HTTPClientFactory = lambda: None
    extraction_http_client_factory: HTTPClientFactory = lambda: None
    telegram_channel_factory: TelegramChannelFactory = lambda secrets, store: TelegramDeliveryChannel.from_secrets(secrets, store=store)
    network_http_client_factory: Callable[[], httpx.Client] = lambda: httpx.Client(timeout=10.0, follow_redirects=False)
    jev_probe_transport_factory: Callable[[], httpx.BaseTransport | None] = lambda: None
    open_browser_fn: OpenBrowserFn | None = None
    reveal_folder_fn: RevealFolderFn | None = None
    copy_clipboard_fn: CopyClipboardFn | None = None
    now_fn: NowFactory = lambda: datetime.now(timezone.utc)


def _atomic_write_text(path: Path, content: str, *, fsync_dir: bool = False) -> Path:
    return atomic_write_text(path, content, on_replaced=(lambda d: _fsync_directory(d)) if fsync_dir else None)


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
        raise ValueError(f"ledger at {ledger_path} contains malformed JSON (refusing to overwrite): {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise ValueError(f"ledger at {ledger_path} must be a JSON object with a 'jobs' mapping (refusing to overwrite)")
    for key, entry in data["jobs"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"ledger at {ledger_path} has non-object entry for {key!r} (refusing to overwrite)")
        try:
            LedgerRecord.model_validate(entry)
        except ValidationError as exc:
            raise ValueError(f"ledger at {ledger_path} has invalid record for {key!r} (refusing to overwrite): {exc}") from exc
    return data


def _reconcile_pending_commit_unlocked(store: DeliveryStore, ledger_path: Path, legacy_seen_path: Path) -> None:
    """Apply any interrupted journaled outbox+ledger commit while holding the ledger lock."""
    journal_path = _pending_commit_path(ledger_path)
    if not journal_path.exists():
        return
    raw_journal = json.loads(journal_path.read_text(encoding="utf-8"))
    if not isinstance(raw_journal, dict):
        _fsync_directory(ledger_path.parent.resolve())
        _unlink_durable(journal_path)
        return

    if isinstance(raw_rec := raw_journal.get("record"), dict):
        record = DeliveryRecord.model_validate(raw_rec)
        if store.get(record.delivery_id) is None:
            store.upsert(record)

    pending_entries = raw_journal.get("entries")
    prior_hashes = raw_journal.get("expected_prior_hashes") if isinstance(raw_journal.get("expected_prior_hashes"), dict) else {}
    removed_keys = raw_journal.get("removed_keys") if isinstance(raw_journal.get("removed_keys"), dict) else {}

    if isinstance(pending_entries, dict) or removed_keys:
        ledger = _load_ledger_strict(ledger_path, legacy_seen_path)
        jobs = ledger.setdefault("jobs", {})
        changed = False
        if isinstance(pending_entries, dict):
            for key, entry in pending_entries.items():
                if not isinstance(entry, dict):
                    continue
                existing, new_hash, prior_hash = jobs.get(key), entry.get("content_hash"), prior_hashes.get(key)
                if existing is None:
                    jobs[key], changed = entry, True
                elif existing.get("status") == "reported" and existing.get("content_hash") == new_hash:
                    merged_alts = sorted(set(existing.get("alternate_urls") or ()) | set(entry.get("alternate_urls") or ()))
                    if merged_alts != list(existing.get("alternate_urls") or ()):
                        existing["alternate_urls"], changed = merged_alts, True
                    if entry.get("first_seen") and (not existing.get("first_seen") or entry["first_seen"] < existing["first_seen"]):
                        existing["first_seen"], changed = entry["first_seen"], True
                elif existing.get("status") != "pending_delivery" and (prior_hash is None or existing.get("content_hash") == prior_hash):
                    jobs[key], changed = entry, True

        removed_targets = raw_journal.get("removed_targets") if isinstance(raw_journal.get("removed_targets"), dict) else {}
        for rem_key, exp_hash in removed_keys.items():
            if (target_key := removed_targets.get(rem_key)) is not None and target_key not in jobs:
                continue
            existing_rem = jobs.get(rem_key)
            if isinstance(existing_rem, dict) and (exp_hash is None or existing_rem.get("content_hash") == exp_hash):
                jobs.pop(rem_key, None)
                changed = True
        if changed or not ledger_path.exists():
            save_ledger(ledger_path, ledger)

    _fsync_directory(ledger_path.parent.resolve())
    _unlink_durable(journal_path)


def _resolve_linkedin_base_dir(sources_cfg: SourcesConfig, state_dir: Path, cwd: Path | None = None) -> Path:
    working_dir = cwd if cwd is not None else Path.cwd()
    raw_path = Path(sources_cfg.linkedin_staging.path).expanduser()
    if raw_path.is_absolute():
        return working_dir
    order = (REPO_ROOT, working_dir, state_dir) if raw_path == _DEFAULT_LINKEDIN_STAGING_PATH else (working_dir, REPO_ROOT, state_dir)
    for base in order:
        if (base / raw_path).exists():
            return base
    return order[0]


def _write_and_flush_terminal(cli_ctx: CLIContext, text: str) -> None:
    safe = _redact_secrets(text, cli_ctx.secrets)
    cli_ctx.console.file.write(safe + ("" if safe.endswith("\n") else "\n"))
    cli_ctx.console.file.flush()


def _resolve_channel(
    channel_type: DeliveryChannelType, cli_ctx: CLIContext, store: DeliveryStore,
    factories: RuntimeFactories, *, terminal_render_fn: Callable[[str], None] | None = None,
) -> DeliveryChannel:
    if channel_type == "telegram":
        return factories.telegram_channel_factory(cli_ctx.secrets, store)
    return TerminalDeliveryChannel(
        render_fn=terminal_render_fn or (lambda text: _write_and_flush_terminal(cli_ctx, text)), store=store,
    )


def _handle_init(cli_ctx: CLIContext, options: InitOptions, factories: RuntimeFactories) -> InitResult:
    cv_path = options.cv_path
    if cv_path is None:
        if options.non_interactive:
            raise ValueError("--cv PATH is required when running with --non-interactive.")
        import questionary
        answer = questionary.path("Path to your CV file (.pdf, .md, or .txt):", style=None if cli_ctx.plain else QUESTIONARY_STYLE).ask()
        if not answer or not str(answer).strip():
            raise ValueError("CV path is required to run onboarding.")
        cv_path = Path(str(answer).strip()).expanduser()

    llm_client = factories.llm_client_factory(cli_ctx.secrets)
    try:
        res = run_onboarding_wizard(
            cv_path, llm_client=llm_client, paths=cli_ctx.paths, non_interactive=options.non_interactive,
            yes=options.yes, accept_disclosure=options.accept_disclosure,
            primary_countries=options.countries or None, seniority_targets=options.seniority or None,
            delivery_channel=options.delivery, plain=cli_ctx.plain, console=cli_ctx.console,
            questionary_style=None if cli_ctx.plain else QUESTIONARY_STYLE,
        )
    finally:
        _close_if_closable(llm_client)
    return InitResult(profile=res.profile, sources=res.sources, profile_path=res.profile_path, sources_path=res.sources_path)


def _handle_run(cli_ctx: CLIContext, options: RunOptions, factories: RuntimeFactories) -> RunResult:
    profile = load_profile(cli_ctx.paths.profile_path)
    sources_cfg = load_sources(cli_ctx.paths.sources_path)
    now = factories.now_fn()

    if not options.dry_run:
        cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
        preflight_store = DeliveryStore(cli_ctx.paths.deliveries_path)
        with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
            _reconcile_pending_commit_unlocked(preflight_store, cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
            _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)

    discovery_client = factories.discovery_http_client_factory()
    extraction_client = factories.extraction_http_client_factory()
    llm_client = factories.llm_client_factory(cli_ctx.secrets)

    eff_max_triage = min(2000, max(0, int(profile.jev.max_triage_leads if options.max_triage is None else options.max_triage)))
    eff_use_jev = (profile.jev.enabled if options.use_jev is None else options.use_jev) and eff_max_triage > 0
    eff_broad = profile.jev.broad_recall if options.broad_recall is None else options.broad_recall
    disc_profile = (
        profile.model_copy(update={"jev": profile.jev.model_copy(update={"broad_recall": eff_broad})})
        if eff_broad != profile.jev.broad_recall
        else profile
    )
    triage_client = factories.triage_client_factory(cli_ctx.secrets, disc_profile) if eff_use_jev else None
    jev_warning = (
        "Jev triage was requested, but OPENROUTER_API_KEY is not configured; falling back to standard Stage A/B extraction."
        if eff_use_jev and triage_client is None
        else None
    )

    try:
        leads, attempts = discover_leads(
            disc_profile, sources_cfg, secrets=cli_ctx.secrets, client=discovery_client,
            base_dir=_resolve_linkedin_base_dir(sources_cfg, cli_ctx.paths.state_dir), now=now,
        )
        extraction = run_extraction_pipeline(
            leads, disc_profile, llm_client,
            ledger_path=cli_ctx.paths.ledger_path, legacy_seen_path=cli_ctx.paths.legacy_seen_path,
            http_client=extraction_client, max_extractions=options.max_extractions,
            triage_client=triage_client, broad_recall=eff_broad, max_triage_leads=eff_max_triage,
            now=now,
        )
    finally:
        for res in (triage_client, llm_client, discovery_client, extraction_client):
            _close_if_closable(res)

    triage_summary: str | None = None
    if (tr := extraction.triage) is not None:
        triage_summary = (
            f"Discovered {extraction.prefilter.input_count} -> Stage A {len(extraction.prefilter.shortlist)} "
            f"(pre-cap +{extraction.prefilter.relaxed_keyword_count} broad-recall) -> "
            f"Pass 1 {tr.pass1_calls} calls ({tr.pass1_rejected} dropped) -> Fetched {tr.fetched_count} -> "
            f"Pass 2 {tr.pass2_calls} calls ({tr.pass2_rejected} dropped) -> Stage B {extraction.llm_calls} extracted"
        )
        if tr.jev_warning:
            jev_warning = tr.jev_warning

    will_deliver = not options.dry_run and not options.no_deliver
    outbox_channel: DeliveryChannelType = "terminal" if options.terminal else profile.delivery.default_channel
    channel_type: DeliveryChannelType | None = outbox_channel if will_deliver else None
    store: DeliveryStore | None = None
    outbox_record: DeliveryRecord | None = None

    if options.dry_run:
        ledger = _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
        artifact = run_pipeline(
            extraction.candidates, attempts, profile, ledger, now=now,
            strict_coverage=options.strict_coverage, commit_ledger=False, selected_status="pending_delivery",
        ).artifact
    else:
        cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
        store = DeliveryStore(cli_ctx.paths.deliveries_path)
        with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
            _reconcile_pending_commit_unlocked(store, cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
            ledger = _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
            prior_hashes = {u: e.get("content_hash") for u, e in ledger.get("jobs", {}).items() if isinstance(e, dict)}
            pipe_res = run_pipeline(
                extraction.candidates, attempts, profile, ledger, now=now,
                strict_coverage=options.strict_coverage, commit_ledger=True, selected_status="pending_delivery",
                postings_dir=cli_ctx.paths.postings_dir,
            )
            artifact = pipe_res.artifact
            safe_msg = _redact_secrets(artifact.message, cli_ctx.secrets)
            journal_path = _pending_commit_path(cli_ctx.paths.ledger_path)

            if will_deliver or artifact.selected_urls:
                outbox_record = build_delivery_record(safe_msg, channel=outbox_channel, selected_urls=artifact.selected_urls, created_at=now.isoformat())
                cur_jobs = ledger.get("jobs", {})
                pending_entries = {u: cur_jobs[u] for u in artifact.selected_urls if u in cur_jobs}
                removed_keys: dict[str, Any] = {}
                removed_targets: dict[str, str] = {}
                for proc in pipe_res.processed:
                    final_url = proc.get("url")
                    if not isinstance(final_url, str) or final_url not in cur_jobs:
                        continue
                    for prev_key in proc.get("_previous_keys", ()):
                        if isinstance(prev_key, str) and prev_key != final_url and prev_key in prior_hashes and prev_key not in cur_jobs:
                            pending_entries[final_url] = cur_jobs[final_url]
                            removed_keys[prev_key] = prior_hashes[prev_key]
                            removed_targets[prev_key] = final_url
                _atomic_write_text(
                    journal_path,
                    json.dumps({
                        "record": outbox_record.model_dump(mode="json"), "entries": pending_entries,
                        "expected_prior_hashes": {u: prior_hashes.get(u) for u in pending_entries},
                        "removed_keys": removed_keys, "removed_targets": removed_targets,
                    }, indent=2, ensure_ascii=False) + "\n",
                    fsync_dir=True,
                )
                store.upsert(outbox_record)

            save_ledger(cli_ctx.paths.ledger_path, ledger)
            _fsync_directory(cli_ctx.paths.ledger_path.parent.resolve())
            if journal_path.exists():
                _unlink_durable(journal_path)
            _atomic_write_text(cli_ctx.paths.last_digest_path, safe_msg + "\n")
            _atomic_write_text(
                cli_ctx.paths.source_health_path,
                json.dumps({"generated_at": now.isoformat(), "sources": [a.model_dump(mode="json") for a in attempts]}, indent=2, ensure_ascii=False) + "\n",
            )

    delivery_result: DeliveryResult | None = None
    rendered_terminal = False
    if will_deliver and channel_type is not None and store is not None and outbox_record is not None:
        render_fn: Callable[[str], None] | None = None
        if channel_type == "terminal":
            rendered_terminal = True
            def render_fn(text: str) -> None:
                if cli_ctx.plain:
                    _write_and_flush_terminal(cli_ctx, text)
                else:
                    render_job_cards(
                        cli_ctx.console, _sanitize_artifact(artifact, cli_ctx.secrets).selected_jobs,
                        profile=profile, plain=False, plain_digest_text=_redact_secrets(text, cli_ctx.secrets),
                    )
                    cli_ctx.console.file.flush()
        channel = _resolve_channel(channel_type, cli_ctx, store, factories, terminal_render_fn=render_fn)
        delivery_result = store.deliver_record(outbox_record, channel, ledger_path=cli_ctx.paths.ledger_path, now=now)

    return RunResult(
        artifact=artifact, profile=profile, delivery_result=delivery_result, dry_run=options.dry_run,
        delivered_via=channel_type, rendered_terminal=rendered_terminal,
        triage_summary=triage_summary, jev_warning=jev_warning,
    )


def _handle_deliver(cli_ctx: CLIContext, options: DeliverOptions, factories: RuntimeFactories) -> DeliveryResult:
    store = DeliveryStore(cli_ctx.paths.deliveries_path)
    now = factories.now_fn()
    if options.latest:
        profile = load_profile(cli_ctx.paths.profile_path)
        digest_path = cli_ctx.paths.last_digest_path
        if not digest_path.is_file():
            raise ValueError(f"No saved digest found at {digest_path}. Run `job-crawler run` first.")
        digest_text = _redact_secrets(digest_path.read_text(encoding="utf-8").strip(), cli_ctx.secrets)
        if not digest_text:
            raise ValueError(f"Saved digest at {digest_path} is empty.")
        validate_digest(digest_text, max_chars=profile.limits.max_digest_chars)
        ch_type = profile.delivery.default_channel
        rec = store.create_record(digest_text, channel=ch_type, selected_urls=(), created_at=now.isoformat())
        return store.deliver_record(rec, _resolve_channel(ch_type, cli_ctx, store, factories), ledger_path=None, now=now)

    cli_ctx.paths.state_dir.mkdir(parents=True, exist_ok=True)
    with _interprocess_lock(_ledger_lock_path(cli_ctx.paths.ledger_path)):
        _reconcile_pending_commit_unlocked(store, cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
        pending = store.list_pending()
        if not pending:
            raise ValueError("No pending or partially sent deliveries found to retry.")
        target = pending[-1]
        if target.selected_urls:
            _load_ledger_strict(cli_ctx.paths.ledger_path, cli_ctx.paths.legacy_seen_path)
    return store.deliver_record(
        target, _resolve_channel(target.channel, cli_ctx, store, factories),
        ledger_path=cli_ctx.paths.ledger_path if target.selected_urls else None, now=now,
    )


def _handle_doctor_network(
    cli_ctx: CLIContext, _profile: CandidateProfile | None, sources: SourcesConfig | None, factories: RuntimeFactories,
) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    add = lambda n, s, d: checks.append(DoctorCheck(n, s, d))
    client = factories.network_http_client_factory()
    try:
        if cli_ctx.secrets.has_llm:
            try:
                clean_base, basic_auth = _validate_and_split_base_url(_resolve_effective_base_url(cli_ctx.secrets.effective_llm_base_url()))
            except Exception:
                add("Network: LLM", "error", "Invalid OPENAI_BASE_URL configuration")
            else:
                try:
                    kw: dict[str, Any] = {"headers": {"Authorization": f"Bearer {cli_ctx.secrets.effective_llm_api_key()}"}}
                    if basic_auth is not None:
                        kw["auth"] = httpx.BasicAuth(*basic_auth)
                    code = client.get(f"{clean_base.rstrip('/')}/models", **kw).status_code
                    add("Network: LLM", *(("ok", f"Reachable (HTTP {code})") if code == 200 else (("error", f"Authentication rejected (HTTP {code})") if code in {401, 403} else ("warn", f"Responded with HTTP {code}"))))
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    add("Network: LLM", "error", f"Connection failed: {type(exc).__name__}")

        if cli_ctx.secrets.has_jev:
            from job_crawler.llm.jev_client import JevAuthenticationError, JevError, _parse_noul_answer, _validate_jev_api_url
            from job_crawler.llm.openai_client import LLMResponseError

            raw_jev = cli_ctx.secrets.effective_jev_api_url()
            try:
                _validate_jev_api_url(raw_jev)
            except JevError:
                add("Network: Jev (OpenRouter)", "error", "Invalid JEV_API_URL configuration")
            else:
                probe_model = cli_ctx.secrets.effective_jev_model(_profile.jev.model if _profile is not None else None)
                try:
                    with OpenRouterJevClient(
                        api_key=cli_ctx.secrets.effective_jev_api_key(), api_url=raw_jev, model=probe_model,
                        timeout=10.0, max_retries=0, transport=factories.jev_probe_transport_factory(),
                    ) as jp:
                        ans = jp.decide(state="Junior Python ML Engineer", questions={"ping": {"type": "noul", "instructions": "Is this a technical role?"}})
                except JevAuthenticationError:
                    add("Network: Jev (OpenRouter)", "error", "Authentication rejected by Jev Decisions API")
                except LLMResponseError:
                    add("Network: Jev (OpenRouter)", "warn", "Decisions API returned invalid JSON or missing 'answers'")
                except JevError as exc:
                    add("Network: Jev (OpenRouter)", "error", _redact_secrets(str(exc), cli_ctx.secrets))
                else:
                    add("Network: Jev (OpenRouter)", *(("ok", f"Decisions API reachable (HTTP 200, model={probe_model})") if _parse_noul_answer(ans, "ping") is not None else ("warn", "Decisions API returned HTTP 200 without a usable probe answer")))

        if cli_ctx.secrets.has_telegram:
            install_httpx_token_redaction()
            try:
                code = client.get(f"https://api.telegram.org/bot{cli_ctx.secrets.get_telegram_bot_token()}/getMe").status_code
                add("Network: Telegram", *(("ok", "Bot API reachable (HTTP 200)") if code == 200 else (("error", f"Bot token rejected (HTTP {code})") if code in {401, 403} else ("warn", f"Bot API returned HTTP {code}"))))
            except (httpx.HTTPError, OSError, ValueError) as exc:
                add("Network: Telegram", "error", f"Connection failed: {type(exc).__name__}")

        if sources is None or sources.bindeleddet.enabled:
            try:
                code = client.get(BINDELEDDET_API_URL, headers={"User-Agent": "job-crawler/1.0"}).status_code
                add("Network: Bindeleddet", *(("ok", "API reachable (HTTP 200)") if code == 200 else ("warn", f"Returned HTTP {code}")))
            except (httpx.HTTPError, OSError) as exc:
                add("Network: Bindeleddet", "warn", f"Unreachable: {type(exc).__name__}")

        if sources is not None and sources.finn.enabled:
            try:
                r = client.get(FINN_SEARCH_URL, params={"q": "developer"}, headers={"User-Agent": "job-crawler/1.0"})
                add("Network: FINN.no", *(("warn", f"Returned HTTP {r.status_code}") if r.status_code != 200 else (("ok", "Job search reachable (HTTP 200)") if parse_finn_search_html(r.text)[1] else ("warn", "HTTP 200 without FINN search state (possible challenge page)"))))
            except (httpx.HTTPError, OSError, ValueError) as exc:
                add("Network: FINN.no", "warn", f"Unreachable: {type(exc).__name__}")
    finally:
        _close_if_closable(client)
    return checks


def _handle_dossier_init(
    cli_ctx: CLIContext, options: DossierInitOptions, factories: RuntimeFactories,
) -> DossierInitResult:
    if cli_ctx.paths.dossier_path.exists() and not options.yes:
        try:
            overwrite = typer.confirm(
                f"{cli_ctx.paths.dossier_path} already exists. Overwrite?",
                default=False,
            )
        except (typer.Abort, EOFError):
            overwrite = False
        if not overwrite:
            raise ValueError(
                f"Refusing to overwrite existing {cli_ctx.paths.dossier_path}. Pass --yes to overwrite."
            )

    extracted = extract_cv(options.cv_path)
    bounded, truncated = prepare_cv_text_for_llm(extracted.text)
    llm_client = factories.llm_client_factory(cli_ctx.secrets)
    try:
        disclosure = build_privacy_disclosure(
            extracted, llm_client, sent_char_count=len(bounded), truncated=truncated,
        )
        display_privacy_disclosure(disclosure, console=cli_ctx.console, plain=cli_ctx.plain)
        if not options.accept_disclosure:
            try:
                confirmed = typer.confirm(
                    "Send extracted CV text to the configured LLM to build dossier.yaml?",
                    default=False,
                )
            except (typer.Abort, EOFError):
                confirmed = False
            if not confirmed:
                raise DisclosureDeclinedError(
                    "Pre-LLM privacy disclosure declined. Pass --accept-disclosure to confirm non-interactively."
                )
        dossier = bootstrap_dossier_from_cv(options.cv_path, llm_client)
    finally:
        _close_if_closable(llm_client)

    saved_path = save_dossier(dossier, cli_ctx.paths.dossier_path)
    validation = validate_dossier(dossier)
    return DossierInitResult(dossier=dossier, dossier_path=saved_path, validation=validation)


def _read_true_gaps(ats_report_path: Path) -> tuple[str, ...]:
    if not ats_report_path.is_file():
        return ()
    try:
        payload = json.loads(ats_report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ()
    if not isinstance(payload, dict):
        return ()
    match_report = payload.get("match_report")
    if not isinstance(match_report, dict):
        return ()
    raw_gaps = match_report.get("true_gaps")
    if not isinstance(raw_gaps, list):
        return ()
    return tuple(str(g).strip() for g in raw_gaps if isinstance(g, str) and g.strip())


def _handle_tailor(
    cli_ctx: CLIContext, options: TailorOptions, factories: RuntimeFactories,
) -> list[TailorItemResult]:
    dossier = load_dossier(cli_ctx.paths.dossier_path)
    if options.job_id is not None:
        snap = load_posting_snapshot(options.job_id, cli_ctx.paths.postings_dir)
        if snap is None:
            raise ValueError(
                f"No cached posting snapshot found for job_id {options.job_id!r} in {cli_ctx.paths.postings_dir}."
            )
        targets = [snap]
    else:
        snapshots = list_posting_snapshots(cli_ctx.paths.postings_dir)
        if not snapshots:
            raise ValueError(
                f"No cached posting snapshots found in {cli_ctx.paths.postings_dir}. Run `job-crawler run` first."
            )
        snapshots.sort(
            key=lambda s: (s.score if s.score is not None else -1, s.saved_at, s.job_id),
            reverse=True,
        )
        limit = options.top if options.top is not None else 1
        targets = snapshots[:limit]

    now = factories.now_fn()
    store = ApplicationStore(cli_ctx.paths.applications_path)
    results: list[TailorItemResult] = []
    with ExitStack() as clients:
        llm_client = factories.llm_client_factory(cli_ctx.secrets)
        clients.callback(_close_if_closable, llm_client)
        letter_client = None
        if options.letter_model:
            letter_client = factories.panel_client_factory(cli_ctx.secrets, options.letter_model)
            clients.callback(_close_if_closable, letter_client)
        critic_client = None
        reviewers = []
        for model in options.review_models:
            reviewer = factories.panel_client_factory(cli_ctx.secrets, model)
            clients.callback(_close_if_closable, reviewer)
            reviewers.append(reviewer)
        if not reviewers and not options.no_critic:
            critic_client = factories.critic_client_factory(cli_ctx.secrets)
            clients.callback(_close_if_closable, critic_client)
        for snap in targets:
            packet = tailor_application_packet(
                dossier,
                snap,
                llm_client,
                output_root=cli_ctx.paths.packets_dir,
                critic_client=critic_client,
                tracker_store=store,
                max_rounds=options.max_rounds,
                enable_critic=not options.no_critic,
                review_notes=options.review_notes,
                case_response=options.case_response,
                reviewers=tuple(reviewers),
                letter_client=letter_client,
                target_score=options.target_score,
                now=now,
            )
            results.append(
                TailorItemResult(
                    snapshot=snap,
                    packet=packet,
                    true_gaps=_read_true_gaps(packet.ats_report_path),
                )
            )
    return results


def _handle_apply(
    cli_ctx: CLIContext, options: ApplyOptions, factories: RuntimeFactories,
) -> AssistedApplyResult:
    store = ApplicationStore(cli_ctx.paths.applications_path)
    record = store.get(options.job_id)
    if record is None:
        raise KeyError(f"No tracked application found for job_id {options.job_id!r}.")
    snap = load_posting_snapshot(record.job_id, cli_ctx.paths.postings_dir)
    effective_url = snap.apply_url if (snap is not None and snap.apply_url) else record.url
    return run_assisted_apply(
        record,
        store=store,
        apply_url=effective_url,
        open_browser_fn=factories.open_browser_fn,
        reveal_folder_fn=factories.reveal_folder_fn,
        copy_clipboard_fn=factories.copy_clipboard_fn,
        mark_submitted=options.mark_submitted,
        dry_run=options.dry_run,
        now=factories.now_fn(),
    )


def build_default_services(factories: RuntimeFactories | None = None) -> CLIServices:
    """Build the default CLIServices container wired to real Stage 2 modules."""
    resolved = factories or RuntimeFactories()
    return CLIServices(
        init_handler=lambda ctx, opts: _handle_init(ctx, opts, resolved),
        run_handler=lambda ctx, opts: _handle_run(ctx, opts, resolved),
        deliver_handler=lambda ctx, opts: _handle_deliver(ctx, opts, resolved),
        doctor_network_checker=lambda ctx, prof, srcs: _handle_doctor_network(ctx, prof, srcs, resolved),
        dossier_init_handler=lambda ctx, opts: _handle_dossier_init(ctx, opts, resolved),
        tailor_handler=lambda ctx, opts: _handle_tailor(ctx, opts, resolved),
        apply_handler=lambda ctx, opts: _handle_apply(ctx, opts, resolved),
    )


__all__ = [
    "HTTPClientFactory", "LLMClientFactory", "NowFactory", "RuntimeFactories",
    "TelegramChannelFactory", "TriageClientFactory", "build_default_services",
]
