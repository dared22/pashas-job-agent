"""Concrete service wiring connecting PashasJobAgent CLI & TUI to all modules."""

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

from job_crawler._common import (
    atomic_write_text,
    fsync_directory as _fsync_directory,
    interprocess_lock as _interprocess_lock,
)
from job_crawler.apply import (
    AssistedApplyResult,
    CopyClipboardFn,
    OpenBrowserFn,
    RevealFolderFn,
    run_assisted_apply,
)
from job_crawler.cli.app import (
    ApplyOptions,
    CLIContext,
    CLIServices,
    DeliverOptions,
    DossierInitOptions,
    DossierInitResult,
    InitOptions,
    InitResult,
    RunOptions,
    RunResult,
    TailorItemResult,
    TailorOptions,
    _redact_secrets,
    _sanitize_artifact,
)
from job_crawler.cli.components import DoctorCheck, render_job_cards
from job_crawler.cli.theme import QUESTIONARY_STYLE
from job_crawler.config import REPO_ROOT, SecretsConfig, load_profile, load_sources
from job_crawler.delivery import (
    DeliveryChannel,
    DeliveryStore,
    TelegramDeliveryChannel,
    TerminalDeliveryChannel,
    build_delivery_record,
    install_httpx_token_redaction,
)
from job_crawler.documents.ats_check import extract_pdf_text
from job_crawler.dossier import (
    bootstrap_dossier_from_cv,
    load_dossier,
    save_dossier,
    validate_dossier,
)
from job_crawler.extraction import run_extraction_pipeline
from job_crawler.llm import (
    JevAuthenticationError,
    JevError,
    LLMResponseError,
    OpenAICompatClient,
    OpenRouterJevClient,
    parse_noul_answer,
    resolve_effective_base_url,
    validate_and_split_base_url,
    validate_jev_api_url,
)
from job_crawler.models import (
    CandidateProfile,
    DeliveryChannelType,
    DeliveryRecord,
    DeliveryResult,
    LLMClient,
    LedgerRecord,
    SourcesConfig,
    TriageClient,
)
from job_crawler.onboarding import (
    DisclosureDeclinedError,
    build_privacy_disclosure,
    display_privacy_disclosure,
    extract_cv,
    prepare_cv_text_for_llm,
    run_onboarding_wizard,
)
from job_crawler.pipeline import load_ledger, run_pipeline, save_ledger, validate_digest
from job_crawler.pipeline.postings import list_posting_snapshots, load_posting_snapshot
from job_crawler.sources import (
    BINDELEDDET_API_URL,
    FINN_SEARCH_URL,
    discover_leads,
    parse_finn_search_html,
)
from job_crawler.tailor.critic import build_critic_client, build_panel_client
from job_crawler.tailor.pipeline import tailor_application_packet
from job_crawler.tracker.store import ApplicationStore

LLMClientFactory = Callable[[SecretsConfig], LLMClient]
TriageClientFactory = Callable[[SecretsConfig, CandidateProfile], TriageClient | None]
HTTPClientFactory = Callable[[], httpx.Client | None]
TelegramChannelFactory = Callable[[SecretsConfig, DeliveryStore], DeliveryChannel]
NowFactory = Callable[[], datetime]
_PENDING_FILE, _DEF_LI_PATH = ".pending_ledger_commit.json", Path("state/linkedin_candidates.json")


@dataclass(frozen=True)
class RuntimeFactories:
    llm_client_factory: LLMClientFactory = lambda s: OpenAICompatClient.from_secrets(s)
    triage_client_factory: TriageClientFactory = lambda s, p: (
        OpenRouterJevClient.from_secrets(s, profile_model=p.jev.model) if s.has_jev else None
    )
    critic_client_factory: LLMClientFactory = lambda s: build_critic_client(s)
    panel_client_factory: Callable[[SecretsConfig, str], LLMClient] = build_panel_client
    discovery_http_client_factory: HTTPClientFactory = lambda: None
    extraction_http_client_factory: HTTPClientFactory = lambda: None
    telegram_channel_factory: TelegramChannelFactory = lambda s, st: (
        TelegramDeliveryChannel.from_secrets(s, store=st)
    )
    network_http_client_factory: Callable[[], httpx.Client] = lambda: httpx.Client(
        timeout=10.0, follow_redirects=False
    )
    jev_probe_transport_factory: Callable[[], httpx.BaseTransport | None] = lambda: None
    open_browser_fn: OpenBrowserFn | None = None
    reveal_folder_fn: RevealFolderFn | None = None
    copy_clipboard_fn: CopyClipboardFn | None = None
    now_fn: NowFactory = lambda: datetime.now(timezone.utc)


def _atomic(path: Path, content: str, *, fsync_dir: bool = False) -> Path:
    return atomic_write_text(
        path, content, on_replaced=(lambda d: _fsync_directory(d)) if fsync_dir else None
    )


def _unlink_durable(path: Path) -> None:
    parent = path.parent.resolve()
    path.unlink(missing_ok=True)
    _fsync_directory(parent)


def _close_quiet(res: Any) -> None:
    if callable(c := getattr(res, "close", None)):
        try:
            c()
        except Exception:
            pass


def read_packet_files(
    packet_dir: Path, *, cover_letter_override: Path | None = None
) -> dict[str, Any]:
    resolved = packet_dir.resolve()

    def _child(rel: str | None) -> Path | None:
        if not rel or not isinstance(rel, str):
            return None
        cand = (resolved / rel).resolve()
        try:
            cand.relative_to(resolved)
            return cand if cand.is_file() else None
        except ValueError:
            return None

    def _rjson(p: Path) -> dict[str, Any] | None:
        try:
            d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
            return d if isinstance(d, dict) else None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    manifest, ats, crit = (
        _rjson(packet_dir / "manifest.json"),
        _rjson(packet_dir / "ats_report.json"),
        _rjson(packet_dir / "critic_report.json"),
    )
    try:
        cv_diff = (
            (packet_dir / "cv_diff.txt").read_text(encoding="utf-8")
            if (packet_dir / "cv_diff.txt").is_file()
            else ""
        )
    except (OSError, UnicodeDecodeError):
        cv_diff = ""
    qa_raw = _rjson(packet_dir / "qa_answers.json") or {}
    qa_answers = (
        tuple(x for x in qa_raw.get("answers", []) if isinstance(x, dict))
        if isinstance(qa_raw.get("answers", []), list)
        else ()
    )
    fmap = (
        manifest.get("files")
        if isinstance(manifest, dict) and isinstance(manifest.get("files"), dict)
        else {}
    )
    cv_pdf = _child(fmap.get("cv_pdf")) or next(iter(sorted(packet_dir.glob("*_CV.pdf"))), None)
    cl_pdf = (
        (
            cover_letter_override
            if (cover_letter_override and cover_letter_override.is_file())
            else None
        )
        or _child(fmap.get("cover_letter_pdf"))
        or next(iter(sorted(packet_dir.glob("*_CoverLetter.pdf"))), None)
    )
    cl_text = ""
    try:
        if (p := packet_dir / "cover_letter.txt").is_file():
            cl_text = p.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        pass
    if not cl_text and cl_pdf is not None:
        try:
            cl_text = extract_pdf_text(cl_pdf)[0].strip()
        except Exception:
            pass
    return {
        "manifest": manifest,
        "ats_report": ats,
        "critic_report": crit,
        "cv_diff": cv_diff,
        "qa_answers": qa_answers,
        "cover_letter_text": cl_text,
        "cv_pdf_path": cv_pdf,
        "cover_letter_pdf_path": cl_pdf,
    }


def _load_ledger_strict(ledger_path: Path, legacy_seen_path: Path) -> dict[str, Any]:
    try:
        raw = ledger_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return load_ledger(ledger_path, legacy_seen_path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"failed to read ledger at {ledger_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"ledger at {ledger_path} contains malformed JSON (refusing to overwrite): {exc}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise ValueError(
            f"ledger at {ledger_path} must be a JSON object with a 'jobs' mapping (refusing to overwrite)"
        )
    for k, e in data["jobs"].items():
        if not isinstance(e, dict):
            raise ValueError(
                f"ledger at {ledger_path} has non-object entry for {k!r} (refusing to overwrite)"
            )
        try:
            LedgerRecord.model_validate(e)
        except ValidationError as exc:
            raise ValueError(
                f"ledger at {ledger_path} has invalid record for {k!r} (refusing to overwrite): {exc}"
            ) from exc
    return data


def _reconcile_pending_commit_unlocked(
    store: DeliveryStore, ledger_path: Path, legacy_seen_path: Path
) -> None:
    jpath = ledger_path.parent / _PENDING_FILE
    if not jpath.exists():
        return
    rj = json.loads(jpath.read_text(encoding="utf-8"))
    if isinstance(rj, dict):
        if isinstance(raw_rec := rj.get("record"), dict):
            rec = DeliveryRecord.model_validate(raw_rec)
            if store.get(rec.delivery_id) is None:
                store.upsert(rec)
        pend = rj.get("entries")
        priors = (
            rj.get("expected_prior_hashes")
            if isinstance(rj.get("expected_prior_hashes"), dict)
            else {}
        )
        rems = rj.get("removed_keys") if isinstance(rj.get("removed_keys"), dict) else {}
        rem_t = rj.get("removed_targets") if isinstance(rj.get("removed_targets"), dict) else {}
        if isinstance(pend, dict) or rems:
            ledger = _load_ledger_strict(ledger_path, legacy_seen_path)
            jobs, changed = ledger.setdefault("jobs", {}), False
            if isinstance(pend, dict):
                for k, e in pend.items():
                    if not isinstance(e, dict):
                        continue
                    ex, nh, ph = jobs.get(k), e.get("content_hash"), priors.get(k)
                    if ex is None or (
                        ex.get("status") != "pending_delivery"
                        and not (ex.get("status") == "reported" and ex.get("content_hash") == nh)
                        and (ph is None or ex.get("content_hash") == ph)
                    ):
                        jobs[k], changed = e, True
                    elif ex.get("status") == "reported" and ex.get("content_hash") == nh:
                        alts = sorted(
                            set(ex.get("alternate_urls") or ()) | set(e.get("alternate_urls") or ())
                        )
                        if alts != list(ex.get("alternate_urls") or ()):
                            ex["alternate_urls"], changed = alts, True
                        if e.get("first_seen") and (
                            not ex.get("first_seen") or e["first_seen"] < ex["first_seen"]
                        ):
                            ex["first_seen"], changed = e["first_seen"], True
            for rk, eh in rems.items():
                if (tk := rem_t.get(rk)) is not None and tk not in jobs:
                    continue
                if isinstance(er := jobs.get(rk), dict) and (
                    eh is None or er.get("content_hash") == eh
                ):
                    jobs.pop(rk, None)
                    changed = True
            if changed or not ledger_path.exists():
                save_ledger(ledger_path, ledger)
    _fsync_directory(ledger_path.parent.resolve())
    _unlink_durable(jpath)


def _write_term(c: CLIContext, text: str) -> None:
    safe = _redact_secrets(text, c.secrets)
    c.console.file.write(safe + ("" if safe.endswith("\n") else "\n"))
    c.console.file.flush()


def _resolve_channel(
    ch: DeliveryChannelType,
    c: CLIContext,
    store: DeliveryStore,
    f: RuntimeFactories,
    *,
    terminal_render_fn: Callable[[str], None] | None = None,
) -> DeliveryChannel:
    return (
        f.telegram_channel_factory(c.secrets, store)
        if ch == "telegram"
        else TerminalDeliveryChannel(
            render_fn=terminal_render_fn or (lambda t: _write_term(c, t)), store=store
        )
    )


def _handle_init(c: CLIContext, opts: InitOptions, f: RuntimeFactories) -> InitResult:
    cv_path = opts.cv_path
    if cv_path is None:
        if opts.non_interactive:
            raise ValueError("--cv PATH is required when running with --non-interactive.")
        import questionary

        if (
            not (
                ans := questionary.path(
                    "Path to your CV file (.pdf, .md, or .txt):",
                    style=None if c.plain else QUESTIONARY_STYLE,
                ).ask()
            )
            or not str(ans).strip()
        ):
            raise ValueError("CV path is required to run onboarding.")
        cv_path = Path(str(ans).strip()).expanduser()
    llm = f.llm_client_factory(c.secrets)
    try:
        r = run_onboarding_wizard(
            cv_path,
            llm_client=llm,
            paths=c.paths,
            non_interactive=opts.non_interactive,
            yes=opts.yes,
            accept_disclosure=opts.accept_disclosure,
            primary_countries=opts.countries or None,
            seniority_targets=opts.seniority or None,
            delivery_channel=opts.delivery,
            plain=c.plain,
            console=c.console,
            questionary_style=None if c.plain else QUESTIONARY_STYLE,
        )
    finally:
        _close_quiet(llm)
    return InitResult(r.profile, r.sources, r.profile_path, r.sources_path)


def _handle_run(c: CLIContext, opts: RunOptions, f: RuntimeFactories) -> RunResult:
    prof, srcs, now = (
        load_profile(c.paths.profile_path),
        load_sources(c.paths.sources_path),
        f.now_fn(),
    )
    lock_p = c.paths.ledger_path.parent / f".{c.paths.ledger_path.name}.lock"
    if not opts.dry_run:
        c.paths.state_dir.mkdir(parents=True, exist_ok=True)
        with _interprocess_lock(lock_p):
            _reconcile_pending_commit_unlocked(
                DeliveryStore(c.paths.deliveries_path),
                c.paths.ledger_path,
                c.paths.legacy_seen_path,
            )
            _load_ledger_strict(c.paths.ledger_path, c.paths.legacy_seen_path)

    max_t = min(
        2000, max(0, int(prof.jev.max_triage_leads if opts.max_triage is None else opts.max_triage))
    )
    use_jev = (prof.jev.enabled if opts.use_jev is None else opts.use_jev) and max_t > 0
    broad = prof.jev.broad_recall if opts.broad_recall is None else opts.broad_recall
    dprof = (
        prof.model_copy(update={"jev": prof.jev.model_copy(update={"broad_recall": broad})})
        if broad != prof.jev.broad_recall
        else prof
    )
    li_raw = Path(srcs.linkedin_staging.path).expanduser()
    li_base = (
        Path.cwd()
        if li_raw.is_absolute()
        else next(
            (
                b
                for b in (
                    (REPO_ROOT, Path.cwd(), c.paths.state_dir)
                    if li_raw == _DEF_LI_PATH
                    else (Path.cwd(), REPO_ROOT, c.paths.state_dir)
                )
                if (b / li_raw).exists()
            ),
            REPO_ROOT if li_raw == _DEF_LI_PATH else Path.cwd(),
        )
    )

    with ExitStack() as st:
        dh, eh, llm = (
            f.discovery_http_client_factory(),
            f.extraction_http_client_factory(),
            f.llm_client_factory(c.secrets),
        )
        triage = f.triage_client_factory(c.secrets, dprof) if use_jev else None
        for r in (triage, llm, dh, eh):
            st.callback(_close_quiet, r)
        jev_warn = (
            "Jev triage was requested, but OPENROUTER_API_KEY is not configured; falling back to standard Stage A/B extraction."
            if use_jev and triage is None
            else None
        )
        leads, attempts = discover_leads(
            dprof, srcs, secrets=c.secrets, client=dh, base_dir=li_base, now=now
        )
        ext = run_extraction_pipeline(
            leads,
            dprof,
            llm,
            ledger_path=c.paths.ledger_path,
            legacy_seen_path=c.paths.legacy_seen_path,
            http_client=eh,
            max_extractions=opts.max_extractions,
            triage_client=triage,
            broad_recall=broad,
            max_triage_leads=max_t,
            now=now,
        )

    tsum = None
    if (tr := ext.triage) is not None:
        tsum = f"Discovered {ext.prefilter.input_count} -> Stage A {len(ext.prefilter.shortlist)} (pre-cap +{ext.prefilter.relaxed_keyword_count} broad-recall) -> Pass 1 {tr.pass1_calls} calls ({tr.pass1_rejected} dropped) -> Fetched {tr.fetched_count} -> Pass 2 {tr.pass2_calls} calls ({tr.pass2_rejected} dropped) -> Stage B {ext.llm_calls} extracted"
        jev_warn = tr.jev_warning or jev_warn

    will_del, out_ch = (
        (not opts.dry_run and not opts.no_deliver),
        ("terminal" if opts.terminal else prof.delivery.default_channel),
    )
    ch_type, store, out_rec = (out_ch if will_del else None), None, None

    if opts.dry_run:
        art = run_pipeline(
            ext.candidates,
            attempts,
            prof,
            _load_ledger_strict(c.paths.ledger_path, c.paths.legacy_seen_path),
            now=now,
            strict_coverage=opts.strict_coverage,
            commit_ledger=False,
            selected_status="pending_delivery",
        ).artifact
    else:
        c.paths.state_dir.mkdir(parents=True, exist_ok=True)
        store = DeliveryStore(c.paths.deliveries_path)
        with _interprocess_lock(lock_p):
            _reconcile_pending_commit_unlocked(store, c.paths.ledger_path, c.paths.legacy_seen_path)
            ledger = _load_ledger_strict(c.paths.ledger_path, c.paths.legacy_seen_path)
            priors = {
                u: e.get("content_hash")
                for u, e in ledger.get("jobs", {}).items()
                if isinstance(e, dict)
            }
            pr = run_pipeline(
                ext.candidates,
                attempts,
                prof,
                ledger,
                now=now,
                strict_coverage=opts.strict_coverage,
                commit_ledger=True,
                selected_status="pending_delivery",
                postings_dir=c.paths.postings_dir,
            )
            art, safe_msg, jpath = (
                pr.artifact,
                _redact_secrets(pr.artifact.message, c.secrets),
                c.paths.ledger_path.parent / _PENDING_FILE,
            )
            if will_del or art.selected_urls:
                out_rec = build_delivery_record(
                    safe_msg,
                    channel=out_ch,
                    selected_urls=art.selected_urls,
                    created_at=now.isoformat(),
                )
                cj = ledger.get("jobs", {})
                pend = {u: cj[u] for u in art.selected_urls if u in cj}
                rk, rt = {}, {}
                for proc in pr.processed:
                    if isinstance(fu := proc.get("url"), str) and fu in cj:
                        for pk in proc.get("_previous_keys", ()):
                            if isinstance(pk, str) and pk != fu and pk in priors and pk not in cj:
                                pend[fu], rk[pk], rt[pk] = cj[fu], priors[pk], fu
                _atomic(
                    jpath,
                    json.dumps(
                        {
                            "record": out_rec.model_dump(mode="json"),
                            "entries": pend,
                            "expected_prior_hashes": {u: priors.get(u) for u in pend},
                            "removed_keys": rk,
                            "removed_targets": rt,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    fsync_dir=True,
                )
                store.upsert(out_rec)
            save_ledger(c.paths.ledger_path, ledger)
            _fsync_directory(c.paths.ledger_path.parent.resolve())
            if jpath.exists():
                _unlink_durable(jpath)
            _atomic(c.paths.last_digest_path, safe_msg + "\n")
            _atomic(
                c.paths.source_health_path,
                json.dumps(
                    {
                        "generated_at": now.isoformat(),
                        "sources": [a.model_dump(mode="json") for a in attempts],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )

    del_res, ren_term = None, False
    if will_del and ch_type and store and out_rec:
        rfn = None
        if ch_type == "terminal":
            ren_term = True

            def rfn(text: str) -> None:
                if c.plain:
                    _write_term(c, text)
                else:
                    render_job_cards(
                        c.console,
                        _sanitize_artifact(art, c.secrets).selected_jobs,
                        profile=prof,
                        plain=False,
                        plain_digest_text=_redact_secrets(text, c.secrets),
                    )
                    c.console.file.flush()

        del_res = store.deliver_record(
            out_rec,
            _resolve_channel(ch_type, c, store, f, terminal_render_fn=rfn),
            ledger_path=c.paths.ledger_path,
            now=now,
        )
    return RunResult(art, prof, del_res, opts.dry_run, ch_type, ren_term, tsum, jev_warn)


def _handle_deliver(c: CLIContext, opts: DeliverOptions, f: RuntimeFactories) -> DeliveryResult:
    store, now = DeliveryStore(c.paths.deliveries_path), f.now_fn()
    if opts.latest:
        prof, dp = load_profile(c.paths.profile_path), c.paths.last_digest_path
        if not dp.is_file():
            raise ValueError(f"No saved digest found at {dp}. Run `job-crawler run` first.")
        if not (text := _redact_secrets(dp.read_text(encoding="utf-8").strip(), c.secrets)):
            raise ValueError(f"Saved digest at {dp} is empty.")
        validate_digest(text, max_chars=prof.limits.max_digest_chars)
        ch = prof.delivery.default_channel
        return store.deliver_record(
            store.create_record(text, channel=ch, selected_urls=(), created_at=now.isoformat()),
            _resolve_channel(ch, c, store, f),
            ledger_path=None,
            now=now,
        )
    c.paths.state_dir.mkdir(parents=True, exist_ok=True)
    with _interprocess_lock(c.paths.ledger_path.parent / f".{c.paths.ledger_path.name}.lock"):
        _reconcile_pending_commit_unlocked(store, c.paths.ledger_path, c.paths.legacy_seen_path)
        if not (pend := store.list_pending()):
            raise ValueError("No pending or partially sent deliveries found to retry.")
        tgt = pend[-1]
        if tgt.selected_urls:
            _load_ledger_strict(c.paths.ledger_path, c.paths.legacy_seen_path)
    return store.deliver_record(
        tgt,
        _resolve_channel(tgt.channel, c, store, f),
        ledger_path=c.paths.ledger_path if tgt.selected_urls else None,
        now=now,
    )


def _handle_doctor_network(
    c: CLIContext, prof: CandidateProfile | None, srcs: SourcesConfig | None, f: RuntimeFactories
) -> list[DoctorCheck]:
    checks, client = [], f.network_http_client_factory()

    def _probe(
        name: str,
        fn: Callable[[], tuple[Any, str]],
        err_lvl: Any = "error",
        err_pfx: str = "Connection failed",
    ) -> None:
        try:
            checks.append(DoctorCheck(name, *fn()))
        except (httpx.HTTPError, OSError, ValueError) as exc:
            checks.append(DoctorCheck(name, err_lvl, f"{err_pfx}: {type(exc).__name__}"))

    try:
        if c.secrets.has_llm:
            try:
                base, auth = validate_and_split_base_url(
                    resolve_effective_base_url(c.secrets.effective_llm_base_url())
                )
            except Exception:
                checks.append(
                    DoctorCheck("Network: LLM", "error", "Invalid OPENAI_BASE_URL configuration")
                )
            else:
                kw: dict[str, Any] = {
                    "headers": {"Authorization": f"Bearer {c.secrets.effective_llm_api_key()}"}
                } | ({"auth": httpx.BasicAuth(*auth)} if auth else {})
                _probe(
                    "Network: LLM",
                    lambda: (
                        ("ok", f"Reachable (HTTP {s})")
                        if (s := client.get(f"{base.rstrip('/')}/models", **kw).status_code) == 200
                        else (
                            ("error", f"Authentication rejected (HTTP {s})")
                            if s in {401, 403}
                            else ("warn", f"Responded with HTTP {s}")
                        )
                    ),
                )

        if c.secrets.has_jev:
            rj = c.secrets.effective_jev_api_url()
            try:
                validate_jev_api_url(rj)
            except JevError:
                checks.append(
                    DoctorCheck(
                        "Network: Jev (OpenRouter)", "error", "Invalid JEV_API_URL configuration"
                    )
                )
            else:
                pm = c.secrets.effective_jev_model(prof.jev.model if prof else None)
                try:
                    with OpenRouterJevClient(
                        api_key=c.secrets.effective_jev_api_key(),
                        api_url=rj,
                        model=pm,
                        timeout=10.0,
                        max_retries=0,
                        transport=f.jev_probe_transport_factory(),
                    ) as jp:
                        ans = jp.decide(
                            state="Junior Python ML Engineer",
                            questions={
                                "ping": {
                                    "type": "noul",
                                    "instructions": "Is this a technical role?",
                                }
                            },
                        )
                    checks.append(
                        DoctorCheck(
                            "Network: Jev (OpenRouter)",
                            *("ok", f"Decisions API reachable (HTTP 200, model={pm})")
                            if parse_noul_answer(ans, "ping") is not None
                            else (
                                "warn",
                                "Decisions API returned HTTP 200 without a usable probe answer",
                            ),
                        )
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
                            _redact_secrets(str(exc), c.secrets),
                        )
                    )

        if c.secrets.has_telegram:
            install_httpx_token_redaction()
            _probe(
                "Network: Telegram",
                lambda: (
                    ("ok", "Bot API reachable (HTTP 200)")
                    if (
                        s := client.get(
                            f"https://api.telegram.org/bot{c.secrets.get_telegram_bot_token()}/getMe"
                        ).status_code
                    )
                    == 200
                    else (
                        ("error", f"Bot token rejected (HTTP {s})")
                        if s in {401, 403}
                        else ("warn", f"Bot API returned HTTP {s}")
                    )
                ),
            )

        if srcs is None or srcs.bindeleddet.enabled:
            _probe(
                "Network: Bindeleddet",
                lambda: (
                    ("ok", "API reachable (HTTP 200)")
                    if (
                        s := client.get(
                            BINDELEDDET_API_URL, headers={"User-Agent": "job-crawler/1.0"}
                        ).status_code
                    )
                    == 200
                    else ("warn", f"Returned HTTP {s}")
                ),
                "warn",
                "Unreachable",
            )
        if srcs is not None and srcs.finn.enabled:
            _probe(
                "Network: FINN.no",
                lambda: (
                    ("warn", f"Returned HTTP {r.status_code}")
                    if (
                        r := client.get(
                            FINN_SEARCH_URL,
                            params={"q": "developer"},
                            headers={"User-Agent": "job-crawler/1.0"},
                        )
                    ).status_code
                    != 200
                    else (
                        ("ok", "Job search reachable (HTTP 200)")
                        if parse_finn_search_html(r.text)[1]
                        else (
                            "warn",
                            "HTTP 200 without FINN search state (possible challenge page)",
                        )
                    )
                ),
                "warn",
                "Unreachable",
            )
    finally:
        _close_quiet(client)
    return checks


def _handle_dossier_init(
    c: CLIContext, opts: DossierInitOptions, f: RuntimeFactories
) -> DossierInitResult:
    def _confirm(prompt: str) -> bool:
        try:
            return typer.confirm(prompt, default=False)
        except (typer.Abort, EOFError):
            return False

    if (
        c.paths.dossier_path.exists()
        and not opts.yes
        and not _confirm(f"{c.paths.dossier_path} already exists. Overwrite?")
    ):
        raise ValueError(
            f"Refusing to overwrite existing {c.paths.dossier_path}. Pass --yes to overwrite."
        )
    ext = extract_cv(opts.cv_path)
    bounded, trunc = prepare_cv_text_for_llm(ext.text)
    llm = f.llm_client_factory(c.secrets)
    try:
        display_privacy_disclosure(
            build_privacy_disclosure(ext, llm, sent_char_count=len(bounded), truncated=trunc),
            console=c.console,
            plain=c.plain,
        )
        if not opts.accept_disclosure and not _confirm(
            "Send extracted CV text to the configured LLM to build dossier.yaml?"
        ):
            raise DisclosureDeclinedError(
                "Pre-LLM privacy disclosure declined. Pass --accept-disclosure to confirm non-interactively."
            )
        dossier = bootstrap_dossier_from_cv(opts.cv_path, llm)
    finally:
        _close_quiet(llm)
    return DossierInitResult(
        dossier, save_dossier(dossier, c.paths.dossier_path), validate_dossier(dossier)
    )


def _handle_tailor(
    c: CLIContext, opts: TailorOptions, f: RuntimeFactories
) -> list[TailorItemResult]:
    dossier = load_dossier(c.paths.dossier_path)
    if opts.job_id is not None:
        if (snap := load_posting_snapshot(opts.job_id, c.paths.postings_dir)) is None:
            raise ValueError(
                f"No cached posting snapshot found for job_id {opts.job_id!r} in {c.paths.postings_dir}."
            )
        targets = [snap]
    else:
        if not (snaps := list_posting_snapshots(c.paths.postings_dir)):
            raise ValueError(
                f"No cached posting snapshots found in {c.paths.postings_dir}. Run `job-crawler run` first."
            )
        snaps.sort(
            key=lambda s: (s.score if s.score is not None else -1, s.saved_at, s.job_id),
            reverse=True,
        )
        targets = snaps[: (opts.top if opts.top is not None else 1)]

    now, store, results = f.now_fn(), ApplicationStore(c.paths.applications_path), []
    with ExitStack() as st:
        llm = f.llm_client_factory(c.secrets)
        letter = f.panel_client_factory(c.secrets, opts.letter_model) if opts.letter_model else None
        reviewers = [f.panel_client_factory(c.secrets, m) for m in opts.review_models]
        critic = (
            f.critic_client_factory(c.secrets) if (not reviewers and not opts.no_critic) else None
        )
        for r in (llm, letter, critic, *reviewers):
            if r is not None:
                st.callback(_close_quiet, r)
        for snap in targets:
            pkt = tailor_application_packet(
                dossier,
                snap,
                llm,
                output_root=c.paths.packets_dir,
                critic_client=critic,
                tracker_store=store,
                max_rounds=opts.max_rounds,
                enable_critic=not opts.no_critic,
                review_notes=opts.review_notes,
                case_response=opts.case_response,
                reviewers=tuple(reviewers),
                letter_client=letter,
                target_score=opts.target_score,
                now=now,
            )
            ats = read_packet_files(pkt.packet_dir)["ats_report"] or {}
            rg = (
                (ats.get("match_report") or {}).get("true_gaps")
                if isinstance(ats.get("match_report"), dict)
                else ()
            )
            results.append(
                TailorItemResult(
                    snap,
                    pkt,
                    tuple(
                        str(g).strip()
                        for g in (rg if isinstance(rg, list) else ())
                        if isinstance(g, str) and g.strip()
                    ),
                )
            )
    return results


def _handle_apply(c: CLIContext, opts: ApplyOptions, f: RuntimeFactories) -> AssistedApplyResult:
    store = ApplicationStore(c.paths.applications_path)
    if (rec := store.get(opts.job_id)) is None:
        raise KeyError(f"No tracked application found for job_id {opts.job_id!r}.")
    snap = load_posting_snapshot(rec.job_id, c.paths.postings_dir)
    return run_assisted_apply(
        rec,
        store=store,
        apply_url=snap.apply_url if (snap and snap.apply_url) else rec.url,
        open_browser_fn=f.open_browser_fn,
        reveal_folder_fn=f.reveal_folder_fn,
        copy_clipboard_fn=f.copy_clipboard_fn,
        mark_submitted=opts.mark_submitted,
        dry_run=opts.dry_run,
        now=f.now_fn(),
    )


def build_default_services(factories: RuntimeFactories | None = None) -> CLIServices:
    r = factories or RuntimeFactories()
    return CLIServices(
        init_handler=lambda c, o: _handle_init(c, o, r),
        run_handler=lambda c, o: _handle_run(c, o, r),
        deliver_handler=lambda c, o: _handle_deliver(c, o, r),
        doctor_network_checker=lambda c, p, s: _handle_doctor_network(c, p, s, r),
        dossier_init_handler=lambda c, o: _handle_dossier_init(c, o, r),
        tailor_handler=lambda c, o: _handle_tailor(c, o, r),
        apply_handler=lambda c, o: _handle_apply(c, o, r),
    )


__all__ = [
    "HTTPClientFactory",
    "LLMClientFactory",
    "NowFactory",
    "RuntimeFactories",
    "TelegramChannelFactory",
    "TriageClientFactory",
    "build_default_services",
    "read_packet_files",
]
