"""Pre-LLM privacy disclosure and interactive / non-interactive CV onboarding wizard."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import secrets as stdlib_secrets
import signal
import stat
import sys
import tempfile
import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import questionary
from pydantic import Field, field_validator, model_validator
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from job_crawler._common import interprocess_lock, strip_url_userinfo
from job_crawler.config import (
    AppPaths,
    default_sources_config,
    load_default_employer_targets,
    save_profile,
    save_sources,
)
from job_crawler.llm import DEFAULT_OPENAI_BASE_URL
from job_crawler.models import (
    ATSBoardsConfig,
    BoardTarget,
    CandidateInfo,
    CandidateProfile,
    CoverageConfig,
    CVAnalysisResult,
    DeliveryConfig,
    FrozenModel,
    GeographyConfig,
    HardGatesConfig,
    LLMClient,
    SkillSignal,
    SourcesConfig,
    SuggestedTrack,
    TrackConfig,
    normalize_country_code,
)
from job_crawler.onboarding.cv_extract import ExtractedCV, extract_cv
from job_crawler.onboarding.prompts import (
    CV_ANALYSIS_SYSTEM_PROMPT,
    MAX_CV_PROMPT_CHARS,
    build_cv_analysis_user_prompt,
    prepare_cv_text_for_llm,
)

DEFAULT_PRIMARY_COUNTRIES = ("NO", "IE", "NL", "CH")
DEFAULT_SECONDARY_COUNTRIES = ("UK",)
DEFAULT_SENIORITY_TARGETS = ("internship", "graduate", "junior")
STANDARD_SENIORITY_CHOICES = ("internship", "graduate", "junior", "mid", "senior")
VALID_DELIVERY_CHANNELS = frozenset({"terminal", "telegram"})

_SLUG_RE, _WS_RE = re.compile(r"[^a-z0-9_-]+"), re.compile(r"\s+")
_NOFOLLOW_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)


class OnboardingError(RuntimeError):
    """Base error raised during CV onboarding."""


class DisclosureDeclinedError(OnboardingError):
    """Raised when the user declines or cancels the pre-LLM privacy disclosure."""


class OnboardingCancelledError(OnboardingError):
    """Raised when the user cancels interactive onboarding."""


class _RollbackConflictError(OnboardingError):
    """Raised when a concurrent external change prevents safe rollback."""


def _norm_ev(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text)).strip().lower()


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith("M")


def _evidence_matches_cv(snippet: str, normalized_cv: str) -> bool:
    norm = _norm_ev(snippet)
    if len(norm) < 2:
        return False
    ends_word, cv_len = _is_word(norm[-1]), len(normalized_cv)
    for m in re.finditer(re.escape(norm), normalized_cv):
        s, e = m.span()
        if s > 0 and _is_word(normalized_cv[s - 1]):
            continue
        if e < cv_len:
            nxt = normalized_cv[e]
            if (ends_word and _is_word(nxt)) or (
                not ends_word
                and (
                    _is_word(nxt)
                    or nxt in "+#"
                    or (nxt == "." and e + 1 < cv_len and _is_word(normalized_cv[e + 1]))
                )
            ):
                continue
        return True
    return False


def _slugify(raw: str, fallback: str = "") -> str:
    return _SLUG_RE.sub("_", raw.strip().lower()).strip("_") or fallback


def _dedupe(values: Sequence[str]) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for item in values:
        if c := item.strip():
            seen.setdefault(c.lower(), c)
    return tuple(seen.values())


def _norm_countries(values: Sequence[str], *, exclude: Sequence[str] = ()) -> tuple[str, ...]:
    excl = {normalize_country_code(c, strict=True) for c in exclude}
    return tuple(
        dict.fromkeys(
            code for raw in values if (code := normalize_country_code(raw, strict=True)) not in excl
        )
    )


class OnboardingSuggestedTrack(FrozenModel):
    id: str
    name: str
    icon: str = "🎯"
    description: str
    cv_evidence: tuple[str, ...] = Field(..., min_length=1)
    base_points: int = Field(default=24, ge=0, le=100)
    title_keywords: tuple[str, ...] = ()
    body_keywords: tuple[str, ...] = ()
    search_queries: tuple[str, ...] = Field(..., min_length=1)
    require_priority_employer: bool = False

    @field_validator("id")
    @classmethod
    def _val_id(cls, v: str) -> str:
        if not (slug := _slugify(v)):
            raise ValueError("track id must contain at least one ASCII letter or digit")
        return slug

    @field_validator("name", "description")
    @classmethod
    def _val_nonempty(cls, v: str) -> str:
        if not (c := v.strip()):
            raise ValueError("track field must be non-empty")
        return c

    @field_validator("icon")
    @classmethod
    def _val_icon(cls, v: str) -> str:
        return v.strip() or "🎯"

    @field_validator("cv_evidence", "search_queries")
    @classmethod
    def _val_nonempty_tuple(cls, v: tuple[str, ...], info: Any) -> tuple[str, ...]:
        cleaned = _dedupe(v)
        if not cleaned or (
            info.field_name == "cv_evidence" and any(len(_norm_ev(x)) < 2 for x in cleaned)
        ):
            raise ValueError(f"{info.field_name} must contain valid non-empty items")
        return cleaned


class OnboardingCVAnalysis(FrozenModel):
    candidate_name: str | None = None
    summary: str = ""
    graduation_year: int | None = None
    inferred_skills: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    suggested_seniority: tuple[str, ...] = ()
    suggested_tracks: tuple[OnboardingSuggestedTrack, ...] = Field(..., min_length=3, max_length=6)
    suggested_skill_signals: tuple[SkillSignal, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> OnboardingCVAnalysis:
        if len({t.id for t in self.suggested_tracks}) != len(self.suggested_tracks):
            raise ValueError("duplicate suggested track id")
        return self

    def to_cv_analysis_result(self) -> CVAnalysisResult:
        return CVAnalysisResult(
            candidate_name=self.candidate_name,
            summary=self.summary,
            graduation_year=self.graduation_year,
            inferred_skills=self.inferred_skills,
            languages=self.languages,
            suggested_seniority=self.suggested_seniority,
            suggested_tracks=tuple(
                SuggestedTrack(**t.model_dump(exclude={"cv_evidence"}))
                for t in self.suggested_tracks
            ),
            suggested_skill_signals=self.suggested_skill_signals,
        )


def _grounded_analysis_model(bounded_cv_text: str) -> type[OnboardingCVAnalysis]:
    norm_cv = _norm_ev(bounded_cv_text)

    class _Grounded(OnboardingCVAnalysis):
        @model_validator(mode="after")
        def _verify_cv_evidence(self) -> _Grounded:
            for t in self.suggested_tracks:
                for snip in t.cv_evidence:
                    if not _evidence_matches_cv(snip, norm_cv):
                        raise ValueError(
                            f"track '{t.id}' cited cv_evidence {snip!r} not found in the provided CV text"
                        )
            return self

    _Grounded.__name__ = "OnboardingCVAnalysis"
    return _Grounded


@dataclass(frozen=True)
class PrivacyDisclosure:
    cv_filename: str
    char_count: int
    original_char_count: int
    truncated: bool
    endpoint: str
    model: str
    data_summary: str


@dataclass(frozen=True)
class OnboardingResult:
    profile: CandidateProfile
    sources: SourcesConfig
    profile_path: Path
    sources_path: Path
    analysis: CVAnalysisResult
    disclosure: PrivacyDisclosure


@dataclass(frozen=True)
class _BackupEntry:
    kind: Literal["absent", "file", "symlink"]
    data: bytes | None = None
    mode: int | None = None
    link_target: str | None = None


def build_privacy_disclosure(
    extracted: ExtractedCV,
    llm_client: LLMClient,
    *,
    sent_char_count: int | None = None,
    truncated: bool = False,
) -> PrivacyDisclosure:
    sent = extracted.char_count if sent_char_count is None else sent_char_count
    endpoint = strip_url_userinfo(llm_client.base_url or DEFAULT_OPENAI_BASE_URL)
    trunc = f" (truncated from {extracted.char_count:,} characters)" if truncated else ""
    summary = f"Plain text extracted from '{extracted.filename}' ({sent:,} characters{trunc}) will be sent to analyze career tracks, technical skills, languages, and seniority targets. API keys are never written to YAML config files."
    return PrivacyDisclosure(
        extracted.filename,
        sent,
        extracted.char_count,
        truncated,
        endpoint,
        llm_client.model,
        summary,
    )


def _disclosure_rows(d: PrivacyDisclosure) -> list[tuple[str, str]]:
    chars = f"{d.char_count:,}" + (
        f" (truncated from {d.original_char_count:,})" if d.truncated else ""
    )
    return [
        ("CV file", d.cv_filename),
        ("Characters", chars),
        ("Endpoint", d.endpoint),
        ("Model", d.model),
        ("Data sent", d.data_summary),
    ]


def format_privacy_disclosure(disclosure: PrivacyDisclosure) -> str:
    return "\n".join(
        [
            "Pre-LLM Privacy Disclosure",
            *(f"  {k + ':':<12}{v}" for k, v in _disclosure_rows(disclosure)),
        ]
    )


def display_privacy_disclosure(
    disclosure: PrivacyDisclosure, *, console: Console | None = None, plain: bool = False
) -> None:
    con = console or Console()
    if plain:
        con.print(format_privacy_disclosure(disclosure), markup=False)
    else:
        con.print(
            Panel(
                "\n".join(
                    f"[bold]{k}:[/bold] {escape(v)}" for k, v in _disclosure_rows(disclosure)
                ),
                title="Pre-LLM Privacy Disclosure",
                border_style="bright_magenta",
                expand=False,
            )
        )


def _normalize_skill_signals(
    analysis: CVAnalysisResult, valid_ids: set[str]
) -> tuple[SkillSignal, ...]:
    signals, seen = [], set()
    for s in analysis.suggested_skill_signals:
        lbl, terms = s.label.strip(), _dedupe(s.terms)
        if not lbl or not terms or lbl.lower() in seen:
            continue
        only = (
            tuple(sl for tid in s.only_tracks if (sl := _slugify(tid)) in valid_ids)
            if s.only_tracks
            else ()
        )
        if not (s.only_tracks and not only):
            seen.add(lbl.lower())
            signals.append(SkillSignal(label=lbl, terms=terms, points=s.points, only_tracks=only))
    if not signals and analysis.inferred_skills:
        signals = [
            SkillSignal(label=sk, terms=(sk.lower(),), points=4)
            for sk in _dedupe(analysis.inferred_skills)[:8]
        ]
    return tuple(signals)


# --- Atomic two-file commit with flock, SIGINT deferral, O_NOFOLLOW backup & rollback ---


def _validate_dest(target: Path) -> os.stat_result | None:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return None
    if stat.S_ISDIR(st.st_mode):
        raise OnboardingError(f"Cannot write configuration: destination '{target}' is a directory.")
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
        raise OnboardingError(
            f"Cannot write configuration: destination '{target}' is not a regular file or symlink."
        )
    return st


def _read_regular_nofollow(target: Path) -> tuple[os.stat_result, bytes]:
    fd = os.open(target, _NOFOLLOW_FLAGS)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fst, fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


@contextlib.contextmanager
def _defer_sigint() -> Iterator[list[bool]]:
    state = [False, False]  # [interrupted, consumed]
    if threading.current_thread() is not threading.main_thread():
        yield state
        return
    prev, active_exc = signal.getsignal(signal.SIGINT), False
    signal.signal(signal.SIGINT, lambda _s, _f: state.__setitem__(0, True))
    try:
        yield state
    except BaseException:
        active_exc = True
        raise
    finally:
        signal.signal(signal.SIGINT, prev)
        if state[0] and not state[1] and not active_exc and sys.exc_info()[0] is None:
            raise KeyboardInterrupt


def _capture_backup(target: Path) -> _BackupEntry:
    if (st := _validate_dest(target)) is None:
        return _BackupEntry("absent")
    if stat.S_ISLNK(st.st_mode):
        return _BackupEntry("symlink", link_target=os.readlink(target))
    try:
        fst, data = _read_regular_nofollow(target)
    except OSError as exc:
        raise OnboardingError(
            f"Destination '{target.name}' changed or could not be opened safely before replacing: {exc}"
        ) from exc
    if (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
        raise OnboardingError(
            f"Destination '{target.name}' changed concurrently while capturing backup."
        )
    return _BackupEntry("file", data=data, mode=fst.st_mode & 0o777)


def _matches_identity(target: Path, expected: tuple[int, int, bytes]) -> bool:
    try:
        fst, data = _read_regular_nofollow(target)
        if (fst.st_dev, fst.st_ino) != expected[:2] or hashlib.sha256(data).digest() != expected[2]:
            return False
        cur = os.lstat(target)
        return (
            stat.S_ISREG(cur.st_mode)
            and (cur.st_dev, cur.st_ino) == (fst.st_dev, fst.st_ino)
            and cur.st_size == len(data)
            and cur.st_mtime_ns == fst.st_mtime_ns
        )
    except OSError:
        return False


def _restore_backup(
    target: Path, backup: _BackupEntry, expected_id: tuple[int, int, bytes]
) -> None:
    conflict = f"Concurrent external modification detected on '{target.name}'; preserved the external file."
    if backup.kind == "absent":
        if not _matches_identity(target, expected_id):
            raise _RollbackConflictError(conflict)
        target.unlink(missing_ok=True)
        return
    tmp: Path | None = None
    try:
        if backup.kind == "symlink":
            tmp = target.parent / f".{target.name}.restore.{stdlib_secrets.token_hex(8)}.lnk"
            os.symlink(backup.link_target or "", tmp)
        else:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.restore.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp = Path(fh.name)
                fh.write(backup.data or b"")
                fh.flush()
                os.fsync(fh.fileno())
            if backup.mode is not None:
                os.chmod(tmp, backup.mode)
        if not _matches_identity(target, expected_id):
            raise _RollbackConflictError(conflict)
        os.replace(tmp, target)
    except BaseException:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
        raise


def _publish(staged: Path, dest: Path, *, allow_overwrite: bool) -> None:
    if allow_overwrite:
        os.replace(staged, dest)
        return
    try:
        os.link(staged, dest)
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP):
            raise OnboardingError(
                f"Cannot atomically publish '{dest.name}' without overwriting because the filesystem does not support hard links: {exc}"
            ) from exc
        raise


def _save_onboarding_configs(
    profile: CandidateProfile,
    sources: SourcesConfig,
    paths: AppPaths,
    *,
    require_overwrite_approval: bool = False,
    approved_overwrites: set[Path] | None = None,
    confirm_overwrite_fn: Callable[[Sequence[Path]], None] | None = None,
) -> tuple[Path, Path]:
    def _reject_dirs(targets: Sequence[Path]) -> None:
        for t in targets:
            with contextlib.suppress(FileNotFoundError):
                if stat.S_ISDIR(os.lstat(t).st_mode):
                    raise OnboardingError(
                        f"Cannot write configuration: destination '{t}' is a directory."
                    )

    _reject_dirs((paths.profile_path, paths.sources_path))
    try:
        for p in (paths.profile_path.parent, paths.sources_path.parent):
            p.mkdir(parents=True, exist_ok=True)
        prof_dir, src_dir = paths.profile_path.parent.resolve(), paths.sources_path.parent.resolve()
    except OSError as exc:
        raise OnboardingError(f"Failed to prepare config directories: {exc}") from exc

    res_prof, res_src = prof_dir / paths.profile_path.name, src_dir / paths.sources_path.name
    approved = approved_overwrites if approved_overwrites is not None else set()

    with contextlib.ExitStack() as locks:
        for d in sorted({prof_dir, src_dir}):
            locks.enter_context(interprocess_lock(d / ".job-crawler-config.lock"))
        while True:
            _reject_dirs((res_prof, res_src))
            if require_overwrite_approval and confirm_overwrite_fn is not None:
                if unapproved := [
                    t for t in (res_prof, res_src) if os.path.lexists(t) and t not in approved
                ]:
                    confirm_overwrite_fn(unapproved)
                    approved.update(unapproved)

            tok = stdlib_secrets.token_hex(8)
            st_prof, st_src = (
                prof_dir / f".{paths.profile_path.name}.{tok}.stage",
                src_dir / f".{paths.sources_path.name}.{tok}.stage",
            )
            prof_ow, src_ow = (
                (not require_overwrite_approval or res_prof in approved),
                (not require_overwrite_approval or res_src in approved),
            )
            retry_col: Path | None = None
            try:
                try:
                    save_profile(profile, st_prof)
                    save_sources(sources, st_src)
                    pst = os.lstat(st_prof)
                    pub_id = (pst.st_dev, pst.st_ino, hashlib.sha256(st_prof.read_bytes()).digest())
                except Exception as exc:
                    raise OnboardingError(
                        f"Failed to stage onboarding configuration: {exc}"
                    ) from exc

                if src_ow:
                    _validate_dest(res_src)
                prof_backup, prof_committed = (
                    (_capture_backup(res_prof) if prof_ow else _BackupEntry("absent")),
                    False,
                )
                with _defer_sigint() as sig:
                    try:
                        try:
                            _publish(st_prof, res_prof, allow_overwrite=prof_ow)
                        except FileExistsError:
                            retry_col = res_prof
                        else:
                            prof_committed = True
                            if sig[0] and not sig[1]:
                                sig[1] = True
                                raise KeyboardInterrupt
                            try:
                                if src_ow:
                                    _validate_dest(res_src)
                                _publish(st_src, res_src, allow_overwrite=src_ow)
                            except FileExistsError:
                                prof_committed = False
                                _restore_backup(res_prof, prof_backup, pub_id)
                                retry_col = res_src
                            else:
                                sig[1] = True
                    except BaseException as exc:
                        if prof_committed:
                            try:
                                _restore_backup(res_prof, prof_backup, pub_id)
                            except BaseException as r_exc:
                                if isinstance(exc, Exception):
                                    suffix = (
                                        f"and {r_exc}"
                                        if isinstance(r_exc, _RollbackConflictError)
                                        else f"and failed to restore '{paths.profile_path.name}' ({r_exc})."
                                    )
                                    raise OnboardingError(
                                        f"Failed to save '{paths.sources_path.name}' ({exc}) {suffix}"
                                    ) from exc
                                raise
                        if isinstance(exc, OnboardingError) or not isinstance(exc, Exception):
                            raise
                        raise OnboardingError(
                            f"Failed to save onboarding configuration atomically: {exc}"
                        ) from exc
            finally:
                with _defer_sigint():
                    for sf in (st_prof, st_src):
                        with contextlib.suppress(OSError):
                            sf.unlink(missing_ok=True)
                        with contextlib.suppress(OSError):
                            for orphan in sf.parent.glob(f".{sf.name}.*.tmp"):
                                with contextlib.suppress(OSError):
                                    orphan.unlink(missing_ok=True)

            if retry_col is None:
                break
            if not (require_overwrite_approval and confirm_overwrite_fn is not None):
                raise OnboardingError(
                    f"Destination '{retry_col}' appeared concurrently during save."
                )
    return paths.profile_path, paths.sources_path


# --- Interactive questionary helpers ---


def _ask(prompt_obj: Any, cancel_msg: str = "Onboarding cancelled by user.") -> Any:
    try:
        ans = prompt_obj.ask()
    except KeyboardInterrupt as exc:
        raise OnboardingCancelledError(cancel_msg) from exc
    if ans is None:
        raise OnboardingCancelledError(cancel_msg)
    return ans


def _ask_text(msg: str, default: str = "", *, style: Any | None) -> str:
    return str(
        _ask(questionary.text(msg, style=style, **({"default": default} if default != "" else {})))
    ).strip()


def _ask_csv(msg: str, defaults: Sequence[str], *, style: Any | None) -> tuple[str, ...]:
    return _dedupe(
        [
            p.strip()
            for p in _ask_text(msg, ", ".join(defaults), style=style).split(",")
            if p.strip()
        ]
    )


def _confirm_overwrite(existing: Sequence[Path], *, style: Any | None) -> None:
    msg = f"Existing configuration found ({', '.join(p.name for p in existing)}). Overwrite existing files?"
    if not _ask(
        questionary.confirm(msg, default=False, style=style),
        "Existing configuration was not overwritten.",
    ):
        raise OnboardingCancelledError("Existing configuration was not overwritten.")


def _prompt_int(
    msg: str, default: int, lo: int, hi: int, *, style: Any | None, con: Console
) -> int:
    while True:
        try:
            if lo <= (val := int(_ask_text(msg, str(default), style=style))) <= hi:
                return val
            con.print(f"Value must be between {lo} and {hi}.", markup=False)
        except ValueError:
            con.print("Please enter a valid whole number.", markup=False)


def _prompt_countries(
    msg: str,
    default: Sequence[str],
    *,
    allow_empty: bool,
    exclude: Sequence[str] = (),
    style: Any | None,
    con: Console,
) -> tuple[str, ...]:
    while True:
        if not (raw := _ask_text(msg, ", ".join(default), style=style)):
            if allow_empty:
                return ()
            con.print(
                "Please enter at least one ISO-2 country code (e.g. NO, NL, CH).", markup=False
            )
            continue
        try:
            if (
                codes := _norm_countries(
                    [p.strip() for p in raw.split(",") if p.strip()], exclude=exclude
                )
            ) or allow_empty:
                return codes
            con.print("Please enter at least one valid ISO-2 country code.", markup=False)
        except ValueError as exc:
            con.print(
                f"Invalid country code: {exc}. Use 2-letter ISO codes (e.g. NO, UK, DE).",
                markup=False,
            )


def _prompt_track_fields(
    base: TrackConfig | None, existing_ids: set[str], *, style: Any | None, con: Console
) -> TrackConfig:
    if base is None:
        while not (name := _ask_text("Custom track name (e.g. Climate ML):", style=style)):
            con.print("Track name cannot be empty.", markup=False)
        def_slug = _slugify(name, "custom_track")
        while (
            not (slug := _slugify(_ask_text("Track ID slug:", def_slug, style=style)))
            or slug in existing_ids
        ):
            con.print(f"Choose a unique non-empty track slug (not '{slug}').", markup=False)
        icon_d, desc_lbl, desc_d, tk_d, bk_d, q_d, pts_d, prio_d = (
            "🎯",
            "Short description:",
            "",
            (name.lower(),),
            (),
            (f"{name.lower()} graduate",),
            24,
            False,
        )
    else:
        slug, icon_d, desc_lbl, desc_d = base.id, base.icon, "Track description:", base.description
        name = _ask_text("Track display name:", base.name, style=style) or base.name
        tk_d, bk_d, q_d, pts_d, prio_d = (
            base.title_keywords,
            base.body_keywords,
            base.search_queries,
            base.base_points,
            base.require_priority_employer,
        )
    return TrackConfig(
        id=slug,
        name=name,
        icon=_ask_text("Track emoji icon:", icon_d, style=style) or icon_d,
        description=_ask_text(desc_lbl, desc_d, style=style),
        title_keywords=_ask_csv("Title keywords (comma-separated):", tk_d, style=style),
        body_keywords=_ask_csv("Body keywords (comma-separated):", bk_d, style=style),
        search_queries=_ask_csv("Search queries (comma-separated):", q_d, style=style),
        base_points=_prompt_int("Base track weight (0-100):", pts_d, 0, 100, style=style, con=con),
        require_priority_employer=bool(
            _ask(
                questionary.confirm(
                    "Require a priority employer for this track?", default=prio_d, style=style
                )
            )
        ),
    )


def _prompt_interactive(
    analysis: CVAnalysisResult,
    suggested: list[TrackConfig],
    prim: tuple[str, ...],
    sec: tuple[str, ...],
    cities: tuple[str, ...],
    rem: bool,
    reloc: bool | str,
    sen: tuple[str, ...],
    langs: tuple[str, ...],
    wauth: tuple[str, ...],
    delivery: Literal["terminal", "telegram"],
    *,
    style: Any | None,
    con: Console,
) -> tuple[
    tuple[TrackConfig, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    bool,
    bool | str,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    HardGatesConfig,
    SourcesConfig,
    Literal["terminal", "telegram"],
]:
    if analysis.summary.strip():
        con.print(f"Summary: {analysis.summary.strip()}", markup=False)
    by_id = {t.id: t for t in suggested}
    active = [
        by_id[tid]
        for tid in _ask(
            questionary.checkbox(
                "Select career tracks to keep:",
                choices=[
                    questionary.Choice(
                        f"{t.icon} {t.name} ({t.id}) — {t.description or 'Suggested track'}",
                        value=t.id,
                        checked=True,
                    )
                    for t in suggested
                ],
                style=style,
            )
        )
        if tid in by_id
    ]
    while True:
        if not active:
            con.print(
                "At least one career track is required. Please add a custom track.", markup=False
            )
            active.append(_prompt_track_fields(None, set(), style=style, con=con))
        act = _ask(
            questionary.select(
                f"Configured tracks ({len(active)}): what would you like to do?",
                choices=["Continue with selected tracks", "Edit a track", "Add a custom track"],
                style=style,
            )
        )
        if act == "Continue with selected tracks":
            break
        if act == "Edit a track":
            idx = int(
                _ask(
                    questionary.select(
                        "Select a track to edit:",
                        choices=[
                            questionary.Choice(f"{t.icon} {t.name} ({t.id})", value=i)
                            for i, t in enumerate(active)
                        ],
                        style=style,
                    )
                )
            )
            active[idx] = _prompt_track_fields(active[idx], set(), style=style, con=con)
        elif act == "Add a custom track":
            active.append(_prompt_track_fields(None, {t.id for t in active}, style=style, con=con))

    prim = _prompt_countries(
        "Confirm primary countries (comma-separated ISO-2 codes, e.g. NO, IE, NL, CH):",
        prim,
        allow_empty=False,
        style=style,
        con=con,
    )
    sec = _prompt_countries(
        "Confirm secondary countries (optional, comma-separated ISO-2 codes):",
        _norm_countries(sec, exclude=prim),
        allow_empty=True,
        exclude=prim,
        style=style,
        con=con,
    )
    cities = _ask_csv("Preferred cities (optional, comma-separated):", cities, style=style)
    rem = bool(
        _ask(questionary.confirm("Include remote-friendly roles?", default=rem, style=style))
    )
    while True:
        rc = _ask(
            questionary.select(
                "Relocation preference:",
                choices=[
                    questionary.Choice("Yes — open to relocation", value="yes"),
                    questionary.Choice("No — local / remote only", value="no"),
                    questionary.Choice("Conditional — enter a note", value="conditional"),
                ],
                default="conditional" if isinstance(reloc, str) else ("yes" if reloc else "no"),
                style=style,
            )
        )
        if rc in ("yes", "no"):
            reloc = rc == "yes"
            break
        if note := _ask_text(
            "Relocation note (e.g. 'EU/EEA cities only'; leave blank to choose again):",
            reloc if isinstance(reloc, str) else "",
            style=style,
        ):
            reloc = note
            break
        con.print(
            "Please enter a non-blank conditional relocation note, or select Yes/No.", markup=False
        )

    opts, def_set = list(_dedupe((*STANDARD_SENIORITY_CHOICES, *sen))), {x.lower() for x in sen}
    while not (
        sen := _dedupe(
            _ask(
                questionary.checkbox(
                    "Confirm target seniority levels:",
                    choices=[
                        questionary.Choice(o, value=o, checked=o.lower() in def_set) for o in opts
                    ],
                    style=style,
                )
            )
        )
    ):
        con.print("Select at least one seniority level.", markup=False)
    langs = _ask_csv("Confirm spoken/working languages (comma-separated):", langs, style=style)
    wauth = _ask_csv(
        "Confirm work authorization notes (optional, e.g. EU/EEA, UK):", wauth, style=style
    )
    g = HardGatesConfig()
    gsel = set(
        _ask(
            questionary.checkbox(
                "Confirm hard-gate rules:",
                choices=[
                    questionary.Choice(l, value=k, checked=getattr(g, k))
                    for l, k in (
                        (
                            "Exclude senior / staff / principal / lead titles",
                            "exclude_senior_titles",
                        ),
                        ("Exclude pure frontend roles", "exclude_pure_frontend"),
                        ("Exclude non-technical PM roles", "exclude_nontechnical_pm"),
                        ("Allow roles that require a PhD", "allow_phd_required"),
                        ("Allow roles that require security clearance", "allow_security_clearance"),
                    )
                ],
                style=style,
            )
        )
    )
    gates = HardGatesConfig(
        allow_phd_required="allow_phd_required" in gsel,
        allow_security_clearance="allow_security_clearance" in gsel,
        max_years_required=_prompt_int(
            "Maximum years of experience required to accept (hard gate):",
            g.max_years_required,
            0,
            30,
            style=style,
            con=con,
        ),
        max_stale_days=_prompt_int(
            "Maximum posting age in days to accept (hard gate, min 1):",
            g.max_stale_days,
            1,
            3650,
            style=style,
            con=con,
        ),
        exclude_senior_titles="exclude_senior_titles" in gsel,
        exclude_pure_frontend="exclude_pure_frontend" in gsel,
        exclude_nontechnical_pm="exclude_nontechnical_pm" in gsel,
    )
    st, no_def = default_sources_config(), "NO" in set(_norm_countries((*prim, *sec)))
    en = set(
        _ask(
            questionary.checkbox(
                "Confirm initial discovery sources:",
                choices=[
                    questionary.Choice(l, value=k, checked=c)
                    for l, k, c in (
                        ("Bindeleddet.no (Norway public API)", "bindeleddet", no_def),
                        ("FINN.no (Norway public job search)", "finn", no_def),
                        ("Greenhouse ATS boards", "greenhouse", st.greenhouse.enabled),
                        ("Lever ATS boards", "lever", st.lever.enabled),
                        (
                            "Brave Web Search API (requires BRAVE_API_KEY)",
                            "brave_search",
                            st.brave_search.enabled,
                        ),
                        (
                            "Agent-Reach LinkedIn staging (optional)",
                            "linkedin_staging",
                            st.linkedin_staging.enabled,
                        ),
                    )
                ],
                style=style,
            )
        )
    )
    merge_b = lambda msg, starter: tuple(
        dict.fromkeys(
            {b.slug.lower(): b for b in starter}.get(s.lower(), BoardTarget(slug=s))
            for raw in _ask_text(msg, ", ".join(b.slug for b in starter), style=style).split(",")
            if (s := raw.strip())
        )
    )
    sources = st.model_copy(
        update={
            "bindeleddet": st.bindeleddet.model_copy(update={"enabled": "bindeleddet" in en}),
            "finn": st.finn.model_copy(update={"enabled": "finn" in en}),
            "greenhouse": ATSBoardsConfig(
                enabled="greenhouse" in en,
                boards=merge_b("Greenhouse board slugs (comma-separated):", st.greenhouse.boards)
                if "greenhouse" in en
                else st.greenhouse.boards,
            ),
            "lever": ATSBoardsConfig(
                enabled="lever" in en,
                boards=merge_b("Lever board slugs (comma-separated):", st.lever.boards)
                if "lever" in en
                else st.lever.boards,
            ),
            "brave_search": st.brave_search.model_copy(update={"enabled": "brave_search" in en}),
            "linkedin_staging": st.linkedin_staging.model_copy(
                update={"enabled": "linkedin_staging" in en}
            ),
        }
    )
    sel_del = _ask(
        questionary.select(
            "Default digest delivery channel:",
            choices=[
                questionary.Choice("terminal — print digests in your terminal", value="terminal"),
                questionary.Choice(
                    "telegram — send digests via Telegram Bot API", value="telegram"
                ),
            ],
            default=delivery,
            style=style,
        )
    )
    if sel_del not in VALID_DELIVERY_CHANNELS:
        raise OnboardingError(f"Unsupported delivery channel: {sel_del!r}")
    return tuple(active), prim, sec, cities, rem, reloc, sen, langs, wauth, gates, sources, sel_del


def run_onboarding_wizard(
    cv_path: Path | str,
    *,
    llm_client: LLMClient,
    paths: AppPaths,
    non_interactive: bool = False,
    yes: bool = False,
    accept_disclosure: bool = False,
    primary_countries: Sequence[str] | None = None,
    secondary_countries: Sequence[str] | None = None,
    preferred_cities: Sequence[str] | None = None,
    remote_ok: bool | None = None,
    seniority_targets: Sequence[str] | None = None,
    languages: Sequence[str] | None = None,
    work_authorization: Sequence[str] | None = None,
    relocation: bool | str | None = None,
    delivery_channel: Literal["terminal", "telegram"] | None = None,
    include_default_employers: bool = True,
    plain: bool = False,
    console: Console | None = None,
    questionary_style: Any | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
) -> OnboardingResult:
    """Run CV extraction, pre-LLM disclosure, LLM analysis, and YAML config creation."""
    con = console or Console()
    if delivery_channel is not None and delivery_channel not in VALID_DELIVERY_CHANNELS:
        raise OnboardingError(
            f"Invalid delivery channel {delivery_channel!r}. Expected 'terminal' or 'telegram'."
        )
    val_primary = val_secondary = None
    try:
        if primary_countries is not None and not (
            val_primary := _norm_countries(primary_countries)
        ):
            raise OnboardingError("At least one primary country code is required.")
        if secondary_countries is not None:
            val_secondary = _norm_countries(secondary_countries, exclude=val_primary or ())
    except ValueError as exc:
        raise OnboardingError(
            f"Invalid {'primary' if val_primary is None and primary_countries is not None else 'secondary'} country code: {exc}"
        ) from exc
    if non_interactive:
        if not accept_disclosure:
            raise DisclosureDeclinedError(
                "Pre-LLM privacy disclosure must be accepted explicitly (pass accept_disclosure=True / --accept-disclosure in non-interactive mode)."
            )
        if not yes:
            raise OnboardingError(
                "Non-interactive onboarding requires yes=True (--yes) to confirm writing config files."
            )

    approved_overwrites: set[Path] = set()
    if not non_interactive and (
        existing := [p for p in (paths.profile_path, paths.sources_path) if os.path.lexists(p)]
    ):
        _confirm_overwrite(existing, style=questionary_style)
        approved_overwrites.update(p.parent.resolve(strict=False) / p.name for p in existing)

    extracted = extract_cv(cv_path)
    bounded_cv, truncated = prepare_cv_text_for_llm(extracted.text, max_chars=MAX_CV_PROMPT_CHARS)
    disclosure = build_privacy_disclosure(
        extracted, llm_client, sent_char_count=len(bounded_cv), truncated=truncated
    )
    display_privacy_disclosure(disclosure, console=con, plain=plain)

    if not non_interactive:
        c_prompt = f"Send extracted text from '{disclosure.cv_filename}' ({disclosure.char_count:,} chars) to {disclosure.endpoint} (model: {disclosure.model})?"
        try:
            approved = (
                bool(confirm_fn(c_prompt))
                if confirm_fn is not None
                else bool(
                    questionary.confirm(c_prompt, default=False, style=questionary_style).ask()
                )
            )
        except KeyboardInterrupt as exc:
            raise DisclosureDeclinedError(
                "Pre-LLM privacy disclosure was cancelled before contacting the LLM."
            ) from exc
        if not approved:
            raise DisclosureDeclinedError(
                "Pre-LLM privacy disclosure was declined. No CV text was sent to the LLM."
            )

    validated = llm_client.complete_json(
        system=CV_ANALYSIS_SYSTEM_PROMPT,
        user=build_cv_analysis_user_prompt(extracted.text, max_chars=MAX_CV_PROMPT_CHARS),
        response_model=_grounded_analysis_model(bounded_cv),
    )
    analysis = validated.to_cv_analysis_result()
    suggested = [
        TrackConfig(
            id=t.id,
            name=t.name,
            icon=t.icon,
            description=t.description,
            base_points=t.base_points,
            title_keywords=_dedupe(t.title_keywords),
            body_keywords=_dedupe(t.body_keywords),
            search_queries=_dedupe(t.search_queries),
            require_priority_employer=t.require_priority_employer,
        )
        for t in validated.suggested_tracks
    ]

    prim = val_primary if val_primary is not None else DEFAULT_PRIMARY_COUNTRIES
    sec = _norm_countries(
        val_secondary if val_secondary is not None else DEFAULT_SECONDARY_COUNTRIES, exclude=prim
    )
    cities = _dedupe(preferred_cities) if preferred_cities is not None else ()
    rem = True if remote_ok is None else bool(remote_ok)
    reloc: bool | str = (
        True
        if relocation is None
        else ((relocation.strip() or True) if isinstance(relocation, str) else relocation)
    )
    sen = (
        _dedupe(seniority_targets)
        if seniority_targets is not None
        else _dedupe(analysis.suggested_seniority)
    ) or DEFAULT_SENIORITY_TARGETS
    langs = (
        _dedupe(languages)
        if languages is not None
        else (_dedupe(analysis.languages) or ("English",))
    )
    wauth = _dedupe(work_authorization) if work_authorization is not None else ()
    delivery: Literal["terminal", "telegram"] = delivery_channel or "terminal"

    if non_interactive:
        tracks, gates, no_en, st = (
            tuple(suggested),
            HardGatesConfig(),
            "NO" in set(_norm_countries((*prim, *sec))),
            default_sources_config(),
        )
        sources = st.model_copy(
            update={
                "bindeleddet": st.bindeleddet.model_copy(update={"enabled": no_en}),
                "finn": st.finn.model_copy(update={"enabled": no_en}),
            }
        )
    else:
        tracks, prim, sec, cities, rem, reloc, sen, langs, wauth, gates, sources, delivery = (
            _prompt_interactive(
                analysis,
                suggested,
                prim,
                sec,
                cities,
                rem,
                reloc,
                sen,
                langs,
                wauth,
                delivery,
                style=questionary_style,
                con=con,
            )
        )

    grad_yr = (
        analysis.graduation_year
        if (analysis.graduation_year is not None and 1950 <= analysis.graduation_year <= 2045)
        else None
    )
    profile = CandidateProfile(
        version=1,
        candidate=CandidateInfo(
            name=(analysis.candidate_name or "").strip() or None,
            summary=analysis.summary.strip(),
            graduation_year=grad_yr,
            languages=langs,
            work_authorization=wauth,
            relocation=reloc,
        ),
        tracks=tracks,
        skill_signals=_normalize_skill_signals(analysis, {t.id for t in tracks}),
        geography=GeographyConfig(
            primary_countries=prim, secondary_countries=sec, preferred_cities=cities, remote_ok=rem
        ),
        seniority_targets=sen,
        hard_gates=gates,
        priority_employers=tuple(load_default_employer_targets())
        if include_default_employers
        else (),
        coverage=CoverageConfig(mode="warn"),
        delivery=DeliveryConfig(default_channel=delivery),
    )
    prof_path, src_path = _save_onboarding_configs(
        profile,
        sources,
        paths,
        require_overwrite_approval=not non_interactive,
        approved_overwrites=approved_overwrites,
        confirm_overwrite_fn=None
        if non_interactive
        else (lambda nf: _confirm_overwrite(nf, style=questionary_style)),
    )
    return OnboardingResult(profile, sources, prof_path, src_path, analysis, disclosure)
