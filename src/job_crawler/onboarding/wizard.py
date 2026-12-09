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

from job_crawler._common import interprocess_lock
from job_crawler.config.defaults import default_sources_config, load_default_employer_targets
from job_crawler.config.loader import save_profile, save_sources
from job_crawler.config.paths import AppPaths
from job_crawler.llm.openai_client import DEFAULT_OPENAI_BASE_URL, strip_url_userinfo
from job_crawler.models.llm import CVAnalysisResult, LLMClient, SuggestedTrack
from job_crawler.models.profile import (
    CandidateInfo, CandidateProfile, CoverageConfig, DeliveryConfig, GeographyConfig,
    HardGatesConfig, SkillSignal, TrackConfig, _FrozenModel, normalize_country_code,
)
from job_crawler.models.source import ATSBoardsConfig, BoardTarget, SourcesConfig
from job_crawler.onboarding.cv_extract import ExtractedCV, extract_cv
from job_crawler.onboarding.prompts import (
    CV_ANALYSIS_SYSTEM_PROMPT, MAX_CV_PROMPT_CHARS,
    build_cv_analysis_user_prompt, prepare_cv_text_for_llm,
)

DEFAULT_PRIMARY_COUNTRIES = ("NO", "IE", "NL", "CH")
DEFAULT_SECONDARY_COUNTRIES = ("UK",)
DEFAULT_SENIORITY_TARGETS = ("internship", "graduate", "junior")
STANDARD_SENIORITY_CHOICES = ("internship", "graduate", "junior", "mid", "senior")
VALID_DELIVERY_CHANNELS = frozenset({"terminal", "telegram"})

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_WHITESPACE_RE = re.compile(r"\s+")


class OnboardingError(RuntimeError):
    """Base error for onboarding validation, confirmation, or flow failures."""


class DisclosureDeclinedError(OnboardingError):
    """Raised when the user declines or omits pre-LLM privacy disclosure consent."""


class OnboardingCancelledError(OnboardingError):
    """Raised when interactive onboarding is cancelled by the user."""


class _RollbackConflictError(OnboardingError):
    """Internal signal that a destination changed externally before rollback finalized."""


def _norm_ev(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip().lower()


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith("M")


def _evidence_matches_cv(snippet: str, normalized_cv: str) -> bool:
    norm = _norm_ev(snippet)
    if len(norm) < 2:
        return False
    ends_word, cv_len = _is_word_char(norm[-1]), len(normalized_cv)
    for m in re.finditer(re.escape(norm), normalized_cv):
        s, e = m.span()
        if s > 0 and _is_word_char(normalized_cv[s - 1]):
            continue
        if e < cv_len:
            nxt = normalized_cv[e]
            if ends_word and _is_word_char(nxt):
                continue
            if not ends_word and (_is_word_char(nxt) or nxt in "+#" or (nxt == "." and e + 1 < cv_len and _is_word_char(normalized_cv[e + 1]))):
                continue
        return True
    return False


def _slugify(raw: str, fallback: str) -> str:
    return _SLUG_CLEAN_RE.sub("_", raw.strip().lower()).strip("_") or fallback


def _dedupe_strings(values: Sequence[str], *, lower_key: bool = True) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for item in values:
        if c := item.strip():
            seen.setdefault(c.lower() if lower_key else c, c)
    return tuple(seen.values())


def _split_csv(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


def _normalize_countries(values: Sequence[str], *, exclude: Sequence[str] = ()) -> tuple[str, ...]:
    excl = {normalize_country_code(c, strict=True) for c in exclude}
    seen: dict[str, None] = {}
    for raw in values:
        code = normalize_country_code(raw, strict=True)
        if code not in excl:
            seen.setdefault(code, None)
    return tuple(seen)


class OnboardingSuggestedTrack(_FrozenModel):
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
        if not (slug := _SLUG_CLEAN_RE.sub("_", v.strip().lower()).strip("_")):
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

    @field_validator("cv_evidence")
    @classmethod
    def _val_ev(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = _dedupe_strings(v)
        if not cleaned:
            raise ValueError("track must cite at least one supporting CV snippet in cv_evidence")
        for item in cleaned:
            if len(_norm_ev(item)) < 2:
                raise ValueError(f"cv_evidence snippet {item!r} must be at least 2 non-whitespace characters")
        return cleaned

    @field_validator("search_queries")
    @classmethod
    def _val_queries(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not (cleaned := _dedupe_strings(v)):
            raise ValueError("track must include at least one non-empty search query")
        return cleaned


class OnboardingCVAnalysis(_FrozenModel):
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
        seen: set[str] = set()
        for t in self.suggested_tracks:
            if t.id in seen:
                raise ValueError(f"duplicate suggested track id: {t.id}")
            seen.add(t.id)
        return self

    def to_cv_analysis_result(self) -> CVAnalysisResult:
        return CVAnalysisResult(
            candidate_name=self.candidate_name, summary=self.summary, graduation_year=self.graduation_year,
            inferred_skills=self.inferred_skills, languages=self.languages, suggested_seniority=self.suggested_seniority,
            suggested_tracks=tuple(SuggestedTrack(**t.model_dump(exclude={"cv_evidence"})) for t in self.suggested_tracks),
            suggested_skill_signals=self.suggested_skill_signals,
        )


def _build_cv_grounded_analysis_model(bounded_cv_text: str) -> type[OnboardingCVAnalysis]:
    norm_cv = _norm_ev(bounded_cv_text)

    class _Grounded(OnboardingCVAnalysis):
        @model_validator(mode="after")
        def _verify_cv_evidence(self) -> _Grounded:
            for t in self.suggested_tracks:
                for snip in t.cv_evidence:
                    if not _evidence_matches_cv(snip, norm_cv):
                        raise ValueError(f"track '{t.id}' cited cv_evidence {snip!r} which does not match a whole term or phrase in the provided CV text")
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


def build_privacy_disclosure(extracted: ExtractedCV, llm_client: LLMClient, *, sent_char_count: int | None = None, truncated: bool = False) -> PrivacyDisclosure:
    sent = extracted.char_count if sent_char_count is None else sent_char_count
    endpoint = strip_url_userinfo(llm_client.base_url or DEFAULT_OPENAI_BASE_URL)
    trunc = f" (truncated from {extracted.char_count:,} characters)" if truncated else ""
    summary = (
        f"Plain text extracted from '{extracted.filename}' ({sent:,} characters{trunc}) will be sent to analyze "
        "career tracks, technical skills, languages, and seniority targets. API keys are never written to YAML config files."
    )
    return PrivacyDisclosure(extracted.filename, sent, extracted.char_count, truncated, endpoint, llm_client.model, summary)


def _disclosure_rows(d: PrivacyDisclosure) -> list[tuple[str, str]]:
    chars = f"{d.char_count:,}" + (f" (truncated from {d.original_char_count:,})" if d.truncated else "")
    return [("CV file", d.cv_filename), ("Characters", chars), ("Endpoint", d.endpoint), ("Model", d.model), ("Data sent", d.data_summary)]


def format_privacy_disclosure(disclosure: PrivacyDisclosure) -> str:
    return "\n".join(["Pre-LLM Privacy Disclosure", *(f"  {k + ':':<12}{v}" for k, v in _disclosure_rows(disclosure))])


def display_privacy_disclosure(disclosure: PrivacyDisclosure, *, console: Console | None = None, plain: bool = False) -> None:
    con = console or Console()
    if plain:
        con.print(format_privacy_disclosure(disclosure), markup=False)
        return
    body = "\n".join(f"[bold]{k}:[/bold] {escape(v)}" for k, v in _disclosure_rows(disclosure))
    con.print(Panel(body, title="Pre-LLM Privacy Disclosure", border_style="bright_magenta", expand=False))


def _normalize_skill_signals(analysis: CVAnalysisResult, valid_track_ids: set[str]) -> tuple[SkillSignal, ...]:
    signals: list[SkillSignal] = []
    seen: set[str] = set()
    for s in analysis.suggested_skill_signals:
        lbl, terms = s.label.strip(), _dedupe_strings(s.terms)
        if not lbl or not terms or lbl.lower() in seen:
            continue
        only: tuple[str, ...] = ()
        if s.only_tracks:
            if not (matched := tuple(sl for tid in s.only_tracks if (sl := _slugify(tid, "")) in valid_track_ids)):
                continue
            only = matched
        seen.add(lbl.lower())
        signals.append(SkillSignal(label=lbl, terms=terms, points=s.points, only_tracks=only))
    if not signals and analysis.inferred_skills:
        signals = [SkillSignal(label=sk, terms=(sk.lower(),), points=4) for sk in _dedupe_strings(analysis.inferred_skills)[:8]]
    return tuple(signals)


# --- Atomic two-file commit with flock, SIGINT deferral, O_NOFOLLOW backup, & rollback ---

def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _validate_dest_type(target: Path) -> None:
    try:
        mode = os.lstat(target).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISDIR(mode):
        raise OnboardingError(f"Cannot write configuration: destination '{target}' is a directory.")
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise OnboardingError(f"Cannot write configuration: destination '{target}' is not a regular file or symlink.")


@contextlib.contextmanager
def _config_dir_locks(directories: Sequence[Path]) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for d in sorted({d.resolve() for d in directories}):
            stack.enter_context(interprocess_lock(d / ".job-crawler-config.lock"))
        yield


class _DeferredSigintState:
    def __init__(self) -> None:
        self.interrupted = self.consumed = False

    def raise_if_interrupted(self) -> None:
        if self.interrupted and not self.consumed:
            self.consumed = True
            raise KeyboardInterrupt

    def consume(self) -> None:
        self.consumed = True


@contextlib.contextmanager
def _defer_sigint() -> Iterator[_DeferredSigintState]:
    state = _DeferredSigintState()
    if threading.current_thread() is not threading.main_thread():
        yield state
        return
    prev = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _s, _f: setattr(state, "interrupted", True))
    active_exc = False
    try:
        yield state
    except BaseException:
        active_exc = True
        raise
    finally:
        signal.signal(signal.SIGINT, prev)
        if state.interrupted and not state.consumed and not active_exc and sys.exc_info()[0] is None:
            raise KeyboardInterrupt


def _capture_backup_entry(target: Path) -> _BackupEntry:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return _BackupEntry(kind="absent")
    if stat.S_ISLNK(st.st_mode):
        return _BackupEntry(kind="symlink", link_target=os.readlink(target))
    if stat.S_ISDIR(st.st_mode):
        raise OnboardingError(f"Cannot write configuration: destination '{target}' is a directory.")
    if not stat.S_ISREG(st.st_mode):
        raise OnboardingError(f"Cannot write configuration: destination '{target}' is not a regular file or symlink.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(target, flags)
    except OSError as exc:
        raise OnboardingError(f"Destination '{target.name}' changed or could not be opened safely before replacing: {exc}") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
            raise OnboardingError(f"Destination '{target.name}' changed concurrently while capturing backup.")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)
    return _BackupEntry(kind="file", data=data, mode=fst.st_mode & 0o777)


def _matches_published_identity(target: Path, expected: tuple[int, int, bytes]) -> bool:
    exp_dev, exp_ino, exp_digest = expected
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(target, flags)
    except OSError:
        return False
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (exp_dev, exp_ino):
            return False
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read()
        if hashlib.sha256(data).digest() != exp_digest:
            return False
        cur = os.lstat(target)
        return stat.S_ISREG(cur.st_mode) and (cur.st_dev, cur.st_ino) == (fst.st_dev, fst.st_ino) and cur.st_size == len(data) and cur.st_mtime_ns == fst.st_mtime_ns
    except OSError:
        return False
    finally:
        if fd >= 0:
            os.close(fd)


def _restore_backup_entry(target: Path, backup: _BackupEntry, *, expected_identity: tuple[int, int, bytes]) -> None:
    conflict = f"Concurrent external modification detected on '{target.name}'; preserved the external file."
    if backup.kind == "absent":
        if not _matches_published_identity(target, expected_identity):
            raise _RollbackConflictError(conflict)
        target.unlink(missing_ok=True)
        return
    tmp: Path | None = None
    try:
        if backup.kind == "symlink":
            assert backup.link_target is not None
            tmp = target.parent / f".{target.name}.restore.{stdlib_secrets.token_hex(8)}.lnk"
            os.symlink(backup.link_target, tmp)
        else:
            assert backup.data is not None
            with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.restore.", suffix=".tmp", delete=False) as fh:
                tmp = Path(fh.name)
                fh.write(backup.data)
                fh.flush()
                os.fsync(fh.fileno())
            if backup.mode is not None:
                os.chmod(tmp, backup.mode)
        if not _matches_published_identity(target, expected_identity):
            raise _RollbackConflictError(conflict)
        os.replace(tmp, target)
    except BaseException:
        if tmp is not None:
            _unlink_quiet(tmp)
        raise


def _publish_staged_file(staged: Path, dest: Path, *, allow_overwrite: bool) -> None:
    if allow_overwrite:
        os.replace(staged, dest)
        return
    try:
        os.link(staged, dest)
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP):
            raise OnboardingError(f"Cannot atomically publish '{dest.name}' without overwriting because the filesystem does not support hard links: {exc}") from exc
        raise


def _cleanup_staged_files(staged_files: Sequence[Path]) -> None:
    with _defer_sigint():
        for sf in staged_files:
            _unlink_quiet(sf)
            try:
                for orphan in sf.parent.glob(f".{sf.name}.*.tmp"):
                    _unlink_quiet(orphan)
            except OSError:
                pass


def _save_onboarding_configs(
    profile: CandidateProfile, sources: SourcesConfig, paths: AppPaths, *,
    require_overwrite_approval: bool = False, approved_overwrites: set[Path] | None = None,
    confirm_overwrite_fn: Callable[[Sequence[Path]], None] | None = None,
) -> tuple[Path, Path]:
    for t in (paths.profile_path, paths.sources_path):
        if _is_real_dir(t):
            raise OnboardingError(f"Cannot write configuration: destination '{t}' is a directory.")
    try:
        paths.profile_path.parent.mkdir(parents=True, exist_ok=True)
        paths.sources_path.parent.mkdir(parents=True, exist_ok=True)
        prof_dir, src_dir = paths.profile_path.parent.resolve(), paths.sources_path.parent.resolve()
    except OSError as exc:
        raise OnboardingError(f"Failed to prepare config directories: {exc}") from exc

    res_prof, res_src = prof_dir / paths.profile_path.name, src_dir / paths.sources_path.name
    approved = approved_overwrites if approved_overwrites is not None else set()

    with _config_dir_locks((prof_dir, src_dir)):
        while True:
            for t in (res_prof, res_src):
                if _is_real_dir(t):
                    raise OnboardingError(f"Cannot write configuration: destination '{t}' is a directory.")
            if require_overwrite_approval and confirm_overwrite_fn is not None:
                if unapproved := [t for t in (res_prof, res_src) if os.path.lexists(t) and t not in approved]:
                    confirm_overwrite_fn(unapproved)
                    approved.update(unapproved)

            tok = stdlib_secrets.token_hex(8)
            st_prof = prof_dir / f".{paths.profile_path.name}.{tok}.stage"
            st_src = src_dir / f".{paths.sources_path.name}.{tok}.stage"
            prof_ow = (not require_overwrite_approval) or (res_prof in approved)
            src_ow = (not require_overwrite_approval) or (res_src in approved)
            retry_col: Path | None = None
            try:
                try:
                    save_profile(profile, st_prof)
                    save_sources(sources, st_src)
                except Exception as exc:
                    raise OnboardingError(f"Failed to stage onboarding configuration: {exc}") from exc
                try:
                    pst = os.lstat(st_prof)
                    pub_id = (pst.st_dev, pst.st_ino, hashlib.sha256(st_prof.read_bytes()).digest())
                except OSError as exc:
                    raise OnboardingError(f"Failed to inspect staged '{paths.profile_path.name}': {exc}") from exc

                if src_ow:
                    _validate_dest_type(res_src)
                try:
                    prof_backup = _capture_backup_entry(res_prof) if prof_ow else _BackupEntry(kind="absent")
                except OnboardingError:
                    raise
                except OSError as exc:
                    raise OnboardingError(f"Failed to inspect existing '{res_prof.name}' before replacing: {exc}") from exc

                prof_committed = False
                with _defer_sigint() as sig_guard:
                    try:
                        try:
                            _publish_staged_file(st_prof, res_prof, allow_overwrite=prof_ow)
                        except FileExistsError:
                            retry_col = res_prof
                        else:
                            prof_committed = True
                            sig_guard.raise_if_interrupted()
                            try:
                                if src_ow:
                                    _validate_dest_type(res_src)
                                _publish_staged_file(st_src, res_src, allow_overwrite=src_ow)
                            except FileExistsError:
                                prof_committed = False
                                _restore_backup_entry(res_prof, prof_backup, expected_identity=pub_id)
                                retry_col = res_src
                            else:
                                sig_guard.consume()
                    except BaseException as exc:
                        if prof_committed:
                            try:
                                _restore_backup_entry(res_prof, prof_backup, expected_identity=pub_id)
                            except _RollbackConflictError as c_exc:
                                if isinstance(exc, Exception):
                                    raise OnboardingError(f"Failed to save '{paths.sources_path.name}' ({exc}) and {c_exc}") from exc
                                raise
                            except BaseException as r_exc:
                                if isinstance(exc, Exception):
                                    raise OnboardingError(f"Failed to save '{paths.sources_path.name}' ({exc}) and failed to restore '{paths.profile_path.name}' ({r_exc}).") from exc
                                raise
                        if isinstance(exc, OnboardingError):
                            raise
                        if isinstance(exc, Exception):
                            raise OnboardingError(f"Failed to save onboarding configuration atomically: {exc}") from exc
                        raise
            finally:
                _cleanup_staged_files((st_prof, st_src))

            if retry_col is not None:
                if require_overwrite_approval and confirm_overwrite_fn is not None:
                    continue
                raise OnboardingError(f"Destination '{retry_col}' appeared concurrently during save.")
            break
    return paths.profile_path, paths.sources_path


# --- Interactive questionary helpers ---

def _ask(prompt_obj: Any) -> Any:
    try:
        ans = prompt_obj.ask()
    except KeyboardInterrupt as exc:
        raise OnboardingCancelledError("Onboarding cancelled by user.") from exc
    if ans is None:
        raise OnboardingCancelledError("Onboarding cancelled by user.")
    return ans


def _ask_text(msg: str, default: str = "", *, style: Any | None) -> str:
    return str(_ask(questionary.text(msg, default=default, style=style))).strip() if default != "" else str(_ask(questionary.text(msg, style=style))).strip()


def _ask_csv(msg: str, defaults: Sequence[str], *, style: Any | None) -> tuple[str, ...]:
    return _dedupe_strings(_split_csv(str(_ask(questionary.text(msg, default=", ".join(defaults), style=style)))))


def _confirm_overwrite_interactive(existing_paths: Sequence[Path], *, style: Any | None) -> None:
    prompt = f"Existing configuration found ({', '.join(p.name for p in existing_paths)}). Overwrite existing files?"
    try:
        approved = questionary.confirm(prompt, default=False, style=style).ask()
    except KeyboardInterrupt as exc:
        raise OnboardingCancelledError("Existing configuration was not overwritten.") from exc
    if not approved:
        raise OnboardingCancelledError("Existing configuration was not overwritten.")


def _prompt_int(msg: str, *, default: int, min_val: int, max_val: int | None = None, style: Any | None, console: Console) -> int:
    while True:
        raw = str(_ask(questionary.text(msg, default=str(default), style=style))).strip()
        try:
            val = int(raw)
        except ValueError:
            console.print("Please enter a valid whole number.", markup=False)
            continue
        if val < min_val:
            console.print(f"Value must be at least {min_val}.", markup=False)
        elif max_val is not None and val > max_val:
            console.print(f"Value must be at most {max_val}.", markup=False)
        else:
            return val


def _prompt_countries(msg: str, *, default: Sequence[str], allow_empty: bool, exclude: Sequence[str] = (), style: Any | None, console: Console) -> tuple[str, ...]:
    while True:
        raw = str(_ask(questionary.text(msg, default=", ".join(default), style=style))).strip()
        if not raw:
            if allow_empty:
                return ()
            console.print("Please enter at least one ISO-2 country code (e.g. NO, NL, CH).", markup=False)
            continue
        try:
            codes = _normalize_countries(_split_csv(raw), exclude=exclude)
        except ValueError as exc:
            console.print(f"Invalid country code: {exc}. Use 2-letter ISO codes (e.g. NO, UK, DE).", markup=False)
            continue
        if codes or allow_empty:
            return codes
        console.print("Please enter at least one valid ISO-2 country code.", markup=False)


def _prompt_track_fields(base: TrackConfig | None, existing_ids: set[str], *, style: Any | None, console: Console) -> TrackConfig:
    if base is None:
        while not (name := _ask_text("Custom track name (e.g. Climate ML):", style=style)):
            console.print("Track name cannot be empty.", markup=False)
        def_slug = _slugify(name, "custom_track")
        while True:
            slug = _slugify(str(_ask(questionary.text("Track ID slug:", default=def_slug, style=style))).strip(), "")
            if not slug:
                console.print("Track ID must contain letters or digits.", markup=False)
            elif slug in existing_ids:
                console.print(f"Track ID '{slug}' already exists. Choose a unique slug.", markup=False)
            else:
                break
        icon_def, desc_lbl, desc_def = "🎯", "Short description:", ""
        tk_def, bk_def, q_def, pts_def, prio_def = (name.lower(),), (), (f"{name.lower()} graduate",), 24, False
    else:
        slug = base.id
        name = str(_ask(questionary.text("Track display name:", default=base.name, style=style))).strip() or base.name
        icon_def, desc_lbl, desc_def = base.icon, "Track description:", base.description
        tk_def, bk_def, q_def, pts_def, prio_def = base.title_keywords, base.body_keywords, base.search_queries, base.base_points, base.require_priority_employer

    icon = str(_ask(questionary.text("Track emoji icon:", default=icon_def, style=style))).strip() or icon_def
    desc = str(_ask(questionary.text(desc_lbl, default=desc_def, style=style))).strip()
    tk = _ask_csv("Title keywords (comma-separated):", tk_def, style=style)
    bk = _ask_csv("Body keywords (comma-separated):", bk_def, style=style)
    qs = _ask_csv("Search queries (comma-separated):", q_def, style=style)
    pts = _prompt_int("Base track weight (0-100):", default=pts_def, min_val=0, max_val=100, style=style, console=console)
    req_prio = bool(_ask(questionary.confirm("Require a priority employer for this track?", default=prio_def, style=style)))
    return TrackConfig(id=slug, name=name, icon=icon, description=desc, base_points=pts, title_keywords=tk, body_keywords=bk, search_queries=qs, require_priority_employer=req_prio)


def _prompt_tracks(suggested: list[TrackConfig], *, style: Any | None, console: Console) -> tuple[TrackConfig, ...]:
    choices = [questionary.Choice(title=f"{t.icon} {t.name} ({t.id}) — {t.description or 'Suggested track'}", value=t.id, checked=True) for t in suggested]
    selected_ids = list(_ask(questionary.checkbox("Select career tracks to keep:", choices=choices, style=style)))
    by_id = {t.id: t for t in suggested}
    active = [by_id[tid] for tid in selected_ids if tid in by_id]
    while True:
        if not active:
            console.print("At least one career track is required. Please add a custom track.", markup=False)
            active.append(_prompt_track_fields(None, set(), style=style, console=console))
        actions = ["Continue with selected tracks", "Edit a track", "Add a custom track"]
        act = _ask(questionary.select(f"Configured tracks ({len(active)}): what would you like to do?", choices=actions, style=style))
        if act == "Continue with selected tracks":
            return tuple(active)
        if act == "Edit a track":
            idx = int(_ask(questionary.select("Select a track to edit:", choices=[questionary.Choice(f"{t.icon} {t.name} ({t.id})", value=i) for i, t in enumerate(active)], style=style)))
            active[idx] = _prompt_track_fields(active[idx], set(), style=style, console=console)
        elif act == "Add a custom track":
            active.append(_prompt_track_fields(None, {t.id for t in active}, style=style, console=console))


def _prompt_relocation(default: bool | str, *, style: Any | None, console: Console) -> bool | str:
    def_choice = "conditional" if isinstance(default, str) else ("yes" if default else "no")
    note_def = default if isinstance(default, str) else ""
    while True:
        choice = _ask(questionary.select("Relocation preference:", choices=[
            questionary.Choice("Yes — open to relocation", value="yes"),
            questionary.Choice("No — local / remote only", value="no"),
            questionary.Choice("Conditional — enter a note", value="conditional"),
        ], default=def_choice, style=style))
        if choice in ("yes", "no"):
            return choice == "yes"
        if note := str(_ask(questionary.text("Relocation note (e.g. 'EU/EEA cities only'; leave blank to choose again):", default=note_def, style=style))).strip():
            return note
        console.print("Please enter a non-blank conditional relocation note, or select Yes/No.", markup=False)


def _prompt_seniority(defaults: Sequence[str], *, style: Any | None, console: Console) -> tuple[str, ...]:
    opts = list(_dedupe_strings((*STANDARD_SENIORITY_CHOICES, *defaults)))
    def_set = {x.lower() for x in defaults}
    while True:
        choices = [questionary.Choice(title=o, value=o, checked=o.lower() in def_set) for o in opts]
        if sel := _dedupe_strings(_ask(questionary.checkbox("Confirm target seniority levels:", choices=choices, style=style))):
            return sel
        console.print("Select at least one seniority level.", markup=False)


def _prompt_hard_gates(*, style: Any | None, console: Console) -> HardGatesConfig:
    d = HardGatesConfig()
    specs = (
        ("Exclude senior / staff / principal / lead titles", "exclude_senior_titles", d.exclude_senior_titles),
        ("Exclude pure frontend roles", "exclude_pure_frontend", d.exclude_pure_frontend),
        ("Exclude non-technical PM roles", "exclude_nontechnical_pm", d.exclude_nontechnical_pm),
        ("Allow roles that require a PhD", "allow_phd_required", d.allow_phd_required),
        ("Allow roles that require security clearance", "allow_security_clearance", d.allow_security_clearance),
    )
    sel = set(_ask(questionary.checkbox("Confirm hard-gate rules:", choices=[questionary.Choice(lbl, value=key, checked=chk) for lbl, key, chk in specs], style=style)))
    return HardGatesConfig(
        allow_phd_required="allow_phd_required" in sel, allow_security_clearance="allow_security_clearance" in sel,
        max_years_required=_prompt_int("Maximum years of experience required to accept (hard gate):", default=d.max_years_required, min_val=0, max_val=30, style=style, console=console),
        max_stale_days=_prompt_int("Maximum posting age in days to accept (hard gate, min 1):", default=d.max_stale_days, min_val=1, max_val=3650, style=style, console=console),
        exclude_senior_titles="exclude_senior_titles" in sel, exclude_pure_frontend="exclude_pure_frontend" in sel,
        exclude_nontechnical_pm="exclude_nontechnical_pm" in sel,
    )


def _merge_board_targets(slugs: Sequence[str], starter: Sequence[BoardTarget]) -> tuple[BoardTarget, ...]:
    by_slug = {b.slug.lower(): b for b in starter}
    seen: dict[str, BoardTarget] = {}
    for raw in slugs:
        if s := raw.strip():
            seen.setdefault(s.lower(), by_slug.get(s.lower(), BoardTarget(slug=s)))
    return tuple(seen.values())


def _prompt_sources(all_countries: Sequence[str], *, style: Any | None) -> SourcesConfig:
    st = default_sources_config()
    no_def = "NO" in set(all_countries)
    specs = (
        ("Bindeleddet.no (Norway public API)", "bindeleddet", no_def),
        ("FINN.no (Norway public job search)", "finn", no_def),
        ("Greenhouse ATS boards", "greenhouse", st.greenhouse.enabled),
        ("Lever ATS boards", "lever", st.lever.enabled),
        ("Brave Web Search API (requires BRAVE_API_KEY)", "brave_search", st.brave_search.enabled),
        ("Agent-Reach LinkedIn staging (optional)", "linkedin_staging", st.linkedin_staging.enabled),
    )
    en = set(_ask(questionary.checkbox("Confirm initial discovery sources:", choices=[questionary.Choice(l, value=k, checked=c) for l, k, c in specs], style=style)))
    gh_boards = _merge_board_targets(_split_csv(str(_ask(questionary.text("Greenhouse board slugs (comma-separated):", default=", ".join(b.slug for b in st.greenhouse.boards), style=style)))), st.greenhouse.boards) if "greenhouse" in en else st.greenhouse.boards
    lv_boards = _merge_board_targets(_split_csv(str(_ask(questionary.text("Lever board slugs (comma-separated):", default=", ".join(b.slug for b in st.lever.boards), style=style)))), st.lever.boards) if "lever" in en else st.lever.boards
    return st.model_copy(update={
        "bindeleddet": st.bindeleddet.model_copy(update={"enabled": "bindeleddet" in en}),
        "finn": st.finn.model_copy(update={"enabled": "finn" in en}),
        "greenhouse": ATSBoardsConfig(enabled="greenhouse" in en, boards=gh_boards),
        "lever": ATSBoardsConfig(enabled="lever" in en, boards=lv_boards),
        "brave_search": st.brave_search.model_copy(update={"enabled": "brave_search" in en}),
        "linkedin_staging": st.linkedin_staging.model_copy(update={"enabled": "linkedin_staging" in en}),
    })


def run_onboarding_wizard(
    cv_path: Path | str, *, llm_client: LLMClient, paths: AppPaths,
    non_interactive: bool = False, yes: bool = False, accept_disclosure: bool = False,
    primary_countries: Sequence[str] | None = None, secondary_countries: Sequence[str] | None = None,
    preferred_cities: Sequence[str] | None = None, remote_ok: bool | None = None,
    seniority_targets: Sequence[str] | None = None, languages: Sequence[str] | None = None,
    work_authorization: Sequence[str] | None = None, relocation: bool | str | None = None,
    delivery_channel: Literal["terminal", "telegram"] | None = None, include_default_employers: bool = True,
    plain: bool = False, console: Console | None = None, questionary_style: Any | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
) -> OnboardingResult:
    """Run CV extraction, pre-LLM disclosure, LLM analysis, and YAML config creation."""
    con = console or Console()
    if delivery_channel is not None and delivery_channel not in VALID_DELIVERY_CHANNELS:
        raise OnboardingError(f"Invalid delivery channel {delivery_channel!r}. Expected 'terminal' or 'telegram'.")

    val_primary: tuple[str, ...] | None = None
    if primary_countries is not None:
        try:
            val_primary = _normalize_countries(primary_countries)
        except ValueError as exc:
            raise OnboardingError(f"Invalid primary country code: {exc}") from exc
        if not val_primary:
            raise OnboardingError("At least one primary country code is required.")
    val_secondary: tuple[str, ...] | None = None
    if secondary_countries is not None:
        try:
            val_secondary = _normalize_countries(secondary_countries, exclude=val_primary or ())
        except ValueError as exc:
            raise OnboardingError(f"Invalid secondary country code: {exc}") from exc

    if non_interactive:
        if not accept_disclosure:
            raise DisclosureDeclinedError("Pre-LLM privacy disclosure must be accepted explicitly (pass accept_disclosure=True / --accept-disclosure in non-interactive mode).")
        if not yes:
            raise OnboardingError("Non-interactive onboarding requires yes=True (--yes) to confirm writing config files.")

    approved_overwrites: set[Path] = set()
    if not non_interactive and (existing := [p for p in (paths.profile_path, paths.sources_path) if os.path.lexists(p)]):
        _confirm_overwrite_interactive(existing, style=questionary_style)
        approved_overwrites.update(p.parent.resolve(strict=False) / p.name for p in existing)

    extracted = extract_cv(cv_path)
    bounded_cv, truncated = prepare_cv_text_for_llm(extracted.text, max_chars=MAX_CV_PROMPT_CHARS)
    disclosure = build_privacy_disclosure(extracted, llm_client, sent_char_count=len(bounded_cv), truncated=truncated)
    display_privacy_disclosure(disclosure, console=con, plain=plain)

    if not non_interactive:
        c_prompt = f"Send extracted text from '{disclosure.cv_filename}' ({disclosure.char_count:,} chars) to {disclosure.endpoint} (model: {disclosure.model})?"
        if confirm_fn is not None:
            approved = bool(confirm_fn(c_prompt))
        else:
            try:
                approved = bool(questionary.confirm(c_prompt, default=False, style=questionary_style).ask())
            except KeyboardInterrupt as exc:
                raise DisclosureDeclinedError("Pre-LLM privacy disclosure was cancelled before contacting the LLM.") from exc
        if not approved:
            raise DisclosureDeclinedError("Pre-LLM privacy disclosure was declined. No CV text was sent to the LLM.")

    validated = llm_client.complete_json(
        system=CV_ANALYSIS_SYSTEM_PROMPT,
        user=build_cv_analysis_user_prompt(extracted.text, max_chars=MAX_CV_PROMPT_CHARS),
        response_model=_build_cv_grounded_analysis_model(bounded_cv),
    )
    analysis = validated.to_cv_analysis_result()
    suggested_tracks = [
        TrackConfig(
            id=t.id, name=t.name, icon=t.icon, description=t.description, base_points=t.base_points,
            title_keywords=_dedupe_strings(t.title_keywords), body_keywords=_dedupe_strings(t.body_keywords),
            search_queries=_dedupe_strings(t.search_queries), require_priority_employer=t.require_priority_employer,
        )
        for t in validated.suggested_tracks
    ]

    def_primary = val_primary if val_primary is not None else DEFAULT_PRIMARY_COUNTRIES
    def_secondary = _normalize_countries(val_secondary if val_secondary is not None else DEFAULT_SECONDARY_COUNTRIES, exclude=def_primary)
    def_cities = _dedupe_strings(preferred_cities) if preferred_cities is not None else ()
    def_remote = True if remote_ok is None else bool(remote_ok)
    def_reloc: bool | str = True if relocation is None else ((relocation.strip() or True) if isinstance(relocation, str) else relocation)
    def_seniority = (_dedupe_strings(seniority_targets) if seniority_targets is not None else _dedupe_strings(analysis.suggested_seniority)) or DEFAULT_SENIORITY_TARGETS
    def_langs = _dedupe_strings(languages) if languages is not None else (_dedupe_strings(analysis.languages) or ("English",))
    def_work = _dedupe_strings(work_authorization) if work_authorization is not None else ()
    def_delivery: Literal["terminal", "telegram"] = delivery_channel or "terminal"

    if non_interactive:
        tracks, prim, sec, cities, rem, reloc, sen, langs, wauth, gates, delivery = (
            tuple(suggested_tracks), def_primary, def_secondary, def_cities, def_remote,
            def_reloc, def_seniority, def_langs, def_work, HardGatesConfig(), def_delivery,
        )
        no_en = "NO" in set(_normalize_countries((*prim, *sec)))
        st = default_sources_config()
        sources = st.model_copy(update={
            "bindeleddet": st.bindeleddet.model_copy(update={"enabled": no_en}),
            "finn": st.finn.model_copy(update={"enabled": no_en}),
        })
    else:
        if analysis.summary.strip():
            con.print(f"Summary: {analysis.summary.strip()}", markup=False)
        tracks = _prompt_tracks(suggested_tracks, style=questionary_style, console=con)
        prim = _prompt_countries("Confirm primary countries (comma-separated ISO-2 codes, e.g. NO, IE, NL, CH):", default=def_primary, allow_empty=False, style=questionary_style, console=con)
        sec = _prompt_countries("Confirm secondary countries (optional, comma-separated ISO-2 codes):", default=_normalize_countries(def_secondary, exclude=prim), allow_empty=True, exclude=prim, style=questionary_style, console=con)
        cities = _ask_csv("Preferred cities (optional, comma-separated):", def_cities, style=questionary_style)
        rem = bool(_ask(questionary.confirm("Include remote-friendly roles?", default=def_remote, style=questionary_style)))
        reloc = _prompt_relocation(def_reloc, style=questionary_style, console=con)
        sen = _prompt_seniority(def_seniority, style=questionary_style, console=con)
        langs = _ask_csv("Confirm spoken/working languages (comma-separated):", def_langs, style=questionary_style)
        wauth = _ask_csv("Confirm work authorization notes (optional, e.g. EU/EEA, UK):", def_work, style=questionary_style)
        gates = _prompt_hard_gates(style=questionary_style, console=con)
        sources = _prompt_sources(_normalize_countries((*prim, *sec)), style=questionary_style)
        sel_del = _ask(questionary.select("Default digest delivery channel:", choices=[
            questionary.Choice("terminal — print digests in your terminal", value="terminal"),
            questionary.Choice("telegram — send digests via Telegram Bot API", value="telegram"),
        ], default=def_delivery, style=questionary_style))
        if sel_del not in VALID_DELIVERY_CHANNELS:
            raise OnboardingError(f"Unsupported delivery channel: {sel_del!r}")
        delivery = sel_del

    grad_yr = analysis.graduation_year if (analysis.graduation_year is not None and 1950 <= analysis.graduation_year <= 2045) else None
    profile = CandidateProfile(
        version=1,
        candidate=CandidateInfo(name=(analysis.candidate_name or "").strip() or None, summary=analysis.summary.strip(), graduation_year=grad_yr, languages=langs, work_authorization=wauth, relocation=reloc),
        tracks=tracks, skill_signals=_normalize_skill_signals(analysis, {t.id for t in tracks}),
        geography=GeographyConfig(primary_countries=prim, secondary_countries=sec, preferred_cities=cities, remote_ok=rem),
        seniority_targets=sen, hard_gates=gates,
        priority_employers=tuple(load_default_employer_targets()) if include_default_employers else (),
        coverage=CoverageConfig(mode="warn"), delivery=DeliveryConfig(default_channel=delivery),
    )
    prof_path, src_path = _save_onboarding_configs(
        profile, sources, paths, require_overwrite_approval=not non_interactive, approved_overwrites=approved_overwrites,
        confirm_overwrite_fn=None if non_interactive else (lambda nf: _confirm_overwrite_interactive(nf, style=questionary_style)),
    )
    return OnboardingResult(profile=profile, sources=sources, profile_path=prof_path, sources_path=src_path, analysis=analysis, disclosure=disclosure)
