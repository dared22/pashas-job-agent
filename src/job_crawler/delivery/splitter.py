"""Card-boundary digest splitter enforcing Telegram's 4,096-character limit."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from uuid import uuid4

from job_crawler.models.delivery import DeliveryChannelType, DeliveryChunk, DeliveryRecord

TELEGRAM_MAX_MESSAGE_CHARS = 4096
DEFAULT_MAX_CHUNK_CHARS = 4000
_BLANK_LINE_SPLIT_RE = re.compile(r"\n[ \t]*\n+")
_JOB_URL_LINE_RE = re.compile(r"^\s*🔗\s+(https?://\S+)")


def _normalize_digest(digest: str) -> str:
    return digest.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_job_urls(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        m.group(1).strip() for line in text.splitlines() if (m := _JOB_URL_LINE_RE.match(line)) and m.group(1).strip()
    ))


def compute_digest_hash(digest: str, *, preserve_exact: bool = False) -> str:
    payload = digest if preserve_exact else _normalize_digest(digest)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_long_line(line: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    rem = line
    while len(rem) > max_chars:
        split_at = rem.rfind(" ", 0, max_chars + 1)
        piece = rem[:split_at].rstrip() if split_at > 0 else ""
        if piece:
            parts.append(piece)
            rem = rem[split_at + 1 :].lstrip()
        else:
            parts.append(rem[:max_chars])
            rem = rem[max_chars:]
    if rem:
        parts.append(rem)
    return parts


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for raw in block.splitlines():
        for seg in ([raw] if len(raw) <= max_chars else _split_long_line(raw, max_chars)):
            added = len(seg) + (1 if cur else 0)
            if cur and cur_len + added > max_chars:
                pieces.append("\n".join(cur))
                cur, cur_len = [], 0
            cur.append(seg)
            cur_len += len(seg) + (1 if len(cur) > 1 else 0)
    if cur:
        pieces.append("\n".join(cur))
    return pieces


def _compact_oversized_card(card: str, hard_max_chars: int) -> str:
    lines = card.splitlines()
    if not lines:
        return card
    url_idx = {i for i, ln in enumerate(lines) if _JOB_URL_LINE_RE.match(ln)}
    url_block = "\n".join(lines[i] for i in sorted(url_idx))
    if len(url_block) > hard_max_chars:
        raise ValueError(f"job card URL lines ({len(url_block)} chars) exceed hard limit of {hard_max_chars} characters")

    mut = list(lines)
    while (total := len("\n".join(mut))) > hard_max_chars:
        overflow = total - hard_max_chars
        cands = [i for i in range(len(mut)) if i not in url_idx and len(mut[i]) > 1]
        if not cands:
            break
        why_cands = [i for i in cands if mut[i].lstrip().startswith("💡") and len(mut[i]) > 4]
        ti = max(why_cands or cands, key=lambda i: len(mut[i]))
        line = mut[ti]
        min_keep = 4 if line.lstrip().startswith("💡") else 1
        new_len = min(len(line) - 1, max(min_keep, len(line) - overflow))
        mut[ti] = "…" if new_len <= 1 else ((line[: new_len - 1].rstrip() + "…") if line[: new_len - 1].rstrip() else "…")

    if len(res := "\n".join(mut)) <= hard_max_chars:
        return res
    if 0 not in url_idx and (budget := hard_max_chars - len(url_block) - 1) >= 2:
        t = lines[0]
        if len(t) > budget:
            t = (t[: budget - 1].rstrip() or t[:1]) + "…"
        return f"{t}\n{url_block}"
    return url_block


def _append_block_to_chunks(chunks: list[str], block: str, *, target_chars: int, hard_max_chars: int) -> None:
    if len(block) <= target_chars:
        if chunks and len(chunks[-1]) + 2 + len(block) <= target_chars:
            chunks[-1] = f"{chunks[-1]}\n\n{block}"
        else:
            chunks.append(block)
    elif len(block) <= hard_max_chars:
        chunks.append(block)
    elif extract_job_urls(block):
        chunks.append(_compact_oversized_card(block, hard_max_chars))
    else:
        chunks.extend(_split_oversized_block(block, target_chars))


def split_digest(digest: str, *, max_chars: int = DEFAULT_MAX_CHUNK_CHARS, hard_max_chars: int | None = None) -> tuple[DeliveryChunk, ...]:
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not (1 <= max_chars <= TELEGRAM_MAX_MESSAGE_CHARS):
        raise ValueError(f"max_chars must be an integer between 1 and {TELEGRAM_MAX_MESSAGE_CHARS}, got {max_chars}")
    if hard_max_chars is None:
        eff_hard = TELEGRAM_MAX_MESSAGE_CHARS if max_chars == DEFAULT_MAX_CHUNK_CHARS else max_chars
    else:
        if isinstance(hard_max_chars, bool) or not isinstance(hard_max_chars, int) or not (max_chars <= hard_max_chars <= TELEGRAM_MAX_MESSAGE_CHARS):
            raise ValueError(f"hard_max_chars must be an integer between max_chars ({max_chars}) and {TELEGRAM_MAX_MESSAGE_CHARS}, got {hard_max_chars}")
        eff_hard = hard_max_chars

    norm = _normalize_digest(digest)
    if not norm:
        return ()
    if len(norm) <= max_chars:
        return (DeliveryChunk(index=0, text=norm, job_urls=extract_job_urls(norm)),)

    raw_chunks: list[str] = []
    for block in (b.strip() for b in _BLANK_LINE_SPLIT_RE.split(norm) if b.strip()):
        _append_block_to_chunks(raw_chunks, block, target_chars=max_chars, hard_max_chars=eff_hard)
    return tuple(DeliveryChunk(index=i, text=t, job_urls=extract_job_urls(t)) for i, t in enumerate(raw_chunks))


def build_delivery_record(
    digest: str, *, channel: DeliveryChannelType, selected_urls: Sequence[str] | None = None,
    delivery_id: str | None = None, created_at: str | None = None,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS, hard_max_chars: int | None = None,
) -> DeliveryRecord:
    if channel == "terminal":
        chunks: tuple[DeliveryChunk, ...] = (DeliveryChunk(index=0, text=digest, job_urls=extract_job_urls(digest)),) if digest.strip() else ()
        digest_hash = compute_digest_hash(digest, preserve_exact=True)
    elif channel == "telegram":
        chunks = split_digest(digest, max_chars=max_chars, hard_max_chars=hard_max_chars)
        digest_hash = compute_digest_hash(digest, preserve_exact=False)
    else:
        raise ValueError(f"unsupported delivery channel: {channel!r}")

    resolved_urls = (
        tuple(dict.fromkeys(u for c in chunks for u in c.job_urls))
        if selected_urls is None
        else tuple(dict.fromkeys(u.strip() for u in selected_urls if u.strip()))
    )
    if not chunks and resolved_urls:
        raise ValueError("cannot build a zero-chunk delivery record with non-empty selected_urls")
    return DeliveryRecord(
        delivery_id=delivery_id or f"del-{uuid4().hex[:12]}",
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        channel=channel, digest_hash=digest_hash, selected_urls=resolved_urls,
        chunks=chunks, status="pending" if chunks else "delivered",
    )
