"""Typst CV and cover letter PDF renderer with atomic output and 1-page auto-compaction."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import typst

from job_crawler._common import fsync_directory
from job_crawler.documents.ats_check import extract_pdf_bytes_text
from job_crawler.documents.models import RenderBullet, RenderCoverLetterData, RenderCVData, RenderResult

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_CV_TEMPLATE = _TEMPLATES_DIR / "academic_quant_cv.typ"
DEFAULT_COVER_LETTER_TEMPLATE = _TEMPLATES_DIR / "clean_cover_letter.typ"


class DocumentRenderError(RuntimeError):
    """Raised when Typst compilation or PDF persistence fails."""

    def __init__(self, message: str, *, published: bool = False) -> None:
        super().__init__(message)
        self.published = published


def _validate_max_pages(max_pages: int) -> None:
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")


def _resolve_template(template_path: Path | None, default_template: Path) -> Path:
    resolved = Path(template_path) if template_path is not None else default_template
    if not resolved.exists() or not resolved.is_file():
        raise DocumentRenderError(f"Typst template not found: {resolved}")
    return resolved.resolve()


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = path.parent.resolve()
    target = resolved_parent / path.name
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=resolved_parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        try:
            fsync_directory(resolved_parent)
        except OSError as exc:
            raise DocumentRenderError(
                f"Rendered PDF was published to '{path}', but directory durability sync failed: {exc}",
                published=True,
            ) from exc
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _inspect_pdf_bytes(pdf_bytes: bytes, template_name: str) -> tuple[str, int]:
    try:
        return extract_pdf_bytes_text(pdf_bytes)
    except ValueError as exc:
        raise DocumentRenderError(f"Rendered PDF from '{template_name}' could not be parsed: {exc}") from exc


def _compile_typst(template: Path, payload: dict[str, Any], *, compact_level: int = 0) -> bytes:
    sys_inputs = {
        "data": json.dumps(payload, ensure_ascii=False),
        "compact_level": str(compact_level),
    }
    try:
        pdf_bytes = typst.compile(
            str(template),
            root=str(template.parent),
            sys_inputs=sys_inputs,
        )
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template.name}': {exc}") from exc

    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        raise DocumentRenderError(f"Typst compilation produced empty output for '{template.name}'.")
    return bytes(pdf_bytes)


def _visible_bullet_indices(bullets: tuple[RenderBullet, ...]) -> list[int]:
    return [idx for idx, b in enumerate(bullets) if b.text.strip()]


def _drop_lowest_priority_tail_bullet(data: RenderCVData) -> tuple[RenderCVData, str] | None:
    """Drop the lowest-priority (largest priority int) visible bullet from an entry with >1 visible bullet.

    Ties break toward projects over experiences, later entries, and tail bullets. Whitespace-only
    bullets are never rendered, so they neither count toward the minimum nor serve as candidates.
    """
    best_key: tuple[int, int, int, int] | None = None
    sections = (("experiences", data.experiences), ("projects", data.projects))
    for section_order, (_, entries) in enumerate(sections):
        for entry_idx, entry in enumerate(entries):
            visible = _visible_bullet_indices(entry.bullets)
            if len(visible) <= 1:
                continue
            for bullet_idx in visible:
                key = (entry.bullets[bullet_idx].priority, section_order, entry_idx, bullet_idx)
                if best_key is None or key > best_key:
                    best_key = key

    if best_key is None:
        return None

    _, section_order, entry_idx, bullet_idx = best_key
    field, entries = sections[section_order]
    target = entries[entry_idx]
    bullet = target.bullets[bullet_idx]
    step_label = f"drop_bullet:{bullet.id}" if bullet.id.strip() else f"drop_bullet:{field}:{entry_idx}:{bullet_idx}"
    kept = tuple(b for idx, b in enumerate(target.bullets) if idx != bullet_idx)
    updated = list(entries)
    updated[entry_idx] = target.model_copy(update={"bullets": kept})
    return data.model_copy(update={field: tuple(updated)}), step_label


def _finalize(
    out_path: Path,
    pdf_bytes: bytes,
    *,
    extracted_text: str,
    page_count: int,
    max_pages: int,
    compaction_steps: list[str],
) -> RenderResult:
    """Refuse to publish an over-length PDF, then write atomically and report in-memory inspection results."""
    if page_count > max_pages:
        steps = ", ".join(compaction_steps) or "none"
        raise DocumentRenderError(
            f"Rendered document has {page_count} pages, exceeding max_pages={max_pages} after compaction (steps: {steps})."
        )
    try:
        _atomic_write_bytes(out_path, pdf_bytes)
    except DocumentRenderError:
        raise
    except OSError as exc:
        raise DocumentRenderError(f"Failed to write rendered PDF to '{out_path}': {exc}", published=False) from exc
    return RenderResult(
        pdf_path=out_path,
        page_count=page_count,
        compacted=len(compaction_steps) > 0,
        compaction_steps=tuple(compaction_steps),
        extracted_text=extracted_text,
    )


def render_cv_pdf(
    data: RenderCVData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Compile a RenderCVData payload into an atomic PDF, auto-compacting to fit max_pages.

    Raises DocumentRenderError (leaving any existing output untouched) if it cannot fit.
    """
    _validate_max_pages(max_pages)
    template = _resolve_template(template_path, DEFAULT_CV_TEMPLATE)
    compaction_steps: list[str] = []
    current_data = data
    compact_level = 0

    def _build() -> tuple[bytes, str, int]:
        pdf = _compile_typst(template, current_data.model_dump(mode="json"), compact_level=compact_level)
        return (pdf, *_inspect_pdf_bytes(pdf, template.name))

    pdf_bytes, text, page_count = _build()
    for next_level in (1, 2):
        if page_count <= max_pages:
            break
        compact_level = next_level
        compaction_steps.append(f"compact_level={compact_level}")
        pdf_bytes, text, page_count = _build()

    while page_count > max_pages:
        dropped = _drop_lowest_priority_tail_bullet(current_data)
        if dropped is None:
            break
        current_data, step_label = dropped
        compaction_steps.append(step_label)
        pdf_bytes, text, page_count = _build()

    return _finalize(
        Path(output_pdf_path), pdf_bytes,
        extracted_text=text, page_count=page_count, max_pages=max_pages, compaction_steps=compaction_steps,
    )


def render_cover_letter_pdf(
    data: RenderCoverLetterData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Compile a RenderCoverLetterData payload into an atomic PDF, tightening layout if over max_pages.

    Raises DocumentRenderError (leaving any existing output untouched) if it cannot fit.
    """
    _validate_max_pages(max_pages)
    template = _resolve_template(template_path, DEFAULT_COVER_LETTER_TEMPLATE)
    compaction_steps: list[str] = []
    payload = data.model_dump(mode="json")

    pdf_bytes = _compile_typst(template, payload, compact_level=0)
    text, page_count = _inspect_pdf_bytes(pdf_bytes, template.name)
    for next_level in (1, 2):
        if page_count <= max_pages:
            break
        compaction_steps.append(f"compact_level={next_level}")
        pdf_bytes = _compile_typst(template, payload, compact_level=next_level)
        text, page_count = _inspect_pdf_bytes(pdf_bytes, template.name)

    return _finalize(
        Path(output_pdf_path), pdf_bytes,
        extracted_text=text, page_count=page_count, max_pages=max_pages, compaction_steps=compaction_steps,
    )
