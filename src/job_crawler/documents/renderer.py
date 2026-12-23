"""Typst CV and cover letter PDF renderer with atomic output and 1-page aesthetic auto-fitting."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typst

from job_crawler._common import fsync_directory
from job_crawler.documents.ats_check import extract_pdf_bytes_text
from job_crawler.documents.models import RenderCoverLetterData, RenderCVData, RenderResult

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_CV_TEMPLATE = _TEMPLATES_DIR / "academic_quant_cv.typ"
DEFAULT_COVER_LETTER_TEMPLATE = _TEMPLATES_DIR / "clean_cover_letter.typ"

_A4_HEIGHT_PT = 841.88976378
_PT_PER_IN = 72.0
_MM_PER_IN = 25.4
_TARGET_FILL_MIN = 0.88
_TARGET_FILL_MAX = 0.96
_CL_TARGET_FILL_MIN = 0.72
_CL_TARGET_FILL_MAX = 0.90

_SVG_TRANSFORM_RE = re.compile(r"(translate|scale|matrix|rotate)\(([^)]+)\)")
_SVG_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SVG_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def sanitize_cover_letter_sign_off(
    sign_off: str,
    *names: str,
    default_if_empty: str | None = None,
) -> str:
    """Strip duplicate candidate names from sign_off (standalone lines, inline tails, or punctuated)."""
    raw = (sign_off or "").strip()
    if not raw:
        return default_if_empty if default_if_empty is not None else ""

    clean_names = [n.strip() for n in names if n and n.strip()]
    if not clean_names:
        return raw

    def _norm(val: str) -> str:
        return re.sub(r"[\s,.;:!?]+", " ", val.strip()).strip().casefold()

    name_norms = {_norm(n) for n in clean_names if _norm(n)}
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    while lines and _norm(lines[-1]) in name_norms:
        lines.pop()

    if lines:
        last = lines[-1]
        for name in clean_names:
            inline_re = re.compile(
                rf"(?:,\s*|\s+){re.escape(name)}[\s,.;:!?]*$",
                re.IGNORECASE,
            )
            if inline_re.search(last):
                stripped = inline_re.sub("", last).strip().rstrip(".;:!")
                if stripped:
                    last = stripped if stripped.endswith(",") else f"{stripped},"
                else:
                    last = ""
                break
        if last:
            lines[-1] = last
        else:
            lines.pop()

    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return default_if_empty if default_if_empty is not None else ""
    return cleaned


@dataclass(frozen=True)
class _CVLayoutProfile:
    """Continuous typographic parameter set for rendering the CV template."""

    name: str
    font_size_pt: float
    leading_em: float
    section_gap_pt: float
    entry_gap_pt: float
    bullet_gap_pt: float
    margin_y_in: float
    margin_x_in: float
    compact_level: int

    def to_sys_inputs(self, data_json: str) -> dict[str, str]:
        return {
            "data": data_json,
            "compact_level": str(self.compact_level),
            "font_size_pt": f"{self.font_size_pt:g}",
            "leading_em": f"{self.leading_em:g}",
            "section_gap_pt": f"{self.section_gap_pt:g}",
            "entry_gap_pt": f"{self.entry_gap_pt:g}",
            "bullet_gap_pt": f"{self.bullet_gap_pt:g}",
            "margin_y_in": f"{self.margin_y_in:g}",
            "margin_x_in": f"{self.margin_x_in:g}",
        }


# Strictly monotonic spectrum from most spacious (index 0) to tightest readable (index 14).
# Every vertical and horizontal constraint moves in the same height-reducing direction so
# page_count and fill_ratio decrease monotonically with index, enabling fast binary search.
_CV_LAYOUT_PROFILES: tuple[_CVLayoutProfile, ...] = (
    _CVLayoutProfile("spacious_5", 11.0, 0.78, 14.0, 10.0, 6.0, 0.70, 0.68, 0),
    _CVLayoutProfile("spacious_4", 10.8, 0.73, 13.0, 9.2, 5.2, 0.66, 0.66, 0),
    _CVLayoutProfile("spacious_3", 10.6, 0.68, 12.2, 8.4, 4.5, 0.62, 0.64, 0),
    _CVLayoutProfile("spacious_2", 10.4, 0.64, 11.4, 7.6, 3.8, 0.59, 0.62, 0),
    _CVLayoutProfile("spacious_1", 10.2, 0.59, 10.4, 6.8, 3.2, 0.56, 0.61, 0),
    _CVLayoutProfile("balanced", 10.0, 0.55, 9.5, 6.0, 2.6, 0.53, 0.60, 0),
    _CVLayoutProfile("compact_1", 9.8, 0.52, 8.7, 5.4, 2.3, 0.50, 0.58, 1),
    _CVLayoutProfile("compact_2", 9.6, 0.50, 8.0, 4.9, 2.1, 0.48, 0.56, 1),
    _CVLayoutProfile("compact_3", 9.4, 0.48, 7.4, 4.5, 1.9, 0.46, 0.54, 1),
    _CVLayoutProfile("compact_4", 9.2, 0.46, 6.8, 4.1, 1.8, 0.44, 0.52, 1),
    _CVLayoutProfile("compact_5", 9.0, 0.45, 6.3, 3.8, 1.7, 0.42, 0.51, 2),
    _CVLayoutProfile("compact_6", 8.85, 0.44, 5.9, 3.5, 1.6, 0.41, 0.50, 2),
    _CVLayoutProfile("compact_7", 8.7, 0.43, 5.5, 3.3, 1.55, 0.40, 0.49, 2),
    _CVLayoutProfile("compact_8", 8.55, 0.425, 5.2, 3.15, 1.52, 0.39, 0.485, 2),
    _CVLayoutProfile("compact_9", 8.4, 0.42, 5.0, 3.0, 1.5, 0.38, 0.48, 2),
)
_DEFAULT_PROFILE_INDEX = 5


@dataclass(frozen=True)
class _CoverLetterLayoutProfile:
    """Continuous typographic parameter set for rendering the Rystad-inspired cover letter."""

    name: str
    font_size_pt: float
    leading_em: float
    par_spacing_em: float
    block_gap_pt: float
    margin_y_mm: float
    margin_x_mm: float
    compact_level: int

    @property
    def margin_y_in(self) -> float:
        return self.margin_y_mm / _MM_PER_IN

    def to_sys_inputs(self, data_json: str) -> dict[str, str]:
        return {
            "data": data_json,
            "compact_level": str(self.compact_level),
            "font_size_pt": f"{self.font_size_pt:g}",
            "leading_em": f"{self.leading_em:g}",
            "par_spacing_em": f"{self.par_spacing_em:g}",
            "block_gap_pt": f"{self.block_gap_pt:g}",
            "margin_y_mm": f"{self.margin_y_mm:g}",
            "margin_x_mm": f"{self.margin_x_mm:g}",
        }


# Strictly monotonic spectrum from Rystad flagship spacious (index 0) to tightest readable (index 10).
_COVER_LETTER_LAYOUT_PROFILES: tuple[_CoverLetterLayoutProfile, ...] = (
    _CoverLetterLayoutProfile("spacious_2", 11.2, 0.72, 1.15, 13.0, 26.0, 25.0, 0),
    _CoverLetterLayoutProfile("spacious_1", 11.0, 0.69, 1.10, 12.0, 25.0, 24.5, 0),
    _CoverLetterLayoutProfile("balanced", 10.8, 0.66, 1.05, 11.0, 24.0, 24.0, 0),
    _CoverLetterLayoutProfile("compact_1", 10.5, 0.62, 0.98, 10.2, 22.0, 22.5, 1),
    _CoverLetterLayoutProfile("compact_2", 10.2, 0.59, 0.92, 9.6, 20.0, 21.0, 1),
    _CoverLetterLayoutProfile("compact_3", 9.9, 0.56, 0.86, 9.0, 18.0, 19.5, 1),
    _CoverLetterLayoutProfile("compact_4", 9.6, 0.54, 0.80, 8.4, 16.5, 18.5, 1),
    _CoverLetterLayoutProfile("compact_5", 9.4, 0.52, 0.76, 7.8, 15.0, 17.5, 2),
    _CoverLetterLayoutProfile("compact_6", 9.2, 0.50, 0.72, 7.2, 14.0, 16.5, 2),
    _CoverLetterLayoutProfile("compact_7", 9.0, 0.48, 0.68, 6.8, 13.0, 15.5, 2),
    _CoverLetterLayoutProfile("compact_8", 8.8, 0.46, 0.64, 6.4, 12.0, 15.0, 2),
)
_DEFAULT_CL_PROFILE_INDEX = 2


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


def _create_compiler(template: Path) -> typst.Compiler:
    try:
        return typst.Compiler(str(template), root=str(template.parent))
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template.name}': {exc}") from exc


def _compile_svg_pages(
    compiler: typst.Compiler,
    template_name: str,
    sys_inputs: dict[str, str],
) -> list[bytes]:
    try:
        raw = compiler.compile(format="svg", sys_inputs=sys_inputs)
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template_name}': {exc}") from exc

    if isinstance(raw, (bytes, bytearray)):
        pages = [bytes(raw)] if raw else []
    elif isinstance(raw, list):
        pages = [bytes(page) for page in raw if isinstance(page, (bytes, bytearray)) and page]
    else:
        pages = []

    if not pages:
        raise DocumentRenderError(f"Typst compilation produced empty SVG output for '{template_name}'.")
    return pages


def _compile_pdf_bytes(
    compiler: typst.Compiler,
    template_name: str,
    sys_inputs: dict[str, str],
) -> bytes:
    try:
        pdf_bytes = compiler.compile(format="pdf", sys_inputs=sys_inputs)
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template_name}': {exc}") from exc

    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        raise DocumentRenderError(f"Typst compilation produced empty output for '{template_name}'.")
    return bytes(pdf_bytes)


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


def _parse_svg_float(raw: str | None, default: float = 0.0) -> float:
    if not raw:
        return default
    match = _SVG_NUM_RE.search(raw)
    return float(match.group(0)) if match else default


def _apply_svg_transform(
    transform: str,
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    f: float,
) -> tuple[float, float, float, float, float, float]:
    """Compose an SVG transform attribute onto an existing 2D affine matrix."""
    for fn, args_str in _SVG_TRANSFORM_RE.findall(transform):
        nums = [float(n) for n in _SVG_NUM_RE.findall(args_str)]
        if fn == "translate" and nums:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            e, f = a * tx + c * ty + e, b * tx + d * ty + f
        elif fn == "scale" and nums:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            a, b, c, d = a * sx, b * sx, c * sy, d * sy
        elif fn == "matrix" and len(nums) >= 6:
            a2, b2, c2, d2, e2, f2 = nums[:6]
            a, b, c, d, e, f = (
                a * a2 + c * b2,
                b * a2 + d * b2,
                a * c2 + c * d2,
                b * c2 + d * d2,
                a * e2 + c * f2 + e,
                b * e2 + d * f2 + f,
            )
        elif fn == "rotate" and nums:
            rad = math.radians(nums[0])
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                e, f = a * cx + c * cy + e, b * cx + d * cy + f
            a, b, c, d = (
                a * cos_a + c * sin_a,
                b * cos_a + d * sin_a,
                -a * sin_a + c * cos_a,
                -b * sin_a + d * cos_a,
            )
            if len(nums) >= 3:
                cx, cy = -nums[1], -nums[2]
                e, f = a * cx + c * cy + e, b * cx + d * cy + f
    return a, b, c, d, e, f


def _svg_path_bbox(path_data: str) -> tuple[float, float, float, float] | None:
    """Compute the local (min_x, min_y, max_x, max_y) bounding box of an SVG path d string."""
    tokens = _SVG_PATH_TOKEN_RE.findall(path_data)
    if not tokens:
        return None

    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    x = y = start_x = start_y = 0.0
    cmd = ""
    idx = 0
    count = len(tokens)

    def _include(px: float, py: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        if px < min_x:
            min_x = px
        if px > max_x:
            max_x = px
        if py < min_y:
            min_y = py
        if py > max_y:
            max_y = py

    while idx < count:
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                x, y = start_x, start_y
                continue
        if not cmd:
            break

        if cmd in ("M", "m"):
            if idx + 1 >= count:
                break
            dx, dy = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                x += dx
                y += dy
            else:
                x, y = dx, dy
            start_x, start_y = x, y
            # Subsequent coordinate pairs after M/m are implicit L/l segments.
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l", "T", "t"):
            if idx + 1 >= count:
                break
            _include(x, y)
            dx, dy = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd.islower():
                x += dx
                y += dy
            else:
                x, y = dx, dy
            _include(x, y)
        elif cmd in ("H", "h"):
            _include(x, y)
            dx = float(tokens[idx])
            idx += 1
            x = x + dx if cmd == "h" else dx
            _include(x, y)
        elif cmd in ("V", "v"):
            _include(x, y)
            dy = float(tokens[idx])
            idx += 1
            y = y + dy if cmd == "v" else dy
            _include(x, y)
        elif cmd in ("C", "c"):
            if idx + 5 >= count:
                break
            _include(x, y)
            x1, y1, x2, y2, x3, y3 = (float(tokens[idx + k]) for k in range(6))
            idx += 6
            if cmd == "c":
                x1, y1 = x + x1, y + y1
                x2, y2 = x + x2, y + y2
                x3, y3 = x + x3, y + y3
            _include(x1, y1)
            _include(x2, y2)
            _include(x3, y3)
            x, y = x3, y3
        elif cmd in ("S", "s", "Q", "q"):
            if idx + 3 >= count:
                break
            _include(x, y)
            x1, y1, x2, y2 = (float(tokens[idx + k]) for k in range(4))
            idx += 4
            if cmd.islower():
                x1, y1 = x + x1, y + y1
                x2, y2 = x + x2, y + y2
            _include(x1, y1)
            _include(x2, y2)
            x, y = x2, y2
        elif cmd in ("A", "a"):
            if idx + 6 >= count:
                break
            _include(x, y)
            rx = abs(float(tokens[idx]))
            ry = abs(float(tokens[idx + 1]))
            ex, ey = float(tokens[idx + 5]), float(tokens[idx + 6])
            idx += 7
            if cmd == "a":
                ex, ey = x + ex, y + ey
            _include(ex, ey)
            _include(min(x, ex) - rx, min(y, ey) - ry)
            _include(max(x, ex) + rx, max(y, ey) + ry)
            x, y = ex, ey
        else:
            idx += 1

    if math.isinf(min_x):
        return None
    return (min_x, min_y, max_x, max_y)


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    f: float,
) -> tuple[float, float, float, float]:
    """Transform all four corners of a local bounding box through a 2D affine matrix."""
    x0, y0, x1, y1 = bbox
    xs = (
        a * x0 + c * y0 + e,
        a * x1 + c * y0 + e,
        a * x0 + c * y1 + e,
        a * x1 + c * y1 + e,
    )
    ys = (
        b * x0 + d * y0 + f,
        b * x1 + d * y0 + f,
        b * x0 + d * y1 + f,
        b * x1 + d * y1 + f,
    )
    return (min(xs), min(ys), max(xs), max(ys))


def _collect_svg_bbox(
    root: ET.Element,
    symbol_bounds: dict[str, tuple[float, float, float, float]],
    *,
    skip_defs: bool,
    skip_root_white_bg: bool,
) -> tuple[float, float, float, float] | None:
    """Collect transformed ink bounding box (min_x, min_y, max_x, max_y) across an SVG subtree."""
    min_x = min_y = math.inf
    max_x = max_y = -math.inf

    def _merge(box: tuple[float, float, float, float]) -> None:
        nonlocal min_x, min_y, max_x, max_y
        if box[0] < min_x:
            min_x = box[0]
        if box[1] < min_y:
            min_y = box[1]
        if box[2] > max_x:
            max_x = box[2]
        if box[3] > max_y:
            max_y = box[3]

    def _walk(
        elem: ET.Element,
        a: float,
        b: float,
        c: float,
        d: float,
        e: float,
        f: float,
        *,
        is_root_child: bool = False,
    ) -> None:
        tag = elem.tag.rsplit("}", 1)[-1]
        if skip_defs and tag == "defs":
            return

        transform = elem.attrib.get("transform")
        if transform:
            a, b, c, d, e, f = _apply_svg_transform(transform, a, b, c, d, e, f)

        if tag == "use":
            ux = _parse_svg_float(elem.attrib.get("x"))
            uy = _parse_svg_float(elem.attrib.get("y"))
            href = elem.attrib.get("href") or elem.attrib.get(_XLINK_HREF, "")
            local_box = symbol_bounds.get(href[1:]) if href.startswith("#") else None
            if local_box is not None:
                shifted = (local_box[0] + ux, local_box[1] + uy, local_box[2] + ux, local_box[3] + uy)
                _merge(_transform_bbox(shifted, a, b, c, d, e, f))
            else:
                _merge(_transform_bbox((ux, uy, ux, uy), a, b, c, d, e, f))
        elif tag == "path":
            fill = elem.attrib.get("fill", "").strip().lower()
            stroke = elem.attrib.get("stroke", "").strip().lower()
            is_white_bg = skip_root_white_bg and is_root_child and fill in ("#ffffff", "white") and stroke in ("", "none")
            if not is_white_bg:
                local_box = _svg_path_bbox(elem.attrib.get("d", ""))
                if local_box is not None:
                    pad = _parse_svg_float(elem.attrib.get("stroke-width")) * 0.5 if stroke not in ("", "none") else 0.0
                    padded = (local_box[0] - pad, local_box[1] - pad, local_box[2] + pad, local_box[3] + pad)
                    _merge(_transform_bbox(padded, a, b, c, d, e, f))
        elif tag == "line":
            x1 = _parse_svg_float(elem.attrib.get("x1"))
            y1 = _parse_svg_float(elem.attrib.get("y1"))
            x2 = _parse_svg_float(elem.attrib.get("x2"))
            y2 = _parse_svg_float(elem.attrib.get("y2"))
            pad = _parse_svg_float(elem.attrib.get("stroke-width")) * 0.5
            _merge(_transform_bbox((min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad), a, b, c, d, e, f))
        elif tag == "rect":
            fill = elem.attrib.get("fill", "").strip().lower()
            stroke = elem.attrib.get("stroke", "").strip().lower()
            is_white_bg = skip_root_white_bg and is_root_child and fill in ("#ffffff", "white") and stroke in ("", "none")
            if not is_white_bg:
                rx = _parse_svg_float(elem.attrib.get("x"))
                ry = _parse_svg_float(elem.attrib.get("y"))
                rw = _parse_svg_float(elem.attrib.get("width"))
                rh = _parse_svg_float(elem.attrib.get("height"))
                pad = _parse_svg_float(elem.attrib.get("stroke-width")) * 0.5 if stroke not in ("", "none") else 0.0
                _merge(_transform_bbox((rx - pad, ry - pad, rx + rw + pad, ry + rh + pad), a, b, c, d, e, f))

        child_is_root = tag == "svg"
        for child in elem:
            _walk(child, a, b, c, d, e, f, is_root_child=child_is_root)

    _walk(root, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if math.isinf(min_x):
        return None
    return (min_x, min_y, max_x, max_y)


def _measure_svg_fill_ratio(svg_bytes: bytes, *, margin_y_in: float) -> float:
    """Measure the fraction of printable vertical page height covered by rendered SVG ink geometry."""
    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError as exc:
        raise DocumentRenderError(f"Rendered SVG could not be parsed for layout measurement: {exc}") from exc

    vb_nums = [float(n) for n in _SVG_NUM_RE.findall(root.attrib.get("viewBox", ""))]
    page_height = vb_nums[3] if len(vb_nums) >= 4 and vb_nums[3] > 0 else _A4_HEIGHT_PT

    # Pre-compute local geometric bounds for every symbol/shape defined under <defs>.
    symbol_bounds: dict[str, tuple[float, float, float, float]] = {}
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "defs":
            for def_elem in elem:
                def_id = def_elem.attrib.get("id")
                if not def_id:
                    continue
                bbox = _collect_svg_bbox(def_elem, symbol_bounds, skip_defs=False, skip_root_white_bg=False)
                if bbox is not None:
                    symbol_bounds[def_id] = bbox

    ink_bbox = _collect_svg_bbox(root, symbol_bounds, skip_defs=True, skip_root_white_bg=True)
    if ink_bbox is None:
        return 0.0

    max_y = ink_bbox[3]
    margin_y_pt = margin_y_in * _PT_PER_IN
    printable_height = page_height - 2.0 * margin_y_pt
    if printable_height <= 0.0 or max_y <= margin_y_pt:
        return 0.0
    ratio = (max_y - margin_y_pt) / printable_height
    return round(min(1.0, max(0.0, ratio)), 4)


def _fill_band_penalty(
    fill_ratio: float,
    *,
    min_fill: float = _TARGET_FILL_MIN,
    max_fill: float = _TARGET_FILL_MAX,
) -> float:
    """Distance outside the ideal printable fill band [min_fill, max_fill] (0.0 inside the band)."""
    if fill_ratio < min_fill:
        return min_fill - fill_ratio
    if fill_ratio > max_fill:
        return fill_ratio - max_fill
    return 0.0


def _finalize(
    out_path: Path,
    pdf_bytes: bytes,
    *,
    extracted_text: str,
    page_count: int,
    max_pages: int,
    compaction_steps: list[str],
    fill_ratio: float | None = None,
    font_size_pt: float | None = None,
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
        fill_ratio=fill_ratio,
        font_size_pt=font_size_pt,
    )


def render_cv_pdf(
    data: RenderCVData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Compile a RenderCVData payload into an atomic PDF with smooth typographic auto-fitting.

    When max_pages == 1, binary-searches an ordered typographic profile spectrum to both compact
    dense CVs onto 1 page and expand sparse CVs for balanced vertical coverage (~88%-96%) without
    ever deleting experiences, projects, or bullets. Raises DocumentRenderError (leaving any
    existing output untouched) if even the tightest readable profile still exceeds max_pages.
    """
    _validate_max_pages(max_pages)
    template = _resolve_template(template_path, DEFAULT_CV_TEMPLATE)
    data_json = json.dumps(data.model_dump(mode="json"), ensure_ascii=False)
    compiler = _create_compiler(template)
    profiles = _CV_LAYOUT_PROFILES

    probe_cache: dict[int, tuple[int, float | None]] = {}

    def _probe(idx: int) -> tuple[int, float | None]:
        cached = probe_cache.get(idx)
        if cached is not None:
            return cached
        profile = profiles[idx]
        svg_pages = _compile_svg_pages(compiler, template.name, profile.to_sys_inputs(data_json))
        page_count = len(svg_pages)
        fill: float | None = None
        if page_count <= max_pages:
            fill = _measure_svg_fill_ratio(
                svg_pages[0],
                margin_y_in=profile.margin_y_in,
            )
        result = (page_count, fill)
        probe_cache[idx] = result
        return result

    if max_pages == 1:
        lo, hi = 0, len(profiles) - 1
        first_fit: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            pages, _ = _probe(mid)
            if pages <= 1:
                first_fit = mid
                hi = mid - 1
            else:
                lo = mid + 1

        if first_fit is None:
            selected_idx = len(profiles) - 1
        else:
            selected_idx = first_fit
            _, selected_fill = _probe(first_fit)
            if selected_fill is not None and selected_fill > _TARGET_FILL_MAX:
                # Content fits on 1 page but sits very close to the bottom margin; step slightly
                # tighter (at most 2 profiles) to land inside the aesthetic fill band if possible.
                for cand_idx in range(first_fit + 1, min(first_fit + 3, len(profiles))):
                    cand_pages, cand_fill = _probe(cand_idx)
                    if cand_pages > 1 or cand_fill is None:
                        continue
                    if _TARGET_FILL_MIN <= cand_fill <= _TARGET_FILL_MAX:
                        selected_idx = cand_idx
                        selected_fill = cand_fill
                        break
                    if _fill_band_penalty(cand_fill) < _fill_band_penalty(selected_fill):
                        selected_idx = cand_idx
                        selected_fill = cand_fill
                    if cand_fill < _TARGET_FILL_MIN:
                        break
    else:
        default_pages, _ = _probe(_DEFAULT_PROFILE_INDEX)
        if default_pages <= max_pages:
            selected_idx = _DEFAULT_PROFILE_INDEX
        else:
            lo, hi = _DEFAULT_PROFILE_INDEX + 1, len(profiles) - 1
            first_fit = None
            while lo <= hi:
                mid = (lo + hi) // 2
                pages, _ = _probe(mid)
                if pages <= max_pages:
                    first_fit = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            selected_idx = first_fit if first_fit is not None else len(profiles) - 1

    # Compile final PDF and verify page count directly against PDF bytes.
    profile = profiles[selected_idx]
    pdf_bytes = _compile_pdf_bytes(compiler, template.name, profile.to_sys_inputs(data_json))
    text, pdf_page_count = _inspect_pdf_bytes(pdf_bytes, template.name)

    while pdf_page_count > max_pages and selected_idx + 1 < len(profiles):
        selected_idx += 1
        profile = profiles[selected_idx]
        pdf_bytes = _compile_pdf_bytes(compiler, template.name, profile.to_sys_inputs(data_json))
        text, pdf_page_count = _inspect_pdf_bytes(pdf_bytes, template.name)

    final_fill: float | None = None
    if pdf_page_count <= max_pages:
        cached = probe_cache.get(selected_idx)
        if cached is not None and cached[1] is not None:
            final_fill = cached[1]
        else:
            _, final_fill = _probe(selected_idx)

    compaction_steps: list[str] = []
    if selected_idx > _DEFAULT_PROFILE_INDEX:
        compaction_steps.append(
            f"typographic_fit:{profile.name}(font={profile.font_size_pt:g}pt,leading={profile.leading_em:g}em)"
        )

    return _finalize(
        Path(output_pdf_path),
        pdf_bytes,
        extracted_text=text,
        page_count=pdf_page_count,
        max_pages=max_pages,
        compaction_steps=compaction_steps,
        fill_ratio=final_fill,
        font_size_pt=profile.font_size_pt,
    )


def render_cover_letter_pdf(
    data: RenderCoverLetterData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Compile a RenderCoverLetterData payload into an atomic PDF with smooth typographic auto-fitting.

    When max_pages == 1, binary-searches an ordered Rystad-inspired layout spectrum to keep
    typical letters spacious and airy (~72%-90% fill) while smoothly compacting longer letters
    onto 1 page. Raises DocumentRenderError (leaving any existing output untouched) if it cannot fit.
    """
    _validate_max_pages(max_pages)
    template = _resolve_template(template_path, DEFAULT_COVER_LETTER_TEMPLATE)
    sanitized_sign_off = sanitize_cover_letter_sign_off(
        data.sign_off,
        data.signature_name,
        data.name,
    )
    normalized_data = (
        data
        if sanitized_sign_off == data.sign_off
        else data.model_copy(update={"sign_off": sanitized_sign_off})
    )
    data_json = json.dumps(normalized_data.model_dump(mode="json"), ensure_ascii=False)
    compiler = _create_compiler(template)
    profiles = _COVER_LETTER_LAYOUT_PROFILES

    probe_cache: dict[int, tuple[int, float | None]] = {}

    def _probe(idx: int) -> tuple[int, float | None]:
        cached = probe_cache.get(idx)
        if cached is not None:
            return cached
        profile = profiles[idx]
        svg_pages = _compile_svg_pages(compiler, template.name, profile.to_sys_inputs(data_json))
        page_count = len(svg_pages)
        fill: float | None = None
        if page_count <= max_pages:
            fill = _measure_svg_fill_ratio(
                svg_pages[0],
                margin_y_in=profile.margin_y_in,
            )
        result = (page_count, fill)
        probe_cache[idx] = result
        return result

    if max_pages == 1:
        lo, hi = 0, len(profiles) - 1
        first_fit: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            pages, _ = _probe(mid)
            if pages <= 1:
                first_fit = mid
                hi = mid - 1
            else:
                lo = mid + 1

        if first_fit is None:
            selected_idx = len(profiles) - 1
        else:
            selected_idx = first_fit
            _, selected_fill = _probe(first_fit)
            if selected_fill is not None and selected_fill > _CL_TARGET_FILL_MAX:
                for cand_idx in range(first_fit + 1, min(first_fit + 3, len(profiles))):
                    cand_pages, cand_fill = _probe(cand_idx)
                    if cand_pages > 1 or cand_fill is None:
                        continue
                    if _CL_TARGET_FILL_MIN <= cand_fill <= _CL_TARGET_FILL_MAX:
                        selected_idx = cand_idx
                        selected_fill = cand_fill
                        break
                    if _fill_band_penalty(
                        cand_fill, min_fill=_CL_TARGET_FILL_MIN, max_fill=_CL_TARGET_FILL_MAX
                    ) < _fill_band_penalty(
                        selected_fill, min_fill=_CL_TARGET_FILL_MIN, max_fill=_CL_TARGET_FILL_MAX
                    ):
                        selected_idx = cand_idx
                        selected_fill = cand_fill
                    if cand_fill < _CL_TARGET_FILL_MIN:
                        break
    else:
        default_pages, _ = _probe(_DEFAULT_CL_PROFILE_INDEX)
        if default_pages <= max_pages:
            selected_idx = _DEFAULT_CL_PROFILE_INDEX
        else:
            lo, hi = _DEFAULT_CL_PROFILE_INDEX + 1, len(profiles) - 1
            first_fit = None
            while lo <= hi:
                mid = (lo + hi) // 2
                pages, _ = _probe(mid)
                if pages <= max_pages:
                    first_fit = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            selected_idx = first_fit if first_fit is not None else len(profiles) - 1

    profile = profiles[selected_idx]
    pdf_bytes = _compile_pdf_bytes(compiler, template.name, profile.to_sys_inputs(data_json))
    text, pdf_page_count = _inspect_pdf_bytes(pdf_bytes, template.name)

    while pdf_page_count > max_pages and selected_idx + 1 < len(profiles):
        selected_idx += 1
        profile = profiles[selected_idx]
        pdf_bytes = _compile_pdf_bytes(compiler, template.name, profile.to_sys_inputs(data_json))
        text, pdf_page_count = _inspect_pdf_bytes(pdf_bytes, template.name)

    final_fill: float | None = None
    if pdf_page_count <= max_pages:
        cached = probe_cache.get(selected_idx)
        if cached is not None and cached[1] is not None:
            final_fill = cached[1]
        else:
            _, final_fill = _probe(selected_idx)

    compaction_steps: list[str] = []
    if selected_idx > _DEFAULT_CL_PROFILE_INDEX:
        compaction_steps.append(
            f"typographic_fit:{profile.name}(font={profile.font_size_pt:g}pt,leading={profile.leading_em:g}em)"
        )

    return _finalize(
        Path(output_pdf_path),
        pdf_bytes,
        extracted_text=text,
        page_count=pdf_page_count,
        max_pages=max_pages,
        compaction_steps=compaction_steps,
        fill_ratio=final_fill,
        font_size_pt=profile.font_size_pt,
    )
