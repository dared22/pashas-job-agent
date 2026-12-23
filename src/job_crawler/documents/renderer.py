"""Typst CV and cover letter PDF renderer with atomic output and 1-page aesthetic auto-fitting."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import typst

from job_crawler._common import atomic_write_bytes, fsync_directory
from job_crawler.documents.ats_check import extract_pdf_bytes_text
from job_crawler.documents.models import RenderCoverLetterData, RenderCVData, RenderResult

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_CV_TEMPLATE = _TEMPLATES_DIR / "academic_quant_cv.typ"
DEFAULT_COVER_LETTER_TEMPLATE = _TEMPLATES_DIR / "clean_cover_letter.typ"
_A4_HEIGHT_PT, _PT_PER_IN, _TARGET_FILL_MIN, _TARGET_FILL_MAX = 841.88976378, 72.0, 0.88, 0.96
_MM_PER_IN = 25.4
_CL_TARGET_FILL_MIN, _CL_TARGET_FILL_MAX = 0.72, 0.90
_SVG_TRANSFORM_RE = re.compile(r"(translate|scale|matrix|rotate)\(([^)]+)\)")
_SVG_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SVG_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_PATH_PAIR_ARITY = {"L": 2, "T": 2, "C": 6, "S": 4, "Q": 4}
_BBox = tuple[float, float, float, float]
_Affine = tuple[float, float, float, float, float, float]


class _CVLayoutProfile(NamedTuple):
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
            **{k: f"{getattr(self, k):g}" for k in self._fields[1:-1]},
        }


# Monotonic spectrum from most spacious (0) to tightest readable (14) for binary-search fitting.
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


class _CoverLetterLayoutProfile(NamedTuple):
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


class DocumentRenderError(RuntimeError):
    """Raised when Typst compilation or PDF persistence fails."""

    def __init__(self, message: str, *, published: bool = False) -> None:
        super().__init__(message)
        self.published = published


def _prepare_compiler(
    template_path: Path | None, default_template: Path, max_pages: int
) -> tuple[Path, typst.Compiler]:
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    resolved = Path(template_path) if template_path is not None else default_template
    if not resolved.exists() or not resolved.is_file():
        raise DocumentRenderError(f"Typst template not found: {resolved}")
    template = resolved.resolve()
    try:
        return template, typst.Compiler(str(template), root=str(template.parent))
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template.name}': {exc}") from exc


def _compile_format(
    compiler: typst.Compiler, template_name: str, fmt: str, sys_inputs: dict[str, str]
) -> list[bytes]:
    try:
        raw = compiler.compile(format=fmt, sys_inputs=sys_inputs)
    except Exception as exc:
        raise DocumentRenderError(f"Typst compilation failed for '{template_name}': {exc}") from exc
    if isinstance(raw, (bytes, bytearray)):
        pages = [bytes(raw)] if raw else []
    elif isinstance(raw, list):
        pages = [bytes(p) for p in raw if isinstance(p, (bytes, bytearray)) and p]
    else:
        pages = []
    if not pages:
        raise DocumentRenderError(
            f"Typst compilation produced empty {'SVG ' if fmt == 'svg' else ''}output for '{template_name}'."
        )
    return pages


def _compile_pdf(
    compiler: typst.Compiler, template_name: str, sys_inputs: dict[str, str]
) -> tuple[bytes, str, int]:
    pdf_bytes = _compile_format(compiler, template_name, "pdf", sys_inputs)[0]
    try:
        text, pages = extract_pdf_bytes_text(pdf_bytes)
        return pdf_bytes, text, pages
    except ValueError as exc:
        raise DocumentRenderError(
            f"Rendered PDF from '{template_name}' could not be parsed: {exc}"
        ) from exc


def _parse_svg_float(raw: str | None) -> float:
    return float(m.group(0)) if raw and (m := _SVG_NUM_RE.search(raw)) else 0.0


def _compose(m: _Affine, t: _Affine) -> _Affine:
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = t
    return (
        a * a2 + c * b2,
        b * a2 + d * b2,
        a * c2 + c * d2,
        b * c2 + d * d2,
        a * e2 + c * f2 + e,
        b * e2 + d * f2 + f,
    )


def _apply_svg_transform(transform: str, m: _Affine) -> _Affine:
    for fn, args_str in _SVG_TRANSFORM_RE.findall(transform):
        nums = [float(n) for n in _SVG_NUM_RE.findall(args_str)]
        if fn == "translate" and nums:
            m = _compose(m, (1.0, 0.0, 0.0, 1.0, nums[0], nums[1] if len(nums) >= 2 else 0.0))
        elif fn == "scale" and nums:
            m = _compose(m, (nums[0], 0.0, 0.0, nums[1] if len(nums) >= 2 else nums[0], 0.0, 0.0))
        elif fn == "matrix" and len(nums) >= 6:
            m = _compose(m, (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]))
        elif fn == "rotate" and nums:
            ca, sa = math.cos(math.radians(nums[0])), math.sin(math.radians(nums[0]))
            if len(nums) >= 3:
                m = _compose(m, (1.0, 0.0, 0.0, 1.0, nums[1], nums[2]))
            m = _compose(m, (ca, sa, -sa, ca, 0.0, 0.0))
            if len(nums) >= 3:
                m = _compose(m, (1.0, 0.0, 0.0, 1.0, -nums[1], -nums[2]))
    return m


def _svg_path_bbox(path_data: str) -> _BBox | None:
    """Compute local (min_x, min_y, max_x, max_y) bounding box of an SVG path d string."""
    tokens = _SVG_PATH_TOKEN_RE.findall(path_data)
    if not tokens:
        return None
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    x = y = sx = sy = 0.0
    cmd, idx, n = "", 0, len(tokens)

    def _inc(px: float, py: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        min_x, max_x, min_y, max_y = min(min_x, px), max(max_x, px), min(min_y, py), max(max_y, py)

    while idx < n:
        if tokens[idx].isalpha():
            cmd, idx = tokens[idx], idx + 1
            if cmd in ("Z", "z"):
                x, y = sx, sy
                continue
        if not cmd:
            break
        rel, op = cmd.islower(), cmd.upper()
        if op == "M":
            if idx + 1 >= n:
                break
            dx, dy = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            x, y = (x + dx, y + dy) if rel else (dx, dy)
            sx, sy, cmd = x, y, ("l" if rel else "L")
        elif arity := _PATH_PAIR_ARITY.get(op):
            if idx + arity - 1 >= n:
                break
            _inc(x, y)
            vals = [float(tokens[idx + k]) for k in range(arity)]
            idx += arity
            for k in range(0, arity, 2):
                _inc(x + vals[k] if rel else vals[k], y + vals[k + 1] if rel else vals[k + 1])
            x, y = (x + vals[-2], y + vals[-1]) if rel else (vals[-2], vals[-1])
        elif op in ("H", "V"):
            _inc(x, y)
            val, idx = float(tokens[idx]), idx + 1
            x, y = ((x + val if rel else val), y) if op == "H" else (x, (y + val if rel else val))
            _inc(x, y)
        elif op == "A":
            if idx + 6 >= n:
                break
            _inc(x, y)
            rx, ry, ex, ey = (
                abs(float(tokens[idx])),
                abs(float(tokens[idx + 1])),
                float(tokens[idx + 5]),
                float(tokens[idx + 6]),
            )
            idx += 7
            ex, ey = (x + ex, y + ey) if rel else (ex, ey)
            _inc(ex, ey)
            _inc(min(x, ex) - rx, min(y, ey) - ry)
            _inc(max(x, ex) + rx, max(y, ey) + ry)
            x, y = ex, ey
        else:
            idx += 1
    return None if math.isinf(min_x) else (min_x, min_y, max_x, max_y)


def _collect_svg_bbox(
    root: ET.Element,
    symbol_bounds: dict[str, _BBox],
    *,
    skip_defs: bool,
    skip_root_white_bg: bool,
) -> _BBox | None:
    min_x = min_y = math.inf
    max_x = max_y = -math.inf

    def _merge(box: _BBox, m: _Affine) -> None:
        nonlocal min_x, min_y, max_x, max_y
        x0, y0, x1, y1 = box
        a, b, c, d, e, f = m
        xs = (a * x0 + c * y0 + e, a * x1 + c * y0 + e, a * x0 + c * y1 + e, a * x1 + c * y1 + e)
        ys = (b * x0 + d * y0 + f, b * x1 + d * y0 + f, b * x0 + d * y1 + f, b * x1 + d * y1 + f)
        min_x, min_y, max_x, max_y = (
            min(min_x, *xs),
            min(min_y, *ys),
            max(max_x, *xs),
            max(max_y, *ys),
        )

    def _walk(elem: ET.Element, m: _Affine, is_root_child: bool = False) -> None:
        tag = elem.tag.rsplit("}", 1)[-1]
        if skip_defs and tag == "defs":
            return
        if transform := elem.attrib.get("transform"):
            m = _apply_svg_transform(transform, m)
        if tag == "use":
            ux, uy = _parse_svg_float(elem.attrib.get("x")), _parse_svg_float(elem.attrib.get("y"))
            href = elem.attrib.get("href") or elem.attrib.get(_XLINK_HREF, "")
            lb = symbol_bounds.get(href[1:]) if href.startswith("#") else None
            _merge((lb[0] + ux, lb[1] + uy, lb[2] + ux, lb[3] + uy) if lb else (ux, uy, ux, uy), m)
        elif tag in ("path", "rect"):
            fill, stroke = (
                elem.attrib.get("fill", "").strip().lower(),
                elem.attrib.get("stroke", "").strip().lower(),
            )
            if not (
                skip_root_white_bg
                and is_root_child
                and fill in ("#ffffff", "white")
                and stroke in ("", "none")
            ):
                pad = (
                    _parse_svg_float(elem.attrib.get("stroke-width")) * 0.5
                    if stroke not in ("", "none")
                    else 0.0
                )
                lb = (
                    _svg_path_bbox(elem.attrib.get("d", ""))
                    if tag == "path"
                    else (
                        (rx := _parse_svg_float(elem.attrib.get("x"))),
                        (ry := _parse_svg_float(elem.attrib.get("y"))),
                        rx + _parse_svg_float(elem.attrib.get("width")),
                        ry + _parse_svg_float(elem.attrib.get("height")),
                    )
                )
                if lb is not None:
                    _merge((lb[0] - pad, lb[1] - pad, lb[2] + pad, lb[3] + pad), m)
        elif tag == "line":
            x1, y1, x2, y2 = (
                _parse_svg_float(elem.attrib.get(k)) for k in ("x1", "y1", "x2", "y2")
            )
            pad = _parse_svg_float(elem.attrib.get("stroke-width")) * 0.5
            _merge((min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad), m)
        for child in elem:
            _walk(child, m, tag == "svg")

    _walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    return None if math.isinf(min_x) else (min_x, min_y, max_x, max_y)


def _measure_svg_fill_ratio(svg_bytes: bytes, *, margin_y_in: float) -> float:
    """Measure fraction of printable vertical page height covered by rendered SVG ink geometry."""
    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError as exc:
        raise DocumentRenderError(
            f"Rendered SVG could not be parsed for layout measurement: {exc}"
        ) from exc
    vb = [float(n) for n in _SVG_NUM_RE.findall(root.attrib.get("viewBox", ""))]
    page_h = vb[3] if len(vb) >= 4 and vb[3] > 0 else _A4_HEIGHT_PT
    symbol_bounds: dict[str, _BBox] = {}
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "defs":
            for d in elem:
                if (did := d.attrib.get("id")) and (
                    b := _collect_svg_bbox(
                        d, symbol_bounds, skip_defs=False, skip_root_white_bg=False
                    )
                ):
                    symbol_bounds[did] = b
    ink = _collect_svg_bbox(root, symbol_bounds, skip_defs=True, skip_root_white_bg=True)
    margin_pt = margin_y_in * _PT_PER_IN
    printable = page_h - 2.0 * margin_pt
    if ink is None or printable <= 0.0 or ink[3] <= margin_pt:
        return 0.0
    return round(min(1.0, max(0.0, (ink[3] - margin_pt) / printable)), 4)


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
    if page_count > max_pages:
        steps = ", ".join(compaction_steps) or "none"
        raise DocumentRenderError(
            f"Rendered document has {page_count} pages, exceeding max_pages={max_pages} after compaction (steps: {steps})."
        )

    def _finalize_write() -> Path:
        published = False

        def _mark() -> None:
            nonlocal published
            published = True

        try:
            return atomic_write_bytes(
                out_path, pdf_bytes, fsync_fn=fsync_directory, on_replaced=_mark
            )
        except OSError as exc:
            if published:
                raise DocumentRenderError(
                    f"Rendered PDF was published to '{out_path}', but directory durability sync failed: {exc}",
                    published=True,
                ) from exc
            raise DocumentRenderError(
                f"Failed to write rendered PDF to '{out_path}': {exc}", published=False
            ) from exc

    _finalize_write()

    return RenderResult(
        pdf_path=out_path,
        page_count=page_count,
        compacted=bool(compaction_steps),
        compaction_steps=tuple(compaction_steps),
        extracted_text=extracted_text,
        fill_ratio=fill_ratio,
        font_size_pt=font_size_pt,
    )


def _render_fitted_pdf(
    data: RenderCVData | RenderCoverLetterData,
    output_pdf_path: Path,
    *,
    max_pages: int,
    template_path: Path | None,
    default_template: Path,
    profiles: tuple[_CVLayoutProfile | _CoverLetterLayoutProfile, ...],
    default_profile_index: int,
    fill_band: tuple[float, float],
) -> RenderResult:
    template, compiler = _prepare_compiler(template_path, default_template, max_pages)
    data_json = json.dumps(data.model_dump(mode="json"), ensure_ascii=False)
    fill_min, fill_max = fill_band
    probe_cache: dict[int, tuple[int, float | None]] = {}

    def _probe(idx: int) -> tuple[int, float | None]:
        if idx not in probe_cache:
            prof = profiles[idx]
            svgs = _compile_format(compiler, template.name, "svg", prof.to_sys_inputs(data_json))
            probe_cache[idx] = (
                len(svgs),
                _measure_svg_fill_ratio(svgs[0], margin_y_in=prof.margin_y_in)
                if len(svgs) <= max_pages
                else None,
            )
        return probe_cache[idx]

    def _first_fit(lo: int, hi: int) -> int | None:
        fit: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if _probe(mid)[0] <= max_pages:
                fit, hi = mid, mid - 1
            else:
                lo = mid + 1
        return fit

    if max_pages == 1:
        first_fit = _first_fit(0, len(profiles) - 1)
        selected_idx = len(profiles) - 1 if first_fit is None else first_fit
        if (
            first_fit is not None
            and (sel_fill := _probe(first_fit)[1]) is not None
            and sel_fill > fill_max
        ):
            for cand_idx in range(first_fit + 1, min(first_fit + 3, len(profiles))):
                cand_pages, cand_fill = _probe(cand_idx)
                if cand_pages > 1 or cand_fill is None:
                    continue
                if fill_min <= cand_fill <= fill_max:
                    selected_idx = cand_idx
                    break
                penalty = max(0.0, fill_min - cand_fill, cand_fill - fill_max)
                selected_penalty = max(0.0, fill_min - sel_fill, sel_fill - fill_max)
                if penalty < selected_penalty:
                    selected_idx, sel_fill = cand_idx, cand_fill
                if cand_fill < fill_min:
                    break
    elif _probe(default_profile_index)[0] <= max_pages:
        selected_idx = default_profile_index
    else:
        fit = _first_fit(default_profile_index + 1, len(profiles) - 1)
        selected_idx = fit if fit is not None else len(profiles) - 1

    while True:
        profile = profiles[selected_idx]
        pdf_bytes, text, pdf_pages = _compile_pdf(
            compiler, template.name, profile.to_sys_inputs(data_json)
        )
        if pdf_pages <= max_pages or selected_idx + 1 >= len(profiles):
            break
        selected_idx += 1

    steps = (
        [
            f"typographic_fit:{profile.name}(font={profile.font_size_pt:g}pt,leading={profile.leading_em:g}em)"
        ]
        if selected_idx > default_profile_index
        else []
    )
    return _finalize(
        Path(output_pdf_path),
        pdf_bytes,
        extracted_text=text,
        page_count=pdf_pages,
        max_pages=max_pages,
        compaction_steps=steps,
        fill_ratio=_probe(selected_idx)[1] if pdf_pages <= max_pages else None,
        font_size_pt=profile.font_size_pt,
    )


def render_cv_pdf(
    data: RenderCVData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Render a CV PDF with typographic auto-fitting."""
    return _render_fitted_pdf(
        data,
        output_pdf_path,
        max_pages=max_pages,
        template_path=template_path,
        default_template=DEFAULT_CV_TEMPLATE,
        profiles=_CV_LAYOUT_PROFILES,
        default_profile_index=_DEFAULT_PROFILE_INDEX,
        fill_band=(_TARGET_FILL_MIN, _TARGET_FILL_MAX),
    )


def render_cover_letter_pdf(
    data: RenderCoverLetterData,
    output_pdf_path: Path,
    *,
    max_pages: int = 1,
    template_path: Path | None = None,
) -> RenderResult:
    """Render a cover letter PDF with typographic auto-fitting."""
    sign_off = sanitize_cover_letter_sign_off(data.sign_off, data.signature_name, data.name)
    if sign_off != data.sign_off:
        data = data.model_copy(update={"sign_off": sign_off})
    return _render_fitted_pdf(
        data,
        output_pdf_path,
        max_pages=max_pages,
        template_path=template_path,
        default_template=DEFAULT_COVER_LETTER_TEMPLATE,
        profiles=_COVER_LETTER_LAYOUT_PROFILES,
        default_profile_index=_DEFAULT_CL_PROFILE_INDEX,
        fill_band=(_CL_TARGET_FILL_MIN, _CL_TARGET_FILL_MAX),
    )
