"""Refined obsidian-and-pink Textual theme, layout CSS, and responsive block-art logo."""

from __future__ import annotations

from rich.text import Text
from textual.theme import Theme

from job_crawler.cli.theme import (
    AMBER_WARNING, CORAL_ERROR, CYAN_ACCENT, MINT_SUCCESS, ORCHID_ACCENT, PINK_PRIMARY,
)

BG_CANVAS, BG_CHROME, BG_SURFACE = "#0B0C11", "#0F1119", "#131520"
BG_PANEL, BG_HOVER, BG_PINK_TINT = "#1A1D2B", "#222638", "#241427"
BORDER_SUBTLE, BORDER_STRONG = "#25293C", "#393F5B"
FG_PRIMARY, FG_SECONDARY, FG_MUTED, FG_DIM = "#F3F4F8", "#C5C9DC", "#8E93AC", "#575C75"
FG_LOGO_LEFT, FG_LOGO_LEFT_SHADE = "#9EA3BA", "#51566D"
FG_LOGO_RIGHT, FG_LOGO_RIGHT_SHADE = PINK_PRIMARY, "#A5278B"

PASHAS_THEME = Theme(
    name="pashas-pink", primary=PINK_PRIMARY, secondary=CYAN_ACCENT, accent=ORCHID_ACCENT,
    warning=AMBER_WARNING, error=CORAL_ERROR, success=MINT_SUCCESS, foreground=FG_PRIMARY,
    background=BG_CANVAS, surface=BG_SURFACE, panel=BG_PANEL, boost=BG_HOVER, dark=True,
)

_GLYPHS: dict[str, tuple[str, str, str, str, str]] = {
    "P": ("XXXX ", "X  XX", "XXXX ", "SS   ", "XX   "),
    "A": (" XXX ", "XX XX", "XXXXX", "SS SS", "XX XX"),
    "S": (" XXXX", "XX   ", " XXX ", "   SS", "XXXX "),
    "H": ("XX XX", "XX XX", "XXXXX", "SS SS", "XX XX"),
    "J": ("  XXX", "   XX", "   XX", "SS SS", " XXX "),
    "O": (" XXX ", "XX XX", "XX XX", "SS SS", " XXX "),
    "B": ("XXXX ", "XX XX", "XXXX ", "SS SS", "XXXX "),
    "G": (" XXXX", "XX   ", "XX XX", "SS SS", " XXXX"),
    "E": ("XXXXX", "XX   ", "XXXX ", "SS   ", "XXXXX"),
    "N": ("XX XX", "XXXXX", "XXXXX", "SS SS", "XX XX"),
    "T": ("XXXXX", "  XX ", "  XX ", "  SS ", "  XX "),
    " ": ("  ", "  ", "  ", "  ", "  "),
}


def _render_word_rows(word: str, *, main_color: str, shade_color: str) -> list[Text]:
    rows = [Text() for _ in range(5)]
    for idx, ch in enumerate(word.upper()):
        glyph = _GLYPHS.get(ch, _GLYPHS[" "])
        for row_idx in range(5):
            if idx > 0:
                rows[row_idx].append(" ")
            for px in glyph[row_idx]:
                if px == "X":
                    rows[row_idx].append("█", style=main_color)
                elif px == "S":
                    rows[row_idx].append("█", style=shade_color)
                else:
                    rows[row_idx].append(" ")
    return rows


def render_brand_logo(width: int = 100) -> Text:
    """Render responsive two-tone block-art logo for `PashasJobAgent`."""
    if width < 54:
        return Text.assemble(("Pashas", f"bold {FG_LOGO_LEFT}"), ("JobAgent", f"bold {PINK_PRIMARY}"))
    left = _render_word_rows("PASHAS", main_color=FG_LOGO_LEFT, shade_color=FG_LOGO_LEFT_SHADE)
    right = _render_word_rows("JOBAGENT", main_color=FG_LOGO_RIGHT, shade_color=FG_LOGO_RIGHT_SHADE)
    out = Text(justify="center")
    if width >= 88:
        for i in range(5):
            if i:
                out.append("\n")
            out.append_text(left[i])
            out.append("  ")
            out.append_text(right[i])
        return out
    for block_idx, rows in enumerate((left, right)):
        if block_idx:
            out.append("\n\n")
        for i, row in enumerate(rows):
            if i:
                out.append("\n")
            out.append_text(row)
    return out


APP_CSS = f"""
* {{
    scrollbar-color: {BORDER_STRONG}; scrollbar-color-hover: {FG_MUTED}; scrollbar-color-active: {PINK_PRIMARY};
    scrollbar-background: {BG_CANVAS}; scrollbar-background-hover: {BG_CANVAS}; scrollbar-background-active: {BG_CANVAS};
    scrollbar-size-vertical: 1; scrollbar-size-horizontal: 1;
}}
Input {{ scrollbar-size-horizontal: 0; scrollbar-size-vertical: 0; padding: 0 1; }}
Screen {{ background: {BG_CANVAS}; color: {FG_PRIMARY}; }}

#top-nav {{ dock: top; height: 3; width: 100%; background: {BG_CHROME}; border-bottom: solid {BORDER_SUBTLE}; padding: 0 2; align: left middle; }}
#nav-brand {{ width: auto; height: 1; margin-right: 1; content-align: left middle; }}
#nav-tabs {{ width: 1fr; height: 1; align: left middle; }}
Button.nav-btn {{ min-width: 0; width: auto; height: 1; margin: 0; padding: 0 1; background: transparent; color: {FG_MUTED}; border: none; text-style: none; }}
Button.nav-btn:hover {{ color: {FG_PRIMARY}; background: {BG_HOVER}; border: none; }}
Button.nav-btn:focus {{ text-style: bold; border: none; }}
Button.nav-btn.-active {{ color: {BG_CANVAS}; background: {PINK_PRIMARY}; text-style: bold; border: none; }}
Button.nav-btn.-active:hover {{ color: {BG_CANVAS}; background: #FF74E2; border: none; }}

#status-pill-box {{ width: auto; max-width: 34; height: 1; padding: 0 1; margin-left: 1; background: {BG_PANEL}; color: {FG_SECONDARY}; content-align: right middle; }}
#status-pill-box.running {{ background: {BG_PINK_TINT}; color: {PINK_PRIMARY}; text-style: bold; }}
#status-pill-box.ok {{ background: #10241A; color: {MINT_SUCCESS}; }}
#status-pill-box.warn {{ background: #261E0F; color: {AMBER_WARNING}; }}
#status-pill-box.error {{ background: #28131A; color: {CORAL_ERROR}; }}
#main-switcher {{ width: 100%; height: 1fr; background: {BG_CANVAS}; }}

#view-home {{ width: 100%; height: 100%; align: center middle; padding: 1 3; overflow-y: auto; }}
#home-hero {{ width: 100%; max-width: 92; height: auto; align: center middle; }}
#home-logo {{ width: 100%; height: auto; content-align: center middle; margin-bottom: 1; }}
#home-subtitle {{ width: 100%; height: 1; content-align: center middle; color: {FG_SECONDARY}; margin-bottom: 1; }}
#home-command-card {{ width: 100%; max-width: 90; height: auto; background: {BG_SURFACE}; border: solid {BORDER_STRONG}; border-left: heavy {PINK_PRIMARY}; padding: 1 2; }}
#home-command-card:focus-within {{ border: solid {PINK_PRIMARY}; border-left: heavy {PINK_PRIMARY}; }}
#home-search-row {{ width: 100%; height: 1; align: left middle; margin-bottom: 1; }}
#home-search-prompt {{ width: 3; height: 1; color: {PINK_PRIMARY}; text-style: bold; content-align: left middle; }}
#home-search-input, #home-search-input:focus {{ width: 1fr; height: 1; background: transparent; border: none; padding: 0; color: {FG_PRIMARY}; }}
Button.inline-pill-btn {{ min-width: 10; width: auto; height: 1; margin-left: 1; padding: 0 1; background: {BG_PANEL}; color: {FG_SECONDARY}; border: none; text-style: none; }}
Button.inline-pill-btn:hover, Button.inline-pill-btn:focus {{ background: {PINK_PRIMARY}; color: {BG_CANVAS}; border: none; text-style: bold; }}
#home-meta-bar {{ width: 100%; height: 1; color: {FG_MUTED}; }}
#home-setup-card {{ width: 100%; max-width: 90; height: auto; margin-top: 1; background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; border-left: heavy {AMBER_WARNING}; padding: 0 2; }}
#home-setup-title {{ width: 100%; height: 1; margin-bottom: 0; }}
#home-setup-steps {{ width: 100%; height: 3; align: left middle; }}
Button.setup-step-btn {{ width: 1fr; margin-right: 1; }}
Button.setup-step-btn.-step-done {{ background: #10241A; color: {MINT_SUCCESS}; border: solid {MINT_SUCCESS}; }}
Button.setup-step-btn.-step-done:hover {{ background: #163324; color: {MINT_SUCCESS}; border: solid {MINT_SUCCESS}; }}
#home-quick-actions {{ width: 100%; max-width: 90; height: 3; margin-top: 1; align: center middle; }}
Button.quick-action-btn {{ margin: 0 1; }}
#home-results-panel {{ width: 100%; max-width: 90; height: auto; max-height: 9; margin-top: 1; background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; padding: 0 1; }}
#home-results-list {{ width: 100%; height: auto; max-height: 7; background: transparent; border: none; }}
#home-results-list > ListItem {{ height: 1; padding: 0 1; background: transparent; }}
#home-results-list > ListItem.--highlight {{ background: {BG_HOVER}; }}
#home-quick-stats {{ width: 100%; max-width: 88; margin-top: 1; height: 1; color: {FG_MUTED}; content-align: center middle; }}

.view-container {{ width: 100%; height: 100%; padding: 1 2; }}
.view-header {{ height: 3; width: 100%; align: left middle; margin-bottom: 0; }}
.view-subtitle {{ width: 100%; height: auto; color: {FG_MUTED}; margin-bottom: 1; }}
.card-header {{ height: 3; width: 100%; align: left middle; margin-bottom: 1; }}
.view-title {{ width: 1fr; height: 3; color: {FG_PRIMARY}; text-style: bold; content-align: left middle; }}
.toolbar {{ width: auto; height: 3; align: right middle; }}
.toolbar Button {{ min-width: 6; padding: 0 1; margin-left: 1; }}

.grid-row {{ width: 100%; height: auto; margin-bottom: 1; }}
.grid-col-left {{ width: 1fr; height: auto; padding-right: 1; }}
.grid-col-right {{ width: 1fr; height: auto; padding-left: 1; }}
.grid-col-wide {{ width: 3fr; height: auto; padding-right: 1; }}
.grid-col-narrow {{ width: 2fr; height: auto; padding-left: 1; }}
.card, .accent-card {{ width: 100%; height: auto; background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; padding: 1 2; margin-bottom: 1; }}
.accent-card {{ border-left: heavy {PINK_PRIMARY}; }}
.section-heading {{ width: 1fr; height: auto; color: {FG_PRIMARY}; text-style: bold; margin-bottom: 1; }}
.card-header > .section-heading {{ height: 3; margin-bottom: 0; content-align: left middle; }}
.section-caption {{ width: 100%; height: auto; color: {FG_MUTED}; margin-bottom: 1; }}

.field-row, .field-row-tight, .switch-row {{ width: 100%; height: 3; align: left middle; margin-bottom: 0; }}
.field-row {{ margin-bottom: 1; }}
.field-label, .field-label-sm, .switch-label-fixed {{ height: 3; color: {FG_MUTED}; content-align: left middle; padding-right: 1; width: 20; }}
.field-label-sm {{ width: 15; }}
.field-sub-label, .switch-label {{ width: auto; height: 3; content-align: left middle; padding: 0 1; color: {FG_MUTED}; }}
.switch-label {{ color: {FG_SECONDARY}; }}
.field-input, .field-input-sm, .field-input-xs {{ height: 3; padding: 0 1; background: {BG_PANEL}; border: solid {BORDER_SUBTLE}; color: {FG_PRIMARY}; width: 1fr; }}
.field-input-sm {{ width: 12; }}
.field-input-xs {{ width: 10; }}
.field-input:focus, .field-input-sm:focus, .field-input-xs:focus {{ border: solid {PINK_PRIMARY}; background: {BG_HOVER}; }}

Select {{ width: 1fr; height: 3; }}
Select > SelectCurrent {{ background: {BG_PANEL}; border: solid {BORDER_SUBTLE}; color: {FG_PRIMARY}; }}
Select:focus > SelectCurrent {{ border: solid {PINK_PRIMARY}; }}
Switch {{ height: 3; background: {BG_PANEL}; border: solid {BORDER_SUBTLE}; }}
Switch.-on {{ border: solid {MINT_SUCCESS}; }}

Button {{ min-width: 8; width: auto; height: 3; padding: 0 2; background: {BG_PANEL}; color: {FG_PRIMARY}; border: solid {BORDER_STRONG}; text-style: none; }}
Button:hover {{ background: {BG_HOVER}; border: solid {PINK_PRIMARY}; }}
Button:focus {{ border: solid {PINK_PRIMARY}; text-style: bold; }}
Button.-primary {{ background: {PINK_PRIMARY}; color: {BG_CANVAS}; border: solid {PINK_PRIMARY}; text-style: bold; }}
Button.-primary:hover {{ background: #FF74E2; border: solid #FF74E2; color: {BG_CANVAS}; }}
Button.-primary:focus {{ background: #FF74E2; color: {BG_CANVAS}; }}
.inline-btn, .modal-actions Button {{ margin-left: 1; }}
.seg-group {{ width: auto; height: 3; background: {BG_SURFACE}; border: solid {BORDER_STRONG}; padding: 0; align: left middle; margin-right: 1; }}
.seg-btn {{ min-width: 8; width: auto; height: 1; margin: 0; padding: 0 2; border: none; background: transparent; color: {FG_MUTED}; }}
.seg-btn:hover {{ background: {BG_HOVER}; color: {FG_PRIMARY}; border: none; }}
.seg-btn.-primary {{ background: {PINK_PRIMARY}; color: {BG_CANVAS}; border: none; text-style: bold; }}
.seg-btn.-primary:hover {{ background: #FF74E2; color: {BG_CANVAS}; border: none; }}

DataTable {{ background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; height: 1fr; width: 100%; }}
DataTable:focus {{ border: solid {BORDER_STRONG}; }}
DataTable > .datatable--header {{ background: {BG_PANEL}; color: {FG_SECONDARY}; text-style: bold; }}
DataTable > .datatable--cursor {{ background: {BG_HOVER}; color: {FG_PRIMARY}; text-style: bold; }}
DataTable > .datatable--hover {{ background: #1A1E2E; }}
.embedded-table, #prof-tracks-table {{ height: 9; min-height: 6; border: solid {BORDER_SUBTLE}; background: {BG_PANEL}; }}

.split-horizontal {{ width: 100%; height: 1fr; }}
.split-left {{ width: 3fr; height: 100%; padding-right: 1; }}
.split-right {{ width: 2fr; height: 100%; padding-left: 1; }}
.split-even-left {{ width: 1fr; height: 100%; padding-right: 1; }}
.split-even-right {{ width: 1fr; height: 100%; padding-left: 1; }}
.detail-scroll, .env-scroll {{ background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; padding: 1 2; height: 1fr; }}
.detail-scroll {{ border-left: heavy {ORCHID_ACCENT}; }}
.log-box {{ height: 7; background: {BG_CHROME}; border: solid {BORDER_SUBTLE}; margin-top: 1; padding: 0 2; }}
.code-scroll {{ background: {BG_CHROME}; border: solid {BORDER_SUBTLE}; border-left: heavy {PINK_PRIMARY}; padding: 1 2; height: 1fr; }}

#bottom-bar {{ dock: bottom; height: 1; width: 100%; background: {BG_CHROME}; border-top: none; color: {FG_MUTED}; padding: 0 2; content-align: left middle; }}

ModalScreen {{ align: center middle; background: rgba(6, 7, 12, 0.82); }}
.modal-dialog, .modal-dialog-compact {{ width: 90; max-width: 94%; height: auto; max-height: 92%; background: {BG_SURFACE}; border: solid {BORDER_STRONG}; border-left: heavy {PINK_PRIMARY}; padding: 1 2; }}
.modal-dialog-compact {{ width: 78; max-height: 88%; }}
.modal-title {{ width: 100%; height: 1; color: {FG_PRIMARY}; text-style: bold; margin-bottom: 1; }}
.modal-subtitle {{ width: 100%; height: auto; color: {FG_MUTED}; margin-bottom: 1; }}
.modal-status {{ width: 100%; height: auto; margin-top: 0; margin-bottom: 0; }}
Collapsible {{ width: 100%; height: auto; background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; padding: 0 1; margin-bottom: 1; }}
CollapsibleTitle {{ color: {FG_SECONDARY}; text-style: bold; padding: 0 1; }}
CollapsibleTitle:hover {{ color: {PINK_PRIMARY}; background: {BG_HOVER}; }}
.key-banner {{ width: 100%; height: auto; min-height: 3; background: #261E0F; border: solid {AMBER_WARNING}; padding: 0 1; margin-bottom: 1; align: left middle; }}
.key-banner-text {{ width: 1fr; height: auto; content-align: left middle; padding-right: 1; }}
.fb-locations {{ width: 100%; height: 3; background: {BG_PANEL}; border: solid {BORDER_SUBTLE}; padding: 0 1; margin-bottom: 1; align: left middle; }}
#fb-tree {{ width: 100%; height: 14; background: {BG_PANEL}; border: solid {BORDER_SUBTLE}; margin-bottom: 1; padding: 0 1; }}
#model-picker-table {{ height: 8; margin-bottom: 1; }}
#cv-disclosure-box {{ width: 100%; height: auto; margin-bottom: 1; }}
.modal-actions {{ width: 100%; height: 3; align: right middle; margin-top: 1; }}

.apply-tabs {{ width: 100%; height: 3; background: {BG_SURFACE}; border: solid {BORDER_STRONG}; padding: 0; align: left middle; margin-bottom: 1; }}
.apply-tabs .seg-btn {{ min-width: 6; padding: 0 1; }}
.tracker-summary-bar {{ width: 100%; height: auto; min-height: 1; background: {BG_SURFACE}; border: solid {BORDER_SUBTLE}; border-left: heavy {CYAN_ACCENT}; padding: 0 2; margin-bottom: 1; color: {FG_SECONDARY}; }}
#tracker-status-filter {{ width: 24; }}
"""
