"""Bright-pink PashasJobAgent visual palette, Rich theme, and Questionary style."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import TextIO

from questionary import Style as QuestionaryStyle
from rich.console import Console
from rich.theme import Theme

BRAND_NAME = "PashasJobAgent"
PINK_PRIMARY, CYAN_ACCENT, ORCHID_ACCENT = "#FF4FD8", "#38BDF8", "#C084FC"
MINT_SUCCESS, AMBER_WARNING, CORAL_ERROR = "#4ADE80", "#FBBF24", "#FB7185"
MUTED_GRAY, MUTED_HEX = "bright_black", "#6C7086"

PALETTE: Mapping[str, str] = MappingProxyType({
    "primary": PINK_PRIMARY, "cyan": CYAN_ACCENT, "orchid": ORCHID_ACCENT,
    "mint": MINT_SUCCESS, "amber": AMBER_WARNING, "coral": CORAL_ERROR, "muted": MUTED_GRAY,
})

RICH_THEME = Theme({
    "brand": f"bold {PINK_PRIMARY}", "brand.border": PINK_PRIMARY, "brand.accent": PINK_PRIMARY,
    "brand.subtle": f"bold {ORCHID_ACCENT}", "heading": f"bold {PINK_PRIMARY}",
    "step": f"bold {CYAN_ACCENT}", "source": CYAN_ACCENT, "url": f"underline {CYAN_ACCENT}",
    "track": f"bold {ORCHID_ACCENT}", "score": f"bold {PINK_PRIMARY}",
    "success": f"bold {MINT_SUCCESS}", "warning": f"bold {AMBER_WARNING}",
    "error": f"bold {CORAL_ERROR}", "muted": MUTED_GRAY, "rule": MUTED_GRAY,
    "key": f"bold {CYAN_ACCENT}", "value": "default", "badge.ok": f"bold {MINT_SUCCESS}",
    "badge.warn": f"bold {AMBER_WARNING}", "badge.err": f"bold {CORAL_ERROR}", "badge.skip": MUTED_GRAY,
})

QUESTIONARY_STYLE = QuestionaryStyle([
    ("qmark", f"fg:{PINK_PRIMARY} bold"), ("question", "bold"),
    ("answer", f"fg:{PINK_PRIMARY} bold"), ("pointer", f"fg:{PINK_PRIMARY} bold"),
    ("highlighted", f"fg:{PINK_PRIMARY} bold"), ("selected", f"fg:{PINK_PRIMARY} bold"),
    ("separator", f"fg:{MUTED_HEX}"), ("instruction", f"fg:{CYAN_ACCENT}"),
    ("text", ""), ("disabled", f"fg:{MUTED_HEX} italic"),
])


def _stream_is_tty(stream: TextIO | None) -> bool:
    isatty = getattr(stream, "isatty", None) if stream is not None else None
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def should_use_plain(
    plain_flag: bool = False,
    no_color_flag: bool = False,
    is_tty: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when banners, spinners, and ANSI colors must be disabled."""
    if plain_flag or no_color_flag:
        return True
    environ = os.environ if env is None else env
    if environ.get("NO_COLOR") or (environ.get("TERM") or "").strip().lower() == "dumb":
        return True
    return not (_stream_is_tty(sys.stdout) if is_tty is None else bool(is_tty))


def is_plain_console(console: Console) -> bool:
    """Detect whether an existing Rich Console is configured for plain mode."""
    return bool(console.no_color or not console.is_terminal or console.color_system is None)


def build_console(
    plain: bool = False,
    no_color: bool = False,
    *,
    is_tty: bool | None = None,
    env: Mapping[str, str] | None = None,
    file: TextIO | None = None,
    stderr: bool = False,
    width: int | None = None,
    force_terminal: bool | None = None,
) -> Console:
    """Create a Rich Console with PashasJobAgent theming and plain-mode fallback."""
    effective_tty = (
        _stream_is_tty(file if file is not None else (sys.stderr if stderr else sys.stdout))
        if is_tty is None
        else bool(is_tty)
    )
    use_plain = should_use_plain(plain_flag=plain, no_color_flag=no_color, is_tty=effective_tty, env=env)
    if use_plain:
        return Console(
            file=file, stderr=stderr, theme=RICH_THEME, no_color=True, color_system=None,
            force_terminal=False, highlight=False, markup=True, emoji=True, width=width, soft_wrap=True,
        )
    return Console(
        file=file, stderr=stderr, theme=RICH_THEME, no_color=False, color_system="truecolor",
        force_terminal=True if force_terminal is None else force_terminal,
        highlight=False, markup=True, emoji=True, width=width,
    )


__all__ = [
    "AMBER_WARNING", "BRAND_NAME", "CORAL_ERROR", "CYAN_ACCENT", "MINT_SUCCESS",
    "MUTED_GRAY", "MUTED_HEX", "ORCHID_ACCENT", "PALETTE", "PINK_PRIMARY",
    "QUESTIONARY_STYLE", "RICH_THEME", "build_console", "is_plain_console", "should_use_plain",
]
