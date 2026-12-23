"""Branded PashasJobAgent startup banner and metadata bar."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from job_crawler import __version__
from job_crawler.cli.theme import (
    BRAND_NAME, CYAN_ACCENT, MUTED_GRAY, ORCHID_ACCENT, PINK_PRIMARY, is_plain_console,
)
from job_crawler.config.settings import DEFAULT_OPENAI_MODEL

DEFAULT_SUBTITLE = "Early-career job discovery & verified digest agent"


@dataclass(frozen=True)
class BannerMetadata:
    """Compact runtime metadata displayed inside the PashasJobAgent header."""

    version: str = __version__
    config_path: str | Path = "~/.config/job-crawler"
    llm_model: str = DEFAULT_OPENAI_MODEL
    delivery_mode: str = "terminal"
    subtitle: str = DEFAULT_SUBTITLE


def _compact_path(path: str | Path) -> str:
    text = str(path).strip()
    if not text:
        return "unconfigured"
    try:
        home = str(Path.home())
    except RuntimeError:
        home = ""
    return ("~" + text[len(home):]) if home and (text == home or text.startswith(home + "/")) else text


def build_banner(metadata: BannerMetadata | None = None) -> Panel:
    """Build the hot-pink rounded Rich startup banner for PashasJobAgent."""
    meta = metadata or BannerMetadata()
    header = Table.grid(expand=True, padding=(0, 1))
    header.add_column(width=4, no_wrap=True)
    header.add_column(ratio=1)
    header.add_column(justify="right", no_wrap=True)
    header.add_row(
        Text.assemble(("▌", f"bold {PINK_PRIMARY}"), ("◆", f"bold {ORCHID_ACCENT}"), ("▌", f"bold {PINK_PRIMARY}")),
        Text.assemble((BRAND_NAME, f"bold {PINK_PRIMARY}"), ("\n", ""), (meta.subtitle, MUTED_GRAY)),
        Text.assemble(("v", MUTED_GRAY), (meta.version, f"bold {CYAN_ACCENT}")),
    )
    meta_bar = Text()
    for idx, (label, value) in enumerate((
        ("config", _compact_path(meta.config_path)),
        ("model", meta.llm_model or DEFAULT_OPENAI_MODEL),
        ("delivery", meta.delivery_mode or "terminal"),
    )):
        if idx:
            meta_bar.append("  •  ", style=MUTED_GRAY)
        meta_bar.append(f"{label} ", style=f"bold {CYAN_ACCENT}")
        meta_bar.append(value, style="default")

    return Panel(
        Group(header, Rule(style=MUTED_GRAY), meta_bar),
        box=box.ROUNDED, border_style=PINK_PRIMARY, padding=(0, 2),
        title=f"[bold {PINK_PRIMARY}]◆ {BRAND_NAME}[/bold {PINK_PRIMARY}]", title_align="left",
    )


def render_banner(console: Console, metadata: BannerMetadata | None = None, *, plain: bool | None = None) -> bool:
    """Render the startup banner unless plain mode is active."""
    if is_plain_console(console) if plain is None else bool(plain):
        return False
    console.print(build_banner(metadata))
    return True


__all__ = ["BannerMetadata", "DEFAULT_SUBTITLE", "build_banner", "render_banner"]
