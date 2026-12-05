"""CLI banner for Firefly with optional ANSI firefly-glow coloring."""

import os
import sys
from typing import Optional

_RESET = "\033[0m"
_DIM = "\033[2m"
_YELLOW = "\033[33m"
_BRIGHT_YELLOW = "\033[93m"
_BOLD_GLOW = "\033[1;93m"

DEFAULT_SUBTITLE = "Multiplier-Free Spiking State-Space Model · AAAI 2027"

_ICON_LINES = [
    r"      \   /      ",
    r"   .--'(o)'--.   ",
    r"  /   / | \   \  ",
    r"  '._/  |  \_.'  ",
    r"     \:::::/     ",
    r"   .  '***'  .   ",
    r"    ' * . * '    ",
]

_WORD_LINES = [
    "███████╗ ██╗ ██████╗  ███████╗ ███████╗ ██╗      ██╗   ██╗",
    "██╔════╝ ██║ ██╔══██╗ ██╔════╝ ██╔════╝ ██║      ╚██╗ ██╔╝",
    "█████╗   ██║ ██████╔╝ █████╗   █████╗   ██║       ╚████╔╝",
    "██╔══╝   ██║ ██╔══██╗ ██╔══╝   ██╔══╝   ██║        ╚██╔╝",
    "██║      ██║ ██║  ██║ ███████╗ ██║      ███████╗    ██║",
    "╚═╝      ╚═╝ ╚═╝  ╚═╝ ╚══════╝ ╚═╝      ╚══════╝    ╚═╝",
]

FIREFLY_LOGO = "\n".join(
    f"{icon}  {right}"
    for icon, right in zip(_ICON_LINES, _WORD_LINES + [DEFAULT_SUBTITLE])
)


def _use_color(color: Optional[bool]) -> bool:
    if color is not None:
        return bool(color)
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def render_banner(
    subtitle: str = DEFAULT_SUBTITLE, color: Optional[bool] = None
) -> str:
    """Render the Firefly banner, adding ANSI glow when outputting to a TTY."""
    sub = subtitle or DEFAULT_SUBTITLE
    right_lines = _WORD_LINES + [sub]

    if not _use_color(color):
        return "\n".join(
            f"{icon}  {right}" for icon, right in zip(_ICON_LINES, right_lines)
        )

    icon_styles = [
        _DIM,          # antennae
        _RESET,        # head & upper wings
        _RESET,        # wings
        _RESET,        # lower wings
        _YELLOW,       # thorax/abdomen transition
        _BOLD_GLOW,    # glowing lantern '***'
        _BRIGHT_YELLOW,# outer glow sparks
    ]
    out_lines = []
    for idx, (icon, right, style) in enumerate(
        zip(_ICON_LINES, right_lines, icon_styles)
    ):
        colored_icon = f"{style}{icon}{_RESET}"
        if idx < len(_WORD_LINES):
            colored_right = f"{_BRIGHT_YELLOW}{right}{_RESET}"
        else:
            colored_right = f"{_DIM}{right}{_RESET}"
        out_lines.append(f"{colored_icon}  {colored_right}")
    return "\n".join(out_lines)


def print_banner(
    subtitle: str = DEFAULT_SUBTITLE, color: Optional[bool] = None
) -> None:
    """Print the Firefly CLI banner."""
    print(render_banner(subtitle=subtitle, color=color))
    print()
