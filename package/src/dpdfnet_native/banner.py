"""Startup banner for the DPDFNet CLI."""

from __future__ import annotations

import os
import sys

_ASCII = r"""
██████╗ ██████╗ ██████╗ ███████╗███╗   ██╗███████╗████████╗
██╔══██╗██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝╚══██╔══╝
██║  ██║██████╔╝██║  ██║█████╗  ██╔██╗ ██║█████╗     ██║
██║  ██║██╔═══╝ ██║  ██║██╔══╝  ██║╚██╗██║██╔══╝     ██║
██████╔╝██║     ██████╔╝██║     ██║ ╚████║███████╗   ██║
╚═════╝ ╚═╝     ╚═════╝ ╚═╝     ╚═╝  ╚═══╝╚══════╝   ╚═╝
"""


RESET, BOLD, DIM, GRAY = "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[90m"


def framed_logo(title: str, tagline: str, unicode_box: bool = True) -> str:
    lines = _ASCII.strip("\n").splitlines() + ["", title, tagline]
    width = max(map(len, lines))
    tl, tr, bl, br, h, v = "┌┐└┘─│" if unicode_box else "++++-|"
    rule = h * (width + 2)
    output = [f"{GRAY}{tl}{rule}{tr}{RESET}"]
    for line in lines:
        style = BOLD if line == title else DIM if line == tagline else ""
        label = f"{style}{GRAY}{line}{RESET}{GRAY}" if style else line
        output.append(f"{GRAY}{v} {label}{' ' * (width - len(line))} {v}{RESET}")
    output.append(f"{GRAY}{bl}{rule}{br}{RESET}")
    return "\n".join(output)


def print_banner(*, model_name: str, sample_rate: int, description: str) -> None:
    if not sys.stderr.isatty() or os.getenv("NO_BANNER", "").lower() in {"1", "true", "yes"}:
        return
    print(
        framed_logo("DPDFNet", "Powered by CEVA Inc."),
        f"  {BOLD}Model:{RESET}       {model_name}",
        f"  {BOLD}Sample rate:{RESET} {sample_rate // 1000} kHz",
        f"  {BOLD}Description:{RESET} {description}\n",
        sep="\n", file=sys.stderr, flush=True,
    )
