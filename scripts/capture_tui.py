"""Capture genuine Textual screens from a deterministic audit of a source fixture.

Run from the repository with: python scripts/capture_tui.py
No application imports or inference requests are made.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

# The script creates a color screenshot, regardless of the invoking shell's
# monochrome output preference. The application itself honors that preference.
os.environ.pop("NO_COLOR", None)
os.environ["TERM"] = "xterm-256color"
os.environ["COLORTERM"] = "truecolor"

from airoute.scanner import scan_project
from airoute.tui import AirouteApp, RunConfig


def save(app: AirouteApp, folder: Path, name: str) -> None:
    svg = app.export_screenshot(title="airoute — code to evidence")
    # Rich's SVG uses Fira Code by default. Pin an installed monospace font for
    # CairoSVG's renderer, which does not download webfonts.
    svg = svg.replace("font-family: Fira Code, monospace;", "font-family: DejaVu Sans Mono;")
    (folder / (name + ".svg")).write_text(svg, encoding="utf-8")
    try:
        import cairosvg
    except ImportError:
        return
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(folder / (name + ".png")))


async def capture(project: Path, folder: Path) -> None:
    scan = scan_project(project)
    folder.mkdir(parents=True, exist_ok=True)
    app = AirouteApp(project, demo=True, initial_scan=scan)
    async with app.run_test(size=(120, 38)) as pilot:
        await pilot.pause()
        save(app, folder, "airoute-overview")
        app.action_tab("findings")
        await pilot.pause()
        save(app, folder, "airoute-findings")
        app.action_test()
        await pilot.pause()
        if isinstance(app.screen, RunConfig):
            save(app, folder, "airoute-test-plan")
            app.screen.dismiss(None)
            await pilot.pause()
    small = AirouteApp(project, demo=True, initial_scan=scan)
    async with small.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        save(small, folder, "airoute-compact")
    print(f"Captured genuine audit screens in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("examples/demo_app"))
    parser.add_argument("--output", type=Path, default=Path("docs/screenshots"))
    args = parser.parse_args()
    asyncio.run(capture(args.project.resolve(), args.output.resolve()))
