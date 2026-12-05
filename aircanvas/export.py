"""Saving work: pages as PNG, and the whole board as one PDF.

**Why pages are written to PNG before the PDF is built.** ``img2pdf`` embeds an
existing image losslessly rather than re-encoding it, so the PDF is exactly what
was on screen. Building the PDF from in-memory arrays would mean choosing an
encoder here instead. The intermediate files are cleaned up by default, since a
folder of scratch PNGs beside every export is clutter; pass ``keep_pngs=True``
to keep them as a per-page export.

**Why ink is flattened onto white rather than saved transparent.** Exported
notes get printed, pasted into reports and attached to messages; a transparent
PNG of pale ink looks blank in most of those places. White-backed output is what
"notes I can share" means in practice. (The camera frame is deliberately *not*
included -- nobody wants their face in the middle of their lecture notes.)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2

__all__ = ["save_page", "export_pdf", "OUTPUT_DIR"]

OUTPUT_DIR = Path("outputs")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _ensure(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_page(page, directory: Path | str = OUTPUT_DIR,
              prefix: str = "page", index: int | None = None) -> Path:
    """Write one page as a PNG and return the path written."""
    directory = _ensure(Path(directory))
    suffix = f"_{index + 1:02d}" if index is not None else ""
    path = directory / f"{prefix}{suffix}_{_stamp()}.png"
    image = page.flatten()
    if not cv2.imwrite(str(path), image):
        raise IOError(f"could not write {path}")
    return path


def export_pdf(board, directory: Path | str = OUTPUT_DIR,
               name: str | None = None, keep_pngs: bool = False) -> Path:
    """Write every non-blank page as a single multi-page PDF.

    Raises ``ValueError`` when the board is entirely empty: silently producing a
    zero-page PDF would look like a successful export of nothing.
    """
    try:
        import img2pdf
    except ImportError as exc:                       # pragma: no cover
        raise RuntimeError(
            "img2pdf is not installed.  Run:\n    pip install -r requirements.txt"
        ) from exc

    directory = _ensure(Path(directory))
    stamp = _stamp()
    pages = [p for p in board.pages if not p.is_empty]
    if not pages:
        raise ValueError("nothing to export - every page is blank")

    scratch = _ensure(directory / f"pdf_pages_{stamp}")
    png_paths: list[Path] = []
    for i, page in enumerate(pages):
        path = scratch / f"page_{i + 1:02d}.png"
        if not cv2.imwrite(str(path), page.flatten()):
            raise IOError(f"could not write {path}")
        png_paths.append(path)

    pdf_path = directory / (name or f"air_canvas_notes_{stamp}.pdf")
    with open(pdf_path, "wb") as handle:
        handle.write(img2pdf.convert([str(p) for p in png_paths]))

    if not keep_pngs:
        for path in png_paths:
            path.unlink(missing_ok=True)
        scratch.rmdir()

    return pdf_path
