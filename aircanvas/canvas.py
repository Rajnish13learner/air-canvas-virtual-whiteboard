"""The board: vector strokes, undo, erasing, and multiple pages.

**Why strokes are stored as vectors, not painted straight onto a bitmap.** The
obvious implementation is one ``numpy`` image that ``cv2.line`` draws into. It
is simpler, and it makes undo impossible -- once pixels are blended there is no
record of which stroke put them there, so "remove the last stroke" can only be
approximated by snapshotting whole images. Keeping a list of strokes means undo
is ``list.pop()``, shape auto-correction can *replace* the stroke it just
recognised, and saving a page is a re-render at any resolution.

**Why there is a mask as well as a colour image.** The board is composited over
live video, so "no ink here" and "black ink here" must be distinguishable;
a single BGR image conflates them, which is why naive air-canvas demos
cannot draw in black and get a grey rectangle instead of a transparent one.
The mask is the alpha channel: 255 where ink exists. An eraser stroke then has
an honest meaning -- set the mask back to 0 -- rather than "paint the background
colour over it", which is wrong the instant the background is a camera feed.

**Why rendering is incremental with a dirty flag.** Re-rendering every stroke
every frame is O(total ink) per frame and visibly drops the frame rate once a
page has a few hundred strokes. While the user is drawing we only draw the new
segment; a full re-render happens solely when history changes (undo, clear,
shape replacement, page switch), which is rare and not in the hot path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["Stroke", "Page", "Board", "PALETTE", "BRUSH_SIZES", "ERASER_WIDTHS"]

# BGR. Chosen to stay legible against a camera image: mid-to-light tones, no
# near-blacks, and no two neighbours that read the same when thin.
PALETTE: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("RED", (60, 60, 240)),
    ("ORANGE", (0, 150, 255)),
    ("YELLOW", (40, 220, 250)),
    ("GREEN", (80, 200, 90)),
    ("CYAN", (220, 215, 40)),
    ("BLUE", (240, 120, 50)),
    ("PURPLE", (200, 80, 190)),
    ("WHITE", (245, 245, 245)),
)
PALETTE_BY_NAME = dict(PALETTE)

BRUSH_SIZES = (4, 8, 14, 22)
ERASER_WIDTHS = (40, 60, 90)


@dataclass
class Stroke:
    """One mark on the page.

    ``kind`` is ``"ink"`` or ``"erase"``; an erase stroke clears the mask along
    its path instead of adding colour. ``closed`` is set when a recognised shape
    replaced a raw stroke, so a fitted square joins its last point back to its
    first while a free-form scribble does not sprout a stray closing line.
    """

    points: np.ndarray                       # (N, 2) float64, page pixels
    color: tuple[int, int, int] = (240, 120, 50)
    width: int = 8
    kind: str = "ink"
    closed: bool = False
    label: str = ""                          # shape label, when auto-corrected
    confidence: float = 1.0

    @property
    def polyline(self) -> np.ndarray:
        return np.round(self.points).astype(np.int32)


class Page:
    """A single board page: an ordered stroke history plus its cached render."""

    def __init__(self, size: tuple[int, int]):
        self.size = size                       # (height, width)
        self.strokes: list[Stroke] = []
        self._ink = np.zeros((size[0], size[1], 3), np.uint8)
        self._mask = np.zeros(size, np.uint8)
        self._dirty = False

    # -- geometry ----------------------------------------------------------

    def resize(self, size: tuple[int, int]) -> None:
        """Adapt to a new frame size, keeping strokes (rescaled)."""
        if size == self.size:
            return
        old_h, old_w = self.size
        new_h, new_w = size
        if old_h > 0 and old_w > 0:
            scale = np.array([new_w / old_w, new_h / old_h])
            for stroke in self.strokes:
                stroke.points = stroke.points * scale
        self.size = size
        self._ink = np.zeros((new_h, new_w, 3), np.uint8)
        self._mask = np.zeros(size, np.uint8)
        self._dirty = True

    # -- history -----------------------------------------------------------

    def add(self, stroke: Stroke) -> None:
        self.strokes.append(stroke)
        self._paint(stroke)

    def replace_last(self, stroke: Stroke) -> None:
        """Swap the most recent stroke -- how shape auto-correction commits."""
        if not self.strokes:
            self.add(stroke)
            return
        self.strokes[-1] = stroke
        self._dirty = True

    def undo(self) -> Stroke | None:
        if not self.strokes:
            return None
        removed = self.strokes.pop()
        self._dirty = True
        return removed

    def clear(self) -> int:
        count = len(self.strokes)
        self.strokes.clear()
        self._dirty = True
        return count

    @property
    def is_empty(self) -> bool:
        return not self.strokes

    # -- rendering ---------------------------------------------------------

    def _paint(self, stroke: Stroke, ink=None, mask=None) -> None:
        """Rasterise one stroke onto the ink/mask pair."""
        ink = self._ink if ink is None else ink
        mask = self._mask if mask is None else mask
        pts = stroke.polyline
        if len(pts) == 0:
            return

        if len(pts) == 1:
            radius = max(1, stroke.width // 2)
            centre = (int(pts[0][0]), int(pts[0][1]))
            if stroke.kind == "erase":
                cv2.circle(mask, centre, radius, 0, -1)
                cv2.circle(ink, centre, radius, (0, 0, 0), -1)
            else:
                cv2.circle(ink, centre, radius, stroke.color, -1, cv2.LINE_AA)
                cv2.circle(mask, centre, radius, 255, -1)
            return

        if stroke.kind == "erase":
            # No anti-aliasing when erasing: a feathered edge leaves a halo of
            # part-transparent ink that looks like smearing rather than rubbing out.
            cv2.polylines(mask, [pts], stroke.closed, 0, stroke.width)
            cv2.polylines(ink, [pts], stroke.closed, (0, 0, 0), stroke.width)
        else:
            cv2.polylines(ink, [pts], stroke.closed, stroke.color,
                          stroke.width, cv2.LINE_AA)
            cv2.polylines(mask, [pts], stroke.closed, 255, stroke.width)

    def paint_segment(self, a, b, color, width: int, kind: str = "ink") -> None:
        """Draw just the newest segment -- the hot path while drawing."""
        pa = (int(round(a[0])), int(round(a[1])))
        pb = (int(round(b[0])), int(round(b[1])))
        if kind == "erase":
            cv2.line(self._mask, pa, pb, 0, width)
            cv2.line(self._ink, pa, pb, (0, 0, 0), width)
        else:
            cv2.line(self._ink, pa, pb, color, width, cv2.LINE_AA)
            cv2.line(self._mask, pa, pb, 255, width)

    def _rerender(self) -> None:
        self._ink[:] = 0
        self._mask[:] = 0
        for stroke in self.strokes:
            self._paint(stroke)
        self._dirty = False

    def layers(self) -> tuple[np.ndarray, np.ndarray]:
        """``(ink, mask)`` for compositing, re-rendering only if needed."""
        if self._dirty:
            self._rerender()
        return self._ink, self._mask

    def flatten(self, background: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """The page as a standalone image for saving -- ink on a solid colour."""
        ink, mask = self.layers()
        out = np.full_like(ink, background, dtype=np.uint8)
        drawn = mask > 0
        out[drawn] = ink[drawn]
        return out


class Board:
    """An ordered set of pages, one of which is current."""

    def __init__(self, size: tuple[int, int]):
        self.pages: list[Page] = [Page(size)]
        self.index = 0
        self.size = size
        self.created = time.strftime("%Y%m%d_%H%M%S")

    # -- pages -------------------------------------------------------------

    @property
    def page(self) -> Page:
        return self.pages[self.index]

    @property
    def count(self) -> int:
        return len(self.pages)

    def resize(self, size: tuple[int, int]) -> None:
        if size == self.size:
            return
        self.size = size
        for page in self.pages:
            page.resize(size)

    def new_page(self) -> int:
        """Insert a blank page after the current one and move to it."""
        self.pages.insert(self.index + 1, Page(self.size))
        self.index += 1
        return self.index

    def next_page(self) -> int:
        """Advance, adding a page if we are already on the last one."""
        if self.index + 1 >= len(self.pages):
            return self.new_page()
        self.index += 1
        return self.index

    def prev_page(self) -> int:
        self.index = max(0, self.index - 1)
        return self.index

    def drop_trailing_blanks(self) -> None:
        """Discard empty pages at the end, so a PDF has no blank last sheet."""
        while len(self.pages) > 1 and self.pages[-1].is_empty:
            self.pages.pop()
        self.index = min(self.index, len(self.pages) - 1)

    # -- convenience -------------------------------------------------------

    def layers(self):
        return self.page.layers()

    def add(self, stroke: Stroke) -> None:
        self.page.add(stroke)

    def undo(self) -> Stroke | None:
        return self.page.undo()

    def clear(self) -> int:
        return self.page.clear()

    @property
    def total_strokes(self) -> int:
        return sum(len(p.strokes) for p in self.pages)


def composite(frame: np.ndarray, ink: np.ndarray, mask: np.ndarray,
              alpha: float = 0.88) -> np.ndarray:
    """Blend the board over the live frame, in place.

    Only touches pixels the mask marks as ink, so the camera image stays
    untouched everywhere else -- blending the whole frame would wash the video
    out and make the hand harder to see.
    """
    drawn = mask > 0
    if not drawn.any():
        return frame
    blended = cv2.addWeighted(frame, 1.0 - alpha, ink, alpha, 0)
    frame[drawn] = blended[drawn]
    return frame
