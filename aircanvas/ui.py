"""On-screen furniture: the toolbar, the cursor, the HUD and the hold ring.

Kept apart from ``main.py`` so the camera loop stays a camera loop, and apart
from ``canvas.py`` because none of this is the user's drawing -- it must never
end up in a saved page.

**Why the toolbar is redrawn after the board is composited.** The board is
alpha-blended over the whole frame, which would dim the toolbar and make the
palette colours lie about what you are about to draw with. Drawing the UI last
costs one extra rectangle fill per frame and keeps the swatches truthful.

**Why selection needs a dwell time.** A fingertip crosses the toolbar on its way
to the drawing area many times a minute. Acting on the first frame over a swatch
would change colour constantly by accident, so a swatch must be hovered for a
short dwell before it takes -- long enough to be deliberate, short enough not to
feel broken.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .canvas import BRUSH_SIZES, PALETTE

__all__ = [
    "Toolbar",
    "Toast",
    "draw_cursor",
    "draw_finger_bars",
    "draw_hud",
    "draw_hold_ring",
    "draw_rules_overlay",
    "TOOLBAR_HEIGHT",
]

TOOLBAR_HEIGHT = 92
_PANEL = (30, 32, 40)
_WHITE = (245, 245, 245)
_DIM = (170, 178, 192)
_ACCENT = (90, 230, 140)
_ALERT = (70, 70, 250)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_TITLE = cv2.FONT_HERSHEY_DUPLEX

# How long a fingertip must rest on a swatch before it is selected, and the
# minimum gap between two selections (stops a hover straddling two swatches
# from flickering between them).
DWELL_SECONDS = 0.35
REPEAT_SECONDS = 0.60


def _text(image, label, origin, scale=0.5, color=_WHITE, thickness=1,
          font=_FONT) -> None:
    """Text with a dark outline, so it stays readable over any camera image."""
    cv2.putText(image, label, origin, font, scale, (12, 12, 16),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(image, label, origin, font, scale, color, thickness, cv2.LINE_AA)


class Toast:
    """A short-lived status message in the corner."""

    def __init__(self, seconds: float = 2.2):
        self.seconds = seconds
        self._message = ""
        self._kind = "info"
        self._at = 0.0

    def show(self, message: str, kind: str = "info") -> None:
        self._message, self._kind, self._at = message, kind, time.time()
        print(f"[{kind}] {message}")

    def draw(self, frame: np.ndarray) -> None:
        if not self._message or time.time() - self._at > self.seconds:
            return
        height, width = frame.shape[:2]
        colour = {"info": _WHITE, "good": _ACCENT, "warn": (80, 200, 255),
                  "error": _ALERT}.get(self._kind, _WHITE)
        (tw, th), _ = cv2.getTextSize(self._message, _FONT, 0.6, 2)
        x, y = (width - tw) // 2, height - 100
        cv2.rectangle(frame, (x - 16, y - th - 14), (x + tw + 16, y + 14),
                      _PANEL, -1)
        _text(frame, self._message, (x, y), 0.6, colour, 2)


class Toolbar:
    """The top bar: colour swatches, eraser, brush sizes, page counter."""

    def __init__(self):
        self._candidate = None
        self._candidate_since = 0.0
        self._last_action = 0.0
        self._layout: dict = {}

    # -- layout ------------------------------------------------------------

    def layout(self, width: int) -> dict:
        """Compute hit boxes. Recomputed per frame so it survives a resize."""
        swatch_w, gap = 54, 7
        n = len(PALETTE)
        total = n * swatch_w + (n - 1) * gap
        start_x = max(300, width - total - 230)
        boxes = {}
        for i, (name, colour) in enumerate(PALETTE):
            x = start_x + i * (swatch_w + gap)
            boxes[("color", name)] = (x, 14, x + swatch_w, 52, colour)
        eraser_x = start_x + total + 14
        boxes[("tool", "ERASER")] = (eraser_x, 14, eraser_x + swatch_w, 52,
                                     (90, 90, 98))
        brush_x = eraser_x + swatch_w + 16
        for i, size in enumerate(BRUSH_SIZES):
            x = brush_x + i * 34
            boxes[("brush", size)] = (x, 14, x + 30, 52, (60, 62, 72))
        self._layout = {"boxes": boxes, "width": width}
        return self._layout

    def draw(self, frame: np.ndarray, *, color_name: str, eraser: bool,
             brush: int, page_index: int, page_count: int,
             shape_fix: bool) -> dict:
        height, width = frame.shape[:2]
        layout = self.layout(width)
        cv2.rectangle(frame, (0, 0), (width, TOOLBAR_HEIGHT), _PANEL, -1)
        cv2.line(frame, (0, TOOLBAR_HEIGHT), (width, TOOLBAR_HEIGHT),
                 (60, 64, 76), 1)

        _text(frame, "CONTACTLESS AIR-CANVAS", (16, 28), 0.62, _WHITE, 1,
              _FONT_TITLE)
        _text(frame, f"Page {page_index + 1}/{page_count}   "
                     f"Shape-fix {'ON' if shape_fix else 'OFF'}",
              (16, 52), 0.46, _DIM)
        _text(frame, "H: gesture help   R: reload rules   A: shape-fix   Q: quit",
              (16, 74), 0.42, (140, 148, 164))

        for (kind, key), (x1, y1, x2, y2, colour) in layout["boxes"].items():
            if x2 >= width:
                continue
            selected = (
                (kind == "color" and key == color_name and not eraser)
                or (kind == "tool" and eraser)
                or (kind == "brush" and key == brush)
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)
            if kind == "brush":
                cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2),
                           max(2, key // 2), _WHITE, -1, cv2.LINE_AA)
            if kind == "tool":
                _text(frame, "ERA", (x1 + 8, y2 - 13), 0.4, _WHITE)
            if selected:
                cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                              _WHITE, 2)
        return layout

    # -- interaction -------------------------------------------------------

    def hit(self, point) -> tuple | None:
        """Which control is under ``point``, if any."""
        x, y = point
        if y > TOOLBAR_HEIGHT:
            return None
        for key, (x1, y1, x2, y2, _colour) in self._layout.get("boxes", {}).items():
            if x1 <= x <= x2 and y1 - 6 <= y <= y2 + 24:
                return key
        return None

    def dwell_select(self, point, now: float) -> tuple | None:
        """Return a control once it has been hovered long enough.

        Returns ``None`` on every frame except the one where the dwell
        completes, so the caller can treat it as a single event.
        """
        target = self.hit(point)
        if target != self._candidate:
            self._candidate = target
            self._candidate_since = now
            return None
        if target is None:
            return None
        if (now - self._candidate_since >= DWELL_SECONDS
                and now - self._last_action >= REPEAT_SECONDS):
            self._last_action = now
            self._candidate_since = now
            return target
        return None

    def reset(self) -> None:
        self._candidate = None


def draw_cursor(frame: np.ndarray, point, colour, *, drawing: bool,
                eraser: bool, radius: int) -> None:
    """The pen tip. Filled while drawing, hollow while hovering, so the user can
    always tell whether they are leaving ink before they move."""
    centre = (int(point[0]), int(point[1]))
    if eraser:
        cv2.circle(frame, centre, radius, (230, 230, 235), 2, cv2.LINE_AA)
        cv2.line(frame, (centre[0] - 6, centre[1]), (centre[0] + 6, centre[1]),
                 (230, 230, 235), 1, cv2.LINE_AA)
        return
    cv2.circle(frame, centre, max(5, radius // 2), colour,
               -1 if drawing else 2, cv2.LINE_AA)
    cv2.circle(frame, centre, max(9, radius // 2 + 5), _WHITE, 1, cv2.LINE_AA)


def draw_hold_ring(frame: np.ndarray, point, progress: float,
                   label: str = "") -> None:
    """A filling arc around the cursor while a safe-hold gesture is building.

    Without this the two-second clear feels like the app has frozen; with it the
    user can see the action arming and can abort by changing gesture.
    """
    if progress <= 0.0:
        return
    centre = (int(point[0]), int(point[1]))
    radius = 34
    cv2.circle(frame, centre, radius, (70, 74, 86), 4, cv2.LINE_AA)
    cv2.ellipse(frame, centre, (radius, radius), -90, 0,
                int(360 * min(1.0, progress)), _ALERT, 4, cv2.LINE_AA)
    if label:
        _text(frame, f"{label} {int(progress * 100)}%",
              (centre[0] - 46, centre[1] - radius - 12), 0.5, _WHITE, 1)


def draw_finger_bars(frame: np.ndarray, measures: dict, thumb_ratio: float,
                     extension_ratio: float, origin=(24, 150)) -> None:
    """Per-finger readout: which fingers are registering, and by how much.

    Without this, a gesture that will not register is a black box -- the user
    sees only that nothing happened, with no way to tell whether it is their
    ring finger not straightening or the threshold being wrong. Showing the
    measurement against its threshold turns "it does not work" into "my middle
    finger reads 0.9 and needs 1.07", which a person can act on.
    """
    if not measures:
        return
    keys = ("thumb_ratio", "index", "middle", "ring", "little")
    labels = ("T", "I", "M", "R", "L")
    x, y = origin
    w, h = 272, 26 * len(keys) + 34
    cv2.rectangle(frame, (x - 12, y - 26), (x + w, y + h - 26), (22, 24, 30), -1)
    _text(frame, "FINGERS", (x, y - 6), 0.5, _DIM)
    for i, (key, label) in enumerate(zip(keys, labels)):
        value = float(measures.get(key, 0.0))
        threshold = thumb_ratio if i == 0 else extension_ratio
        up = value > threshold
        row_y = y + 24 + i * 26
        colour = _ACCENT if up else (110, 114, 128)
        _text(frame, label, (x, row_y), 0.62, colour, 1)

        # a bar whose midpoint is the threshold, so "nearly there" is visible
        bar_x, bar_w = x + 26, 120
        cv2.rectangle(frame, (bar_x, row_y - 12), (bar_x + bar_w, row_y - 1),
                      (48, 50, 60), -1)
        span = max(threshold * 1.6, 1e-6)
        fill = int(bar_w * min(1.0, value / span))
        cv2.rectangle(frame, (bar_x, row_y - 12), (bar_x + fill, row_y - 1),
                      colour, -1)
        mark = bar_x + int(bar_w * min(1.0, threshold / span))
        cv2.line(frame, (mark, row_y - 15), (mark, row_y + 2), (250, 250, 250), 1)

        _text(frame, f"{value:4.2f}", (bar_x + bar_w + 10, row_y), 0.46,
              colour if up else _DIM)
        _text(frame, "UP" if up else "--", (bar_x + bar_w + 62, row_y), 0.46,
              colour if up else (100, 104, 118))


def draw_hud(frame: np.ndarray, *, pattern_text: str, gesture_label: str,
             color_name: str, brush: int, eraser: bool, strokes: int,
             fps: float, hand: str) -> None:
    height, width = frame.shape[:2]
    panel_h = 78
    cv2.rectangle(frame, (10, height - panel_h - 10), (420, height - 10),
                  _PANEL, -1)
    _text(frame, f"Pattern {pattern_text}", (22, height - panel_h + 12), 0.56,
          _WHITE, 1)
    _text(frame, f"Action: {gesture_label}", (22, height - panel_h + 36), 0.54,
          _ACCENT if gesture_label == "DRAW" else _DIM, 1)
    tool = "ERASER" if eraser else f"{color_name} / {brush}px"
    _text(frame, f"{tool}   strokes {strokes}   hand {hand}",
          (22, height - panel_h + 58), 0.44, _DIM)
    _text(frame, f"{fps:4.1f} FPS", (width - 110, height - 20), 0.5, _DIM)


def draw_rules_overlay(frame: np.ndarray, rules, thumb_note: bool = True) -> None:
    """The live gesture cheat-sheet, toggled with 'H'.

    Generated from the loaded rule set rather than written out as fixed text, so
    it cannot drift out of date after the user rebinds something -- which is the
    whole promise of editable rules.
    """
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (12, 14, 20), -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)

    _text(frame, "GESTURE RULES  (edit rules.json, then press R to reload)",
          (40, 56), 0.72, _WHITE, 1, _FONT_TITLE)
    _text(frame, "pattern = [Thumb, Index, Middle, Ring, Little]   1 = finger up",
          (40, 84), 0.5, _DIM)

    y = 126
    for rule in rules:
        hold = f"  (hold {rule.hold_seconds:g}s)" if rule.hold_seconds > 0 else ""
        _text(frame, rule.pattern_text, (40, y), 0.58, _ACCENT, 1)
        _text(frame, f"{rule.action}{hold}", (190, y), 0.58, _WHITE, 1)
        if rule.description:
            _text(frame, rule.description, (360, y), 0.46, _DIM)
        y += 30
        if y > height - 80:
            break

    if thumb_note:
        _text(frame, "Note: thumb up/down is the least reliable finger to detect. "
                     "Run  python main.py --calibrate  to tune it.",
              (40, height - 42), 0.46, (80, 200, 255))
    _text(frame, "Press H to close", (width - 230, height - 42), 0.5, _DIM)
