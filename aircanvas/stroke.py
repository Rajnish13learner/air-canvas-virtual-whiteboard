"""Capture a fingertip's path over time and decide when one stroke has ended.

The recognizer only ever sees a finished stroke, so this is where "pen down"
becomes a list of points and "pen up" becomes a shape. Two details matter more
than they look:

* **Minimum step distance.** Tracking runs at camera framerate, but a fingertip
  held still for half a second would otherwise contribute thirty identical
  points, and identical points make arc-length resampling divide by zero.
* **Maximum points.** A long scribble at 30fps is thousands of points; the
  recognizer needs a bounded input no matter how long someone draws for.

Like `geometry.py`, this is pure numpy so it can be driven from a test or the
eval harness without a camera.
"""

from __future__ import annotations

import numpy as np

__all__ = ["StrokeBuffer"]


class StrokeBuffer:
    """Accumulates fingertip positions while the pen is down."""

    def __init__(self, min_step: float = 3.0, max_points: int = 4000):
        self.min_step = float(min_step)
        self.max_points = int(max_points)
        self._points: list[tuple[float, float]] = []

    # -- lifecycle ---------------------------------------------------------

    def begin(self, point) -> None:
        """Start a new stroke at `point`, discarding any previous one."""
        self._points = [(float(point[0]), float(point[1]))]

    def extend(self, point) -> bool:
        """Add `point` if it moved far enough. Returns True if it was added."""
        if not self._points:
            self.begin(point)
            return True
        if len(self._points) >= self.max_points:
            return False

        last = self._points[-1]
        dx = float(point[0]) - last[0]
        dy = float(point[1]) - last[1]
        if dx * dx + dy * dy < self.min_step * self.min_step:
            return False

        self._points.append((float(point[0]), float(point[1])))
        return True

    def end(self) -> np.ndarray | None:
        """Finish the stroke. Returns its points, or None if it was too short.

        Ending an already-empty buffer is legal and returns None -- it is what
        happens whenever the caller ends a stroke that the min-step rule never
        let accumulate a second point, which is the common case for a mistaken
        tap. `points` is None then, so it has to be checked before `len`.
        """
        points = self.points
        self._points = []
        if points is None or len(points) < 2:
            return None
        return points

    def cancel(self) -> None:
        """Throw the in-progress stroke away without producing anything."""
        self._points = []

    # -- accessors ---------------------------------------------------------

    @property
    def active(self) -> bool:
        return len(self._points) > 0

    @property
    def point_count(self) -> int:
        return len(self._points)

    @property
    def points(self) -> np.ndarray | None:
        """The points so far, as a (N, 2) float64 array."""
        if not self._points:
            return None
        return np.asarray(self._points, dtype=np.float64)

    @property
    def head(self) -> tuple[float, float] | None:
        """The most recent point, for drawing the live tip."""
        return self._points[-1] if self._points else None
