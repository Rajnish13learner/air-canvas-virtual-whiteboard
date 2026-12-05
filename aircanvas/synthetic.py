"""A fake hand, built from numbers instead of a camera.

Two jobs:

* the test suite checks the gesture layer against hand shapes it controls
  exactly, with no webcam and no lighting to argue about;
* ``make_figures.py --synthetic`` can produce the whole figure set on a machine
  with no working camera, so the submission is never blocked on a permission
  dialog.

Landmarks follow MediaPipe's 21-point topology and are laid out like a right
hand seen palm-on: wrist at the bottom, knuckles in a row above it, each finger
either extended upward or curled back toward the palm.
"""

from __future__ import annotations

import numpy as np

__all__ = ["make_hand", "hand_at"]


def make_hand(thumb: int = 0, index: int = 0, middle: int = 0,
              ring: int = 0, little: int = 0) -> np.ndarray:
    """A (21, 2) landmark array for the given finger pattern, in pixels."""
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = (300, 500)                       # wrist

    # Knuckles (MCP joints): index 5, middle 9, ring 13, little 17.
    pts[5] = (260, 380)
    pts[9] = (300, 375)
    pts[13] = (340, 380)
    pts[17] = (378, 390)

    for mcp_i, pip_i, tip_i, up in (
        (5, 6, 8, index),
        (9, 10, 12, middle),
        (13, 14, 16, ring),
        (17, 18, 20, little),
    ):
        mcp = pts[mcp_i]
        pts[pip_i] = mcp + (0, -45)
        pts[tip_i] = mcp + (0, -110) if up else mcp + (0, 18)
        pts[tip_i - 1] = (pts[pip_i] + pts[tip_i]) / 2      # DIP joint

    # The thumb folds sideways, not in the plane of the other four: extended
    # reaches away from the little finger, tucked folds in across the palm.
    pts[1] = (250, 470)
    pts[2] = (225, 440)
    if thumb:
        pts[3] = (185, 415)
        pts[4] = (150, 395)
    else:
        pts[3] = (255, 420)
        pts[4] = (290, 405)
    return pts


def hand_at(pattern, tip=None, palm=None) -> np.ndarray:
    """``make_hand(*pattern)`` translated so a chosen point lands where asked.

    ``tip`` moves the index fingertip (landmark 8); ``palm`` moves the palm
    centre. Used to walk a synthetic hand along a drawing path.
    """
    pts = make_hand(*pattern)
    if tip is not None:
        pts = pts + (np.asarray(tip, dtype=np.float64) - pts[8])
    elif palm is not None:
        centre = pts[[0, 5, 9, 13, 17]].mean(axis=0)
        pts = pts + (np.asarray(palm, dtype=np.float64) - centre)
    return pts
