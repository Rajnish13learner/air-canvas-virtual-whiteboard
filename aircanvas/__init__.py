"""Contactless Air-Canvas & Virtual Whiteboard with Custom Gesture Rules.

Package layout, and why the seams are where they are:

* :mod:`aircanvas.hand`      camera -> 21 landmarks -> a five-finger pattern
* :mod:`aircanvas.gestures`  pattern -> action, via a user-editable rule table
* :mod:`aircanvas.canvas`    strokes, undo, erasing, pages
* :mod:`aircanvas.shapes`    one finished stroke -> a clean fitted shape
* :mod:`aircanvas.geometry`  pure-numpy 2-D maths used by the recognizer
* :mod:`aircanvas.stroke`    fingertip path capture and stroke-end detection
* :mod:`aircanvas.export`    pages out as PNG and PDF
* :mod:`aircanvas.ui`        toolbar, cursor, HUD, hold ring

The import graph runs one way: ``geometry`` imports nothing of ours, and
``gestures``, ``geometry``, ``stroke`` and ``shapes`` never touch a camera. That
is what lets the test suite exercise the gesture rules and the shape recognizer
headlessly, with no webcam and no display.
"""

__version__ = "1.0.0"
__all__ = ["canvas", "export", "gestures", "geometry", "hand", "shapes",
           "stroke", "ui"]
