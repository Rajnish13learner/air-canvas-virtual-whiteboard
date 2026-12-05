# Attribution and provenance

This project is **not** written entirely from scratch, and this file records
exactly what came from where. Please keep it with the code, and cite it in the
project report.

## Code reused from open-source projects

### `aircanvas/shapes.py`, `aircanvas/geometry.py`, `aircanvas/stroke.py`

Taken essentially unchanged from **medhanshcodezz/air-canvas**
(<https://github.com/medhanshcodezz/air-canvas>), MIT License, Copyright (c)
2026 Medhansh Mittal. The full licence text is in
`docs/UPSTREAM-LICENSE-medhanshcodezz-air-canvas.txt`.

These three modules provide the shape auto-correction described in the
synopsis: a stroke is resampled, then every plausible primitive (circle,
ellipse, rotated rectangle, triangle, pentagon, hexagon) is fitted to it and the
one the stroke actually lies closest to wins. They were reused rather than
rewritten because the residual-based approach in them is better than a
corner-counting heuristic, and because they are pure NumPy, which keeps the
recognizer testable without a camera.

**If you are asked in a viva what this code does, you are expected to be able
to explain it.** The two ideas to understand are: (1) shapes are chosen by
*measuring* which fitted shape the stroke is closest to, not by a ladder of
thresholds, and (2) `closure_ratio` decides "closed shape" vs "line" using the
larger of two measures, because dividing the end-to-end gap by path length is
fooled by a shaky hand.

### Reference: `reda-trouki/air-canvas`

<https://github.com/reda-trouki/air-canvas> (no licence file at time of use, so
**no code was copied from it**). It was read to confirm the standard structure
of an OpenCV + MediaPipe drawing loop: mirror the frame, smooth the fingertip
exponentially, keep the ink on a separate buffer and alpha-blend it over the
video, and redraw the toolbar after compositing so it is not dimmed. Those are
general techniques rather than copied text, but the repository is credited here
because it is where they were learned.

## Written for this project

Everything else is original work for this submission:

| File | What it contributes |
|---|---|
| `aircanvas/hand.py` | landmarks to a five-finger pattern; wrist-relative extension test; the separate thumb test and its calibration measures |
| `aircanvas/gestures.py` | the user-editable JSON rule table, validation, one-shot latching, and the safe-hold timer |
| `aircanvas/canvas.py` | vector strokes, the ink+mask pair, undo, erasing, multi-page board |
| `aircanvas/export.py` | PNG and multi-page PDF export |
| `aircanvas/ui.py` | toolbar, dwell selection, cursor, HUD, hold ring, generated cheat-sheet |
| `main.py` | the application loop, calibration mode, keyboard fallbacks |
| `tests/` | 69 headless tests covering the gesture rules, safe-hold, board and export |

The four features the synopsis names as the project's innovation -- user-defined
gesture rules, safe-hold on destructive actions, shape auto-correction wired
into a live board, and multi-page PDF export -- are not provided by any single
upstream project. The shape *recognizer* is reused; everything that turns it
into a configurable whiteboard is new.
