# Contactless Air-Canvas & Virtual Whiteboard with Custom Gesture Rules

Draw, write and erase in the air in front of an ordinary laptop webcam. No
stylus, no touchscreen, no extra hardware.

**Computer Vision - CIA-1 Component B**
Rajnish Kumar | Register No: 2547143 | Christ University

---

## What makes this different from a normal air-drawing demo

Most air-canvas projects hard-code their gestures, so the user has to learn the
developer's hand. This one treats gestures as **data**:

1. **User-defined gesture rules.** The finger-pattern to action mapping lives in
   `rules.json`. Rebinding "erase" to a different finger combination is a text
   edit, not a code change. Press `R` in the app to reload without restarting.
   A left-handed user, or anyone who cannot comfortably raise a particular
   finger, can make the board fit their hand.
2. **Safe-hold on destructive actions.** `Clear Screen` only fires after its
   gesture is held for two full seconds, with a filling ring on screen showing
   it arming. Changing gesture aborts it. A momentarily misread finger cannot
   destroy a page.
3. **Shape auto-correction.** A rough circle, square or triangle is replaced by
   a clean fitted one. Handwriting and scribbles are deliberately left alone.
   Toggle with `A`.
4. **Multi-page board with PDF export.** Pages work like slides, and the whole
   set exports as a single PDF of notes.

---

> **Submitting this project?** Follow
> [`docs/SUBMISSION-GUIDE.md`](docs/SUBMISSION-GUIDE.md) — it covers capturing
> the input/output figures, running the user manual, building the zip and
> pushing to GitHub.

## Setup

MediaPipe needs **Python 3.10-3.12**. It publishes no wheels for 3.13 or 3.14,
so if your default `python3` is newer you must name an older one explicitly.

```bash
cd "<this folder>"

python3.11 -m venv .venv            # 3.10, 3.11 or 3.12
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### macOS: grant camera permission (one time)

OpenCV cannot open the webcam until the app you run Python *from* is allowed to
use the camera. If you see `could not open camera 0`, this is almost always why:

1. **System Settings > Privacy & Security > Camera**
2. Enable the toggle for **Terminal** (or iTerm, or VS Code -- whichever you run
   `python` from).
3. **Quit that app completely** (Cmd-Q, not just close the window) and reopen it.

Then check it works:

```bash
python -c "import cv2; c=cv2.VideoCapture(0); print('camera ok:', c.isOpened()); c.release()"
```

### Run

```bash
python main.py                  # the board
python main.py --list-rules     # print the gesture table and exit
python main.py --calibrate      # live finger measurements, for tuning
python main.py --camera 1       # a different camera
python -m pytest tests/ -q      # 69 tests, no camera needed
```

---

## Default gesture rules

`pattern = [Thumb, Index, Middle, Ring, Little]`, where `1` means the finger is up.

| Pattern | Gesture | Action |
|---|---|---|
| `[0,1,0,0,0]` | Index only | **Draw** |
| `[0,1,1,0,0]` | Index + Middle | **Select** a colour or tool (hover a swatch) |
| `[1,1,1,1,1]` | Open palm | **Erase** under the palm |
| `[0,0,0,0,0]` | Fist | **Pause** (pen up, move freely) |
| `[0,0,0,0,1]` | Little finger | **Undo** the last stroke |
| `[1,0,0,0,0]` | Thumbs up | **Save** the page as PNG |
| `[0,1,0,0,1]` | Index + Little, **held 2s** | **Clear** the page |
| `[1,1,0,0,0]` | Thumb + Index | **New page** |
| `[0,1,1,1,0]` | Index + Middle + Ring | **Export PDF** |

Every one of these is editable. Available actions: `draw`, `select`, `erase`,
`pause`, `undo`, `save`, `clear`, `new_page`, `next_page`, `prev_page`,
`export_pdf`.

### Rebinding a gesture

Edit `rules.json` and press `R` in the running app:

```json
{
  "pattern": [0, 0, 1, 0, 0],
  "action": "draw",
  "description": "Middle finger only - draws"
}
```

Add `"hold_seconds": 1.5` to any rule to make it require a deliberate hold.
An invalid file is reported and the built-in defaults are used, so a
half-finished edit never leaves you without a working board.

## Keyboard (mirrors every gesture)

| Key | Action | | Key | Action |
|---|---|---|---|---|
| `H` | gesture help overlay | | `U` | undo |
| `R` | reload `rules.json` | | `C` | clear page |
| `A` | shape auto-correction on/off | | `S` | save page PNG |
| `E` | eraser on/off | | `P` | export PDF |
| `+` / `-` | brush size | | `N` | new page |
| `Q` / `Esc` | quit | | `[` / `]` | previous / next page |

The keyboard exists so the project stays demonstrable if the lighting is too
poor for reliable tracking.

---

## How it works

```
webcam frame
   -> OpenCV capture, mirrored                       main.py
   -> MediaPipe Hands, 21 landmarks                  aircanvas/hand.py
   -> five-finger pattern [T,I,M,R,L]                aircanvas/hand.py
   -> rule table lookup -> action                    aircanvas/gestures.py
   -> fingertip path captured while pen is down      aircanvas/stroke.py
   -> stroke fitted to a clean shape on pen-up       aircanvas/shapes.py
   -> stroke appended to the page (undoable)         aircanvas/canvas.py
   -> ink composited over the live video             aircanvas/canvas.py
   -> toolbar, cursor, HUD, hold ring drawn on top   aircanvas/ui.py
   -> pages saved as PNG / exported as one PDF       aircanvas/export.py
```

The import graph runs one way: `geometry`, `stroke`, `shapes` and `gestures`
never touch a camera or a window. That is what lets 69 tests verify the gesture
rules, the two-second safe-hold and the shape recognizer headlessly.

### Three decisions worth defending

**Finger extension is measured from the wrist, not by comparing y values.** The
usual tutorial test is `tip.y < pip.y` -- "the tip is higher than the knuckle, so
the finger is up". It breaks as soon as the hand tilts: point your hand sideways
and every finger reads as down though the hand has not changed shape. Distance
from the wrist is orientation-free. `tests/test_gestures.py` asserts the pattern
is unchanged through rotations of 30-270 degrees, which a y-comparison fails.

**Strokes are stored as vectors, not painted into one bitmap.** Painting
straight onto an image makes undo impossible: once pixels are blended there is
no record of which stroke put them there. A list of strokes makes undo a
`pop()`, lets shape correction *replace* the mark it just recognised, and lets a
page be re-rendered at any size for export.

**The page carries a mask as well as a colour image.** The board is composited
over live video, so "no ink here" and "black ink here" must be distinguishable.
A single BGR buffer conflates them -- which is why naive air-canvas demos cannot
draw in black. The mask is the alpha channel.

---

## Known limitations

These are real and were measured, not hidden:

- **The thumb is the least reliable finger.** It folds sideways rather than
  curling, so the wrist-distance test that works for the other four does not
  apply to it; it gets its own across-the-palm test. Any gesture whose pattern
  depends on the thumb (`erase`, `save`, `new_page` by default) is the most
  likely to misfire. `python main.py --calibrate` shows the live measurement so
  the `thumb_ratio` in `rules.json` can be set per hand -- and because gestures
  are editable, a user who cannot get a reliable thumb reading can simply bind
  those actions to thumb-free patterns.
- **Lighting and background matter.** MediaPipe loses the hand in low light or
  against a busy, skin-toned background.
- **Only one hand is tracked.** Two-handed gestures are future scope.
- **Shape correction is for geometry, not writing.** Open curvy strokes are left
  verbatim by design, but a deliberately wobbly line will be straightened.
  Press `A` to turn it off while handwriting.
- **Drawing depth is not sensed.** A single webcam gives no reliable depth, so
  pen-up/pen-down is a *gesture*, not a distance from the screen.

---

## Attribution

This project reuses the shape recognizer from an MIT-licensed open-source
project and was informed by another. **See [`NOTICE.md`](NOTICE.md)** for exactly
what came from where, and cite it in the report.

## Files

```
main.py                 application loop, calibration, CLI
rules.json              the editable gesture table
requirements.txt        pinned dependencies (read the comments)
NOTICE.md               attribution and provenance
aircanvas/
  hand.py               landmarks -> five-finger pattern
  gestures.py           rule table, validation, safe-hold, latching
  canvas.py             strokes, undo, erase, pages, compositing
  shapes.py             stroke -> clean fitted shape        [MIT, reused]
  geometry.py           pure-numpy 2-D maths                [MIT, reused]
  stroke.py             fingertip path capture              [MIT, reused]
  export.py             PNG and multi-page PDF
  ui.py                 toolbar, cursor, HUD, hold ring
make_figures.py         guided screenshot capture for the report
make_submission.sh      builds the submission zip
User_Manual.ipynb       the user manual (runs without a camera)
tests/                  69 headless tests
docs/
  SUBMISSION-GUIDE.md   step-by-step submission instructions
  REPORT-NOTES.md       material for the written report
  figures/              captured input/output figures
outputs/                saved pages and PDFs appear here
```
