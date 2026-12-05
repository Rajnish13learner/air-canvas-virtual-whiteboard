# Notes for the project report

Material for the write-up that is hard to reconstruct later: what was actually
built against the synopsis, the problems hit on the way, and what to measure.

---

## 1. Synopsis coverage

| Synopsis claim | Status | Where |
|---|---|---|
| Webcam capture, frame by frame | Done | `main.py` |
| MediaPipe Hands, 21 landmarks | Done | `aircanvas/hand.py` |
| Finger state as `[0,1,0,0,0]` | Done | `hand.finger_pattern` |
| Gesture matched via a rule table | Done | `aircanvas/gestures.py` |
| Drawing with smoothing | Done | `main.py`, exponential, alpha 0.68 |
| Canvas merged with live video | Done | `canvas.composite` |
| Toolbar for colours and tools | Done | `aircanvas/ui.py` |
| **User-defined gesture rules** | Done | `rules.json` + `gestures.RuleSet` |
| **Safe-hold for risky actions** | Done | `gestures.GestureEngine`, 2.0s on clear |
| **Shape auto-correction** | Done | `aircanvas/shapes.py` (reused, MIT) |
| **Multi-page board + PDF export** | Done | `canvas.Board`, `export.export_pdf` |
| All 7 default gestures from the table | Done | plus `new_page`, `export_pdf` |

Two actions were added beyond the synopsis table (`new_page`, `export_pdf`)
because the multi-page and PDF features needed gestures of their own.

---

## 2. Problems hit during development (good report material)

### 2.1 MediaPipe deleted the API every tutorial uses

`pip install mediapipe` today installs **1.3.0**, in which
`mediapipe.solutions` **does not exist**:

```
>>> import mediapipe as mp; mp.solutions
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

`mp.solutions.hands` is the legacy Solutions API that essentially every
OpenCV hand-tracking tutorial and GitHub project is written against. It was
removed in two separate release lines -- the 1.x line *and* 0.10.30 onwards --
so even a cautious `mediapipe<0.11` is not enough, because 0.10.35 is still
"0.10" and still has no `solutions`. Only `mediapipe<=0.10.29` carries it;
this project pins **0.10.21**, the last release of that sub-line and the last
that bundles the hand-landmark model inside the wheel (so no `.task` file has to
be downloaded and the app runs offline).

The modern replacement is the Tasks API
(`mediapipe.tasks.python.vision.HandLandmarker`), which needs an external
`hand_landmarker.task` model file. Porting to it is sensible future work, and is
the single biggest maintenance risk in this project.

### 2.2 Two OpenCV packages silently overwrite each other

`opencv-python` and `opencv-contrib-python` are **rival providers of the same
`cv2` module**. Installing both does not merge them: both wheels write the same
files and whichever installed last wins, with nothing in the install log to say
which one `import cv2` will give you. During setup this environment ended up
with `opencv-python 4.10.0.84` *and* `opencv-contrib-python 4.11.0.86`
installed simultaneously, with 4.10 active.

MediaPipe 0.10.21 depends on `opencv-contrib-python`, so that is the one to
name; contrib is a superset. It also must stay below 5.x, because OpenCV 5
requires `numpy>=2` while mediapipe 0.10.21 requires `numpy<2` -- the two cannot
coexist, and pip resolves it by silently downgrading numpy and breaking hand
tracking.

### 2.3 Python version

MediaPipe publishes no wheels for Python 3.13/3.14. The default `python3` on
this machine is 3.14.7, so `pip install mediapipe` fails outright. The project
uses an explicit `python3.11 -m venv .venv`.

### 2.4 Three logic bugs found by testing, not by looking

Worth describing in the report because each was found by a *test*, and each is
the kind of bug a demo video would hide:

1. **One-shot actions fired every frame.** `undo` bound to a held gesture
   deleted the whole drawing in about a second, because the action fired on all
   ~30 frames a second the pattern was visible. Fixed by latching: a one-shot
   action fires on the frame the gesture is *entered* and not again until a
   different pattern is seen. (`test_undo_fires_once_per_gesture`)

2. **Undo removed the wrong stroke.** Lifting the pen *into* the undo gesture
   fired undo before the just-finished stroke had been committed, so it deleted
   the *previous* mark and then added the new one. Found by an end-to-end run
   with a scripted hand: an erase swipe should have been undone, but a line
   disappeared instead. Fixed by committing any in-progress stroke *before*
   applying a one-shot action.

3. **Smoothing leaked between strokes.** The exponential smoother kept its state
   across pen-up, so each new stroke opened with a sweep from wherever the hand
   was last seen -- a hook the user never drew. It also stopped the shape
   recognizer from ever seeing a clean straight line (a drawn line classified as
   `unknown` instead of `line`). Fixed by resetting the smoother at pen-down.
   After the fix the same stroke classifies as `line` at 95% confidence.

### 2.5 Erasing had to be a stroke, not a per-frame dab

The first implementation added one small erase mark per frame, which added about
30 strokes per second to the page history and made `undo` useless for erasing
(it removed one dab). Erase now uses the same pen-down/commit path as drawing,
so one swipe is one undoable stroke.

---

## 3. The thumb limitation, honestly

The synopsis predicted that thumb gestures would be less reliable, and that
holds. The reason is geometric: the four fingers curl *in the plane of the palm*,
so "extended" can be tested by asking whether the fingertip is further from the
wrist than its own middle joint. The thumb folds *sideways across* the palm, and
a tucked thumb's tip can still be further from the wrist than its joint -- so the
same test is close to useless on it.

The thumb therefore gets a different test: an extended thumb sticks out past the
index knuckle, away from the little finger, so its tip is further from the
little-finger knuckle than the index-to-little knuckle span. A tucked thumb
lands between the knuckles and scores under it. Both quantities are measured on
the same hand, so the test is free of scale and rotation.

It is still the weakest of the five. Two things were done about it rather than
hiding it:

- `thumb_ratio` is a **tunable value** in `rules.json`, and
  `python main.py --calibrate` displays the live measurement against the
  threshold for each finger, so a user can set it for their own hand.
- Because gestures are editable, a user who cannot get a reliable thumb reading
  can bind every action to thumb-free patterns. **This is the clearest practical
  payoff of the configurable-rules idea**, and worth saying so in the report.

---

## 4. What to measure for the results section

The code is instrumented for this; the numbers still need collecting with a real
camera. Suggested table:

**Gesture recognition accuracy.** For each of the 9 default patterns, hold it 20
times and record how often the HUD shows the right action. Report per-gesture
accuracy and note which ones involve the thumb. Expect the thumb-dependent rows
to be worst -- that is the finding, not a failure.

**Effect of lighting.** Repeat a 20-trial run for `draw` under bright, normal and
dim light. Report detection rate.

**Frame rate.** The HUD shows live FPS. Record it at `--model-complexity 0` and
`1`, and state the machine (this one: Apple M1 Pro, 1280x720 capture).

**Shape correction accuracy.** Draw 15 each of circle, square and triangle in the
air; record the label shown in the toast. The recognizer also reports a
confidence, so report mean confidence alongside accuracy.

**Safe-hold effectiveness.** Try to trigger `clear` accidentally during 10
minutes of normal drawing; report the count (expected: zero). Then time how long
a deliberate clear takes.

**Smoothing trade-off.** Draw the same shape with `smoothing` at 0.4, 0.68 and
0.85 in `rules.json`, save each page, and show them side by side: low values are
shaky, high values lag and round off corners.

---

## 5. Suggested figures

1. Annotated screenshot: toolbar, cursor, HUD with the live pattern, hold ring.
2. The 21-landmark skeleton with the pattern `[0,1,0,0,0]` beside it.
3. Before/after of shape correction: the raw stroke and the fitted shape.
4. The `--calibrate` screen, for the thumb discussion.
5. `rules.json` next to the `H` help overlay, showing a rebound gesture taking
   effect -- the one figure that demonstrates the project's main claim.
6. An exported PDF page of handwritten notes.

---

## 6. Verification already done

```
$ python -m pytest tests/ -q
69 passed
```

Covering: finger patterns for all 9 default gestures; rotation invariance
(30-270 degrees) and scale invariance of the pattern; rule-file validation
(duplicate pattern, unknown action, wrong-length pattern, non-binary values,
negative hold) and fallback on a corrupt file; one-shot latching and
re-arming; the 2-second safe-hold not firing early, firing exactly once, its
progress rising monotonically, and resetting when aborted; latch release on hand
loss; live rule swapping; stroke undo clearing pixels; per-page independence of
undo and clear; black ink distinguishable from no ink; erase removing ink;
page navigation; stroke-buffer jitter rejection; circle/square/triangle/line
recognition including a noisy circle; scribbles and taps left alone; shape
correction preserving position; PNG and multi-page PDF export, and the refusal
to export a blank board.

An end-to-end run with a fake camera and a scripted hand also exercises the real
main loop (293 frames, 2 pages, shape correction, erase, undo, PNG and PDF
output). That harness is not in `tests/` because it monkey-patches OpenCV; it is
how bugs 2.4.2 and 2.4.3 were found.

### 2.6 Calibration: one constant does not fit every hand

The finger tests compare distances, and the cut-off that separates "extended"
from "curled" turned out to differ sharply from the shipped default. Measured on
the author's own hand with `calibrate_auto.py` (7 poses, ~50 frames each):

| Pose | Thumb measure |
|---|---|
| Fist (thumb tucked) | **1.16** |
| Index only | 0.69 |
| Thumbs up | 1.94 |
| Open palm | 1.93 |

The shipped `thumb_ratio` was **1.05**, below the tucked-thumb value of 1.16, so
a fist registered as `[1,0,0,0,0]` -> SAVE instead of `[0,0,0,0,0]` -> PAUSE.
Nearly every gesture involving a tucked thumb was misread. Re-setting it to
**1.5** - the middle of the empty band between 1.16 and 1.91 - fixed all of
them. `extension_ratio` was likewise moved from 1.12 to **1.07** (clean "down"
values peaked at 0.87; clean "up" values began at 1.27).

Two methodological points worth making in the report:

* **The auto-fit's own suggestion was rejected.** Minimising misclassification
  on the recorded samples proposed `thumb_ratio = 1.92`, which sits on the very
  edge of the "extended" cluster - statistically optimal on that sample, but one
  noisy frame from failing. A threshold in the middle of the gap is the right
  engineering choice even though it scores no better on the data.
* **Two of the seven recordings were unusable**, and the data said so. Every
  algorithm tried (2-D distance ratio, 2-D joint straightness, 3-D joint
  straightness, at four thresholds each) scored exactly 89%, failing on the same
  two poses. When every method agrees on where it fails, the labels are wrong,
  not the method: `INDEX + LITTLE` had been recorded as an open palm, and in
  `LITTLE ONLY` the little finger was never actually extended. An alternative
  algorithm was therefore **not** adopted - the evidence did not support it.

### 2.7 Three further bugs, and how each was found

1. **The capture tool and the app disagreed about every gesture.**
   `make_figures.py` built its `HandTracker` without passing the calibrated
   thresholds, so it silently used the built-in defaults while `main.py` used
   the tuned values from `rules.json`. The same hand gave different answers in
   the two tools. Found by the author reporting that gestures worked in the app
   but not in the capture tool - a report that only made sense once the two code
   paths were compared side by side.

2. **The eraser did nothing unless the hand was moving.** Erasing shared the
   pen's stroke buffer, which ignores movement below three pixels so that a
   resting pen does not pile up duplicate points. Correct for a pen; wrong for
   an eraser, where a palm held over a mark must rub it out. Worse, a stationary
   erase produced a one-point stroke, which was discarded - so whatever the user
   watched disappear came back at the next re-render. Both are now covered by
   `test_a_stationary_erase_dab_removes_ink`.

3. **Gesture failures were invisible to the user.** When a pose did not
   register there was no way to tell whether a finger was insufficiently
   straightened or a threshold was wrong. A live per-finger readout
   (`ui.draw_finger_bars`) now shows each finger's measurement against its
   threshold. This turned "it does not work" into "the middle finger reads 0.92
   and needs 1.07" - and revealed the real cause of most failures, which was
   fingers held half-curled rather than straight.

### Measured on the development machine (2026-12-05)

Apple M1 Pro, 1280x720 capture:

| Measure | Result |
|---|---|
| Frames captured | 90 / 90, no drops |
| Capture resolution | 1280 x 720 |
| Throughput, lite model (`--model-complexity 0`) | **29.9 FPS** |
| Throughput, accurate model (`--model-complexity 1`, now the default) | **27.6 FPS** |

Both figures sit at the camera's own 30 fps ceiling, which means the vision pipeline is **not** the
bottleneck -- it keeps up with the camera's own frame rate, so the interaction
is genuinely real time. Quote this with the hardware, since it is CPU-bound and
will differ on other machines.

**Still to be measured with a real camera** -- camera permission was not granted to
the terminal during development. Everything above is logic verification; the
accuracy, FPS and lighting numbers in section 4 still need a live run.
