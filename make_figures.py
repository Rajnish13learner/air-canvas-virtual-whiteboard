"""Capture every figure the submission needs, one guided step at a time.

    python make_figures.py                # with your webcam (what you want)
    python make_figures.py --synthetic    # no camera needed, for a fallback
    python make_figures.py --list         # just print the plan

The script puts a large instruction panel on screen telling you exactly what to
do, so you do not need to remember any gesture. Press SPACE to capture the step,
N to skip it, B to redo the previous one, Q to stop.

Figures land in ``docs/figures/`` together with ``FIGURES.md``, which says what
each one is for. The input/output pairs are deliberately captured from the SAME
frame, so the "input image" and "output image" in the report are honestly
related rather than two unconnected screenshots.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from aircanvas import shapes as shape_rec
from aircanvas.canvas import PALETTE_BY_NAME, Board, Stroke, composite
from aircanvas.export import export_pdf, save_page
from aircanvas.gestures import GestureEngine, RuleSet
from aircanvas.hand import (DEFAULTS, HandReading, HandTracker,
                            pattern_to_text)
from aircanvas.stroke import StrokeBuffer
from aircanvas.synthetic import hand_at
from aircanvas.ui import (TOOLBAR_HEIGHT, Toolbar, draw_cursor,
                          draw_finger_bars, draw_hold_ring,
                          draw_hud, draw_rules_overlay)

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "docs" / "figures"
RULES_PATH = HERE / "rules.json"
OUTPUT_DIR = HERE / "outputs"

PEN = PALETTE_BY_NAME["BLUE"]

# A fitted straight line is a correct result, but it makes a feeble
# before/after picture. The shape-correction figure waits for a closed shape.
CLOSED_LABELS = {"circle", "ellipse", "square", "rectangle", "triangle",
                 "pentagon", "hexagon"}


# --------------------------------------------------------------------------
# The capture plan. Each step: (filename, kind, title, instruction, serves)
#   kind  -> how the frame is annotated and saved
#   serves-> which mark in the rubric the figure is for
STEPS: tuple[tuple[str, str, str, str, str], ...] = (
    ("01_input_raw_frame", "raw",
     "INPUT 1 - the raw webcam frame",
     "Sit as you would to draw, hand up and visible. This saves the frame "
     "EXACTLY as the webcam gives it: no landmarks, no drawing, no toolbar.",
     "Input image (what the system consumes)"),

    ("02_input_landmarks", "landmarks",
     "INPUT 2 - the same frame, understood",
     "Hold your hand OPEN, palm towards the camera. This saves the 21 "
     "landmarks MediaPipe finds, and the finger pattern they produce.",
     "Necessity of the input image (why a live RGB frame is needed)"),

    ("03_gesture_draw", "gesture",
     "GESTURE - draw",
     "INDEX FINGER ONLY. Curl your thumb, middle, ring and little fingers. "
     "The HUD should read DRAW and pattern [0,1,0,0,0].",
     "User manual - gesture reference"),

    ("04_gesture_select", "gesture",
     "GESTURE - select",
     "INDEX + MIDDLE fingers up, the rest curled. The HUD should read "
     "SELECT and pattern [0,1,1,0,0].",
     "User manual - gesture reference"),

    ("05_gesture_erase", "gesture",
     "GESTURE - erase",
     "OPEN PALM, all five fingers up, palm to the camera. The HUD should "
     "read ERASE and pattern [1,1,1,1,1].",
     "User manual - gesture reference"),

    ("06_gesture_pause", "gesture",
     "GESTURE - pause",
     "MAKE A FIST, all fingers curled. The HUD should read PAUSE and "
     "pattern [0,0,0,0,0]. This is how you move your hand without drawing.",
     "User manual - gesture reference"),

    ("07_gesture_undo", "gesture",
     "GESTURE - undo",
     "LITTLE FINGER ONLY up (the 'pinky promise' shape). The HUD should read "
     "UNDO and pattern [0,0,0,0,1].",
     "User manual - gesture reference"),

    ("08_safehold_arming", "hold",
     "SAFE-HOLD - clear screen arming",
     "INDEX + LITTLE fingers up (a 'rock on' shape) and HOLD it. A red ring "
     "fills around your fingertip. This captures automatically at about "
     "half-full - keep holding until it saves.",
     "User manual - the safe-hold innovation"),

    ("09_cheatsheet", "cheatsheet",
     "THE GESTURE CHEAT-SHEET",
     "Nothing to do - this saves the in-app help overlay, generated from "
     "rules.json. Press SPACE.",
     "User manual - gesture reference"),

    ("10_shape_correction", "shape",
     "OUTPUT - shape auto-correction",
     "The board is now blank. With your INDEX FINGER ONLY, draw a big "
     "wobbly CIRCLE in the air and join it up, then make a FIST. It saves "
     "itself once it recognises a closed shape - a straight line will not do.",
     "Output image with justification (before/after)"),

    ("11_output_live_board", "board",
     "OUTPUT - the live board",
     "The board is now blank. Write your NAME with your INDEX FINGER (make "
     "a FIST between letters to lift the pen). When it looks good, make a "
     "FIST and press SPACE.",
     "Output image (the live result)"),

    ("12_output_saved_page", "page",
     "OUTPUT - the exported page",
     "Nothing to do - this saves the page as clean ink on white, exactly as "
     "the PNG/PDF export produces it, and also writes a real PDF. "
     "Press SPACE.",
     "Output image with justification (the saved artefact)"),
)


# --------------------------------------------------------------------------
def big_panel(frame, title: str, instruction: str, step: int, total: int,
              note: str = "") -> None:
    """The instruction panel. Deliberately large: it is read while the user's
    hand is in the air and their attention is on their fingers, not the text."""
    height, width = frame.shape[:2]
    panel_h = 150
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - panel_h), (width, height), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

    cv2.putText(frame, f"STEP {step}/{total}   {title}",
                (24, height - panel_h + 32), cv2.FONT_HERSHEY_DUPLEX, 0.74,
                (90, 230, 140), 1, cv2.LINE_AA)

    # wrap the instruction to the frame width
    words, line, y = instruction.split(), "", height - panel_h + 64
    for word in words:
        trial = f"{line} {word}".strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)[0][0] > width - 60:
            cv2.putText(frame, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                        (235, 235, 240), 1, cv2.LINE_AA)
            y += 26
            line = word
        else:
            line = trial
    if line:
        cv2.putText(frame, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                    (235, 235, 240), 1, cv2.LINE_AA)

    cv2.putText(frame, note or "SPACE capture    N skip    B back    Q quit",
                (24, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 210, 120) if note else (150, 158, 172), 1, cv2.LINE_AA)


def caption(frame, lines, origin=(24, 40)) -> None:
    """A caption block top-left, so a figure explains itself in the report."""
    x, y = origin
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
                for t in lines) + 28
    cv2.rectangle(frame, (x - 14, y - 30), (x + width, y + 26 * len(lines) - 4),
                  (22, 24, 30), -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (x, y + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (12, 12, 16), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (245, 245, 245), 1, cv2.LINE_AA)


def write(path: Path, image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"could not write {path}")
    print(f"  saved  {path.relative_to(HERE)}")
    return path


# --------------------------------------------------------------------------
class SyntheticTracker:
    """Stands in for HandTracker so the figure set can be built with no camera."""

    def __init__(self):
        self.pattern = (0, 1, 0, 0, 0)
        self.tip = (640.0, 400.0)
        self.extension_ratio = 1.12
        self.thumb_ratio = 1.05

    def read(self, frame):
        pts = hand_at(self.pattern, tip=self.tip)
        return HandReading(
            landmarks=pts, pattern=self.pattern, handedness="Right", raw=None,
            measures={"thumb_ratio": 1.0, "index": 1.3, "middle": 1.0,
                      "ring": 1.0, "little": 1.0},
        )

    def draw_skeleton(self, frame, reading):
        """A simple skeleton, since there is no MediaPipe protobuf to draw."""
        pts = reading.landmarks.astype(int)
        bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                 (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14),
                 (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
                 (5, 9), (9, 13), (13, 17)]
        for a, b in bones:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (90, 90, 100), 1,
                     cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, tuple(p), 3, (120, 200, 255), -1, cv2.LINE_AA)

    def close(self):
        pass


def synthetic_frame(width: int, height: int) -> np.ndarray:
    """A neutral backdrop, clearly marked so it is never mistaken for a photo."""
    ramp = np.linspace(48, 88, height, dtype=np.uint8)
    frame = np.repeat(ramp[:, None], width, axis=1)
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    cv2.putText(frame, "SYNTHETIC FRAME - no camera used",
                (width - 430, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (120, 170, 220), 1, cv2.LINE_AA)
    return frame


# --------------------------------------------------------------------------
class FigureSession:
    def __init__(self, args):
        self.args = args
        self.synthetic = args.synthetic
        self.rules = RuleSet.load(RULES_PATH)
        # The calibrated thresholds live in rules.json alongside the rules.
        # Forgetting to pass them here meant this tool ran on the built-in
        # defaults while the app used the user's tuned values -- the two
        # disagreed about what every gesture was.
        self.tuning = {**DEFAULTS, **self.rules.tuning}
        self.engine = GestureEngine(self.rules)
        self.board: Board | None = None
        self.buffer = StrokeBuffer(min_step=3.0)
        self.toolbar = Toolbar()
        self.smoothed = None
        self.saved: list[tuple[str, str]] = []
        self.pending_shape: tuple | None = None   # (before_img, after_img, label, conf)

        if self.synthetic:
            self.tracker = SyntheticTracker()
            self.camera = None
        else:
            self.tracker = HandTracker(
                model_complexity=args.model_complexity,
                extension_ratio=self.tuning["extension_ratio"],
                thumb_ratio=self.tuning["thumb_ratio"],
            )
            self.camera = cv2.VideoCapture(args.camera)
            if not self.camera.isOpened():
                self.camera.release()
                raise SystemExit(
                    f"\nERROR: could not open camera {args.camera}.\n\n"
                    "On macOS: System Settings > Privacy & Security > Camera,\n"
                    "enable your terminal app, then QUIT IT COMPLETELY "
                    "(Cmd-Q) and reopen.\n\n"
                    "No camera at all? Build a fallback set with:\n"
                    "    python make_figures.py --synthetic\n"
                )
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    # -- frame plumbing ----------------------------------------------------

    def already_captured(self, name: str) -> bool:
        """Has this step's figure been written by an earlier run?"""
        return ((FIGURES / f"{name}.png").exists()
                or (FIGURES / f"{name}_side_by_side.png").exists())

    def grab(self):
        if self.synthetic:
            return synthetic_frame(self.args.width, self.args.height)
        ok, frame = self.camera.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)

    def smooth(self, point):
        alpha = float(self.tuning["smoothing"])
        p = np.asarray(point, dtype=np.float64)
        if self.smoothed is None:
            self.smoothed = p
        else:
            self.smoothed = alpha * self.smoothed + (1.0 - alpha) * p
        return self.smoothed

    def pen(self, reading, state):
        """Drawing, so the board actually has content for the output figures."""
        if reading is None:
            if self.buffer.active:
                self.commit()
            self.smoothed = None
            return None
        if state.action == "draw":
            if not self.buffer.active:
                self.smoothed = None
            point = self.smooth(reading.index_tip)
            if point[1] > TOOLBAR_HEIGHT:
                head = self.buffer.head
                if self.buffer.extend(point) and head is not None:
                    self.board.page.paint_segment(head, self.buffer.head,
                                                  PEN, 8, "ink")
            return point
        if self.buffer.active:
            self.commit()
        return self.smooth(reading.index_tip)

    def commit(self):
        """End a stroke, keeping the before/after pair for the shape figure."""
        points = self.buffer.end()
        if points is None:
            return
        self.board.add(Stroke(points=points, color=PEN, width=8))
        raw_only = self.board.page.flatten()
        shape = shape_rec.classify(points)
        if shape.known and shape.confidence >= 0.45:
            self.board.page.replace_last(
                Stroke(points=shape.outline, color=PEN, width=8,
                       kind="ink", closed=shape.closed, label=shape.label,
                       confidence=shape.confidence))
            self.pending_shape = (raw_only, self.board.page.flatten(),
                                  shape.label, shape.confidence)
            print(f"  [shape] {shape.label} at {shape.confidence:.0%}")
        else:
            self.pending_shape = None

    # -- the loop ----------------------------------------------------------

    def run(self) -> int:
        FIGURES.mkdir(parents=True, exist_ok=True)
        print(f"\nCapturing {len(STEPS)} figures into "
              f"{FIGURES.relative_to(HERE)}/\n")
        if self.synthetic:
            print("SYNTHETIC MODE - no camera. Steps advance automatically.\n")

        # Resume where a previous run left off. An accidental quit should cost
        # the step you were on, not the ten you already did.
        index = 0
        while index < len(STEPS) and self.already_captured(STEPS[index][0]):
            index += 1
        if index > 0:
            print(f"Resuming at step {index + 1} "
                  f"({index} figure(s) already captured).\n")
        frames_on_step = 0
        quit_armed = False
        try:
            while index < len(STEPS):
                name, kind, title, instruction, serves = STEPS[index]
                frame = self.grab()
                if frame is None:
                    print("ERROR: lost the camera feed.", file=sys.stderr)
                    return 1
                height, width = frame.shape[:2]
                if self.board is None:
                    self.board = Board((height, width))
                else:
                    self.board.resize((height, width))

                if frames_on_step == 0 and kind in ("shape", "board"):
                    # These two steps are about ONE drawing. Leftovers from
                    # earlier steps make the figure hard to read, and for the
                    # shape step they hide which stroke was corrected.
                    self.board.page.clear()
                    self.buffer.cancel()
                    self.pending_shape = None

                clean = frame.copy()          # before ANY of our drawing
                reading = self.tracker.read(frame)
                now = time.time()
                state = self.engine.update(
                    reading.pattern if reading else None, now)

                if self.synthetic:
                    self.drive_synthetic(name, kind, frames_on_step)
                    reading = self.tracker.read(frame)
                    state = self.engine.update(reading.pattern, now)

                point = self.pen(reading, state)

                # the frame as the user sees it: board + UI
                view = frame.copy()
                ink, mask = self.board.layers()
                composite(view, ink, mask)
                self.toolbar.draw(view, color_name="BLUE", eraser=False,
                                  brush=8, page_index=self.board.index,
                                  page_count=self.board.count, shape_fix=True)
                if reading is not None:
                    self.tracker.draw_skeleton(view, reading)
                if point is not None:
                    draw_cursor(view, point, PEN,
                                drawing=state.is_drawing, eraser=False,
                                radius=8)
                    if state.hold_progress > 0:
                        draw_hold_ring(view, point, state.hold_progress,
                                       state.label)
                draw_hud(view,
                         pattern_text=(pattern_to_text(reading.pattern)
                                       if reading else "[-,-,-,-,-]"),
                         gesture_label=state.label, color_name="BLUE",
                         brush=8, eraser=False,
                         strokes=len(self.board.page.strokes), fps=0.0,
                         hand=reading.handedness if reading else "-")

                if reading is not None:
                    draw_finger_bars(view, reading.measures,
                                     self.tuning["thumb_ratio"],
                                     self.tuning["extension_ratio"])

                auto = self.auto_capture(kind, state)
                shown = view.copy()
                if kind == "cheatsheet":
                    draw_rules_overlay(shown, self.rules)
                note = auto if isinstance(auto, str) else ""
                if quit_armed:
                    note = "QUIT? press Q again to exit - any other key cancels"
                big_panel(shown, title, instruction, index + 1, len(STEPS),
                          note=note)

                if not self.synthetic:
                    cv2.imshow("Figure capture - Air Canvas", shown)
                    key = cv2.waitKey(1) & 0xFF
                else:
                    key = ord(" ") if self.ready_synthetic(kind, frames_on_step) else 255

                frames_on_step += 1
                take = (key == ord(" ")) or (auto is True)

                if key in (ord("q"), ord("Q"), 27):
                    if quit_armed:
                        print("\nStopped early. Re-run to resume where you "
                              "left off.")
                        break
                    # One stray keypress must not end the session.
                    quit_armed = True
                    continue
                if quit_armed and key != 255:
                    quit_armed = False
                if key in (ord("n"), ord("N")):
                    print(f"  skipped {name}")
                    index += 1
                    frames_on_step = 0
                    continue
                if key in (ord("b"), ord("B")) and index > 0:
                    index -= 1
                    frames_on_step = 0
                    continue
                if take:
                    self.capture(name, kind, serves, clean, frame, view,
                                 reading, state)
                    index += 1
                    frames_on_step = 0
        finally:
            if self.camera is not None:
                self.camera.release()
            self.tracker.close()
            cv2.destroyAllWindows()

        self.write_index()
        return 0

    # -- per-kind capture --------------------------------------------------

    def auto_capture(self, kind: str, state):
        """Steps that fire themselves when the right thing is on screen."""
        if kind == "hold":
            if 0.45 <= state.hold_progress <= 0.85:
                return True
            if state.hold_progress > 0:
                return f"holding... {state.hold_progress:.0%} - keep going"
            return "waiting for INDEX + LITTLE held"
        if kind == "shape":
            if self.pending_shape is not None:
                if self.pending_shape[2] in CLOSED_LABELS:
                    return True
                # a line or an open squiggle: discard and ask again
                label = self.pending_shape[2]
                self.pending_shape = None
                return f"that was a '{label}' - draw a closed CIRCLE"
            return "draw a circle with one finger, then make a fist"
        return False

    def capture(self, name, kind, serves, clean, frame, view, reading, state):
        print(f"[{name}]")
        if kind == "raw":
            write(FIGURES / f"{name}.png", clean)
            self.saved.append((f"{name}.png", serves))
            return

        if kind == "landmarks":
            annotated = clean.copy()
            if reading is not None:
                self.tracker.draw_skeleton(annotated, reading)
                caption(annotated, [
                    "MediaPipe Hands: 21 landmarks",
                    f"finger pattern {pattern_to_text(reading.pattern)}",
                    f"-> action: {state.label.lower()}",
                ])
            write(FIGURES / f"{name}.png", annotated)
            self.saved.append((f"{name}.png", serves))
            return

        if kind == "shape":
            if self.pending_shape is None:
                print("  nothing to capture")
                return
            before, after, label, conf = self.pending_shape
            write(FIGURES / f"{name}_before.png", before)
            write(FIGURES / f"{name}_after.png", after)
            side = np.hstack([before, after])
            cv2.line(side, (before.shape[1], 0),
                     (before.shape[1], side.shape[0]), (180, 180, 180), 2)
            caption(side, ["BEFORE - raw fingertip path"])
            caption(side, [f"AFTER - fitted {label} ({conf:.0%})"],
                    origin=(before.shape[1] + 24, 40))
            write(FIGURES / f"{name}_side_by_side.png", side)
            self.saved.append((f"{name}_side_by_side.png", serves))
            self.pending_shape = None
            return

        if kind == "page":
            page = self.board.page
            write(FIGURES / f"{name}.png", page.flatten())
            self.saved.append((f"{name}.png", serves))
            try:
                png = save_page(page, OUTPUT_DIR, index=self.board.index)
                print(f"  saved  {png.relative_to(HERE)}")
                pdf = export_pdf(self.board, OUTPUT_DIR)
                print(f"  saved  {pdf.relative_to(HERE)}")
            except ValueError as exc:
                print(f"  (no PDF: {exc})")
            return

        # gesture / hold / board / cheatsheet -> the composed view
        shot = view.copy()
        if kind == "cheatsheet":
            draw_rules_overlay(shot, self.rules)
        elif kind in ("gesture", "hold") and reading is not None:
            caption(shot, [f"pattern {pattern_to_text(reading.pattern)}",
                           f"action: {state.label.lower()}"],
                    origin=(24, TOOLBAR_HEIGHT + 44))
        write(FIGURES / f"{name}.png", shot)
        self.saved.append((f"{name}.png", serves))

    # -- synthetic driving -------------------------------------------------

    #: which finger pattern each gesture step should show in synthetic mode
    SYNTHETIC_PATTERNS = {
        "03_gesture_draw": (0, 1, 0, 0, 0),
        "04_gesture_select": (0, 1, 1, 0, 0),
        "05_gesture_erase": (1, 1, 1, 1, 1),
        "06_gesture_pause": (0, 0, 0, 0, 0),
        "07_gesture_undo": (0, 0, 0, 0, 1),
    }

    def drive_synthetic(self, name: str, kind: str, frames: int) -> None:
        if kind in ("raw", "landmarks"):
            self.tracker.pattern = (1, 1, 1, 1, 1)
            self.tracker.tip = (760.0, 300.0)
        elif kind == "gesture":
            self.tracker.pattern = self.SYNTHETIC_PATTERNS.get(
                name, (0, 1, 0, 0, 0))
            self.tracker.tip = (760.0, 300.0)
        elif kind == "hold":
            self.tracker.pattern = (0, 1, 0, 0, 1)
            self.tracker.tip = (640.0, 360.0)
        elif kind == "shape":
            t = min(1.0, frames / 70.0)
            if t < 1.0:
                self.tracker.pattern = (0, 1, 0, 0, 0)
                ang = 2 * np.pi * t * 0.97
                self.tracker.tip = (520.0 + 150.0 * np.cos(ang),
                                    380.0 + 150.0 * np.sin(ang))
            else:
                self.tracker.pattern = (0, 0, 0, 0, 0)
        elif kind == "board":
            t = min(1.0, frames / 50.0)
            if t < 1.0:
                self.tracker.pattern = (0, 1, 0, 0, 0)
                self.tracker.tip = (780.0 + 220.0 * t, 280.0 + 90.0 *
                                    np.sin(6 * np.pi * t))
            else:
                self.tracker.pattern = (0, 0, 0, 0, 0)

    def ready_synthetic(self, kind: str, frames: int) -> bool:
        if kind in ("raw", "landmarks", "gesture", "cheatsheet", "page"):
            return frames >= 3
        if kind == "board":
            return frames >= 60
        return False      # hold and shape fire via auto_capture

    # -- index -------------------------------------------------------------

    def write_index(self) -> None:
        path = FIGURES / "FIGURES.md"
        lines = [
            "# Figures for the submission",
            "",
            "Generated by `python make_figures.py`"
            + (" `--synthetic`" if self.synthetic else "") + ".",
            "",
            "| File | What it shows / which mark it serves |",
            "|---|---|",
        ]
        for filename, serves in self.saved:
            lines.append(f"| `{filename}` | {serves} |")
        lines += [
            "",
            "## How the input and output figures relate",
            "",
            "`01_input_raw_frame.png` and `02_input_landmarks.png` are the "
            "SAME kind of frame at the same moment in the pipeline: the first "
            "is what the webcam hands over, the second is what the system "
            "extracts from it. That pairing is the argument for why the input "
            "has to be a live RGB frame rather than a still picture.",
            "",
            "`10_shape_correction_side_by_side.png` is the clearest single "
            "output figure: the left half is the raw fingertip path, the right "
            "half is the shape the system fitted to it.",
            "",
            "`12_output_saved_page.png` is the exported artefact - ink on "
            "white, no camera image, which is what makes it usable as notes.",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote {path.relative_to(HERE)}")
        print(f"Captured {len(self.saved)} figures.\n")


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture the figures needed for the project submission.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model-complexity", type=int, choices=[0, 1], default=1)
    parser.add_argument("--synthetic", action="store_true",
                        help="generate the figures with no camera (fallback)")
    parser.add_argument("--list", action="store_true",
                        help="print the capture plan and exit")
    args = parser.parse_args(argv)

    if args.list:
        print(f"\n{len(STEPS)} figures will be captured:\n")
        for i, (name, _kind, title, instruction, serves) in enumerate(STEPS, 1):
            print(f"{i:2d}. {name}")
            print(f"    {title}")
            print(f"    do: {instruction}")
            print(f"    for: {serves}\n")
        return 0

    return FigureSession(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
