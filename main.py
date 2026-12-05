"""Contactless Air-Canvas & Virtual Whiteboard with Custom Gesture Rules.

Run it::

    python main.py                 # the board
    python main.py --calibrate     # live finger measurements, for tuning
    python main.py --list-rules    # print the loaded gesture table and exit

Keys:  H help   R reload rules   A shape-fix   N new page   [ ] page   U undo
       C clear  S save page      P export PDF  +/- brush    Q quit

This file is deliberately only the loop: read a frame, ask
:mod:`aircanvas.hand` what the hand is doing, ask :mod:`aircanvas.gestures`
what that means, and apply it. Every decision that could be tested without a
camera lives in a module that has no camera in it.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from aircanvas import shapes as shape_rec
from aircanvas.canvas import (BRUSH_SIZES, ERASER_WIDTHS, PALETTE_BY_NAME,
                              Board, Stroke, composite)
from aircanvas.export import export_pdf, save_page
from aircanvas.gestures import GestureEngine, RuleSet
from aircanvas.hand import DEFAULTS, HandTracker, pattern_to_text
from aircanvas.stroke import StrokeBuffer
from aircanvas.ui import (TOOLBAR_HEIGHT, Toast, Toolbar, draw_cursor,
                          draw_finger_bars,
                          draw_hold_ring, draw_hud, draw_rules_overlay)

HERE = Path(__file__).resolve().parent
RULES_PATH = HERE / "rules.json"
OUTPUT_DIR = HERE / "outputs"
WINDOW = "Contactless Air-Canvas"


# ---------------------------------------------------------------------------
def open_camera(index: int, width: int, height: int):
    """Open the webcam, with a diagnosis instead of a bare False on failure."""
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        print(
            f"\nERROR: could not open camera {index}.\n"
            "\nOn macOS this is almost always the camera permission, not the code:\n"
            "  System Settings > Privacy & Security > Camera\n"
            "  -> enable it for Terminal (or iTerm / VS Code, whichever you run from),\n"
            "     then quit that app completely and reopen it.\n"
            "\nOtherwise: close Zoom/Teams/Photo Booth, or try --camera 1.\n",
            file=sys.stderr,
        )
        return None
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera


def run_calibration(args) -> int:
    """Show the live finger measurements so thresholds can be tuned by hand.

    This exists because the thumb test is genuinely the weak point of
    landmark-based gesture work, and the honest fix is to let each user find the
    number that suits their hand rather than pretend one constant fits everyone.
    """
    rules = RuleSet.load(RULES_PATH)
    tuning = {**DEFAULTS, **rules.tuning}
    camera = open_camera(args.camera, args.width, args.height)
    if camera is None:
        return 2

    tracker = HandTracker(
        model_complexity=args.model_complexity,
        extension_ratio=tuning["extension_ratio"],
        thumb_ratio=tuning["thumb_ratio"],
    )
    print("\nCalibration: hold each finger up and down, and watch the ratios.")
    print("A finger reads UP when its ratio exceeds the threshold shown.")
    print("Put your chosen values in rules.json under 'tuning'. Q to quit.\n")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            reading = tracker.read(frame)
            cv2.rectangle(frame, (10, 10), (470, 250), (30, 32, 40), -1)
            cv2.putText(frame, "CALIBRATION", (24, 42), cv2.FONT_HERSHEY_DUPLEX,
                        0.7, (245, 245, 245), 1, cv2.LINE_AA)
            if reading is None:
                cv2.putText(frame, "no hand visible", (24, 76),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (170, 178, 192), 1,
                            cv2.LINE_AA)
            else:
                tracker.draw_skeleton(frame, reading)
                rows = [
                    ("thumb", reading.measures["thumb_ratio"],
                     tuning["thumb_ratio"], reading.pattern[0]),
                    ("index", reading.measures["index"],
                     tuning["extension_ratio"], reading.pattern[1]),
                    ("middle", reading.measures["middle"],
                     tuning["extension_ratio"], reading.pattern[2]),
                    ("ring", reading.measures["ring"],
                     tuning["extension_ratio"], reading.pattern[3]),
                    ("little", reading.measures["little"],
                     tuning["extension_ratio"], reading.pattern[4]),
                ]
                y = 76
                for name, measured, threshold, bit in rows:
                    colour = (90, 230, 140) if bit else (150, 150, 160)
                    cv2.putText(
                        frame,
                        f"{name:7s} {measured:5.2f}  / {threshold:4.2f}  "
                        f"{'UP' if bit else 'down'}",
                        (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, colour, 1,
                        cv2.LINE_AA,
                    )
                    y += 30
                cv2.putText(frame, f"pattern {pattern_to_text(reading.pattern)}",
                            (24, y + 6), cv2.FONT_HERSHEY_DUPLEX, 0.6,
                            (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW + " - calibration", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


# ---------------------------------------------------------------------------
class AirCanvasApp:
    """Holds the mutable state the loop works on, so the loop stays readable."""

    def __init__(self, args):
        self.args = args
        self.rules = RuleSet.load(RULES_PATH)
        self.tuning = {**DEFAULTS, "shape_fix": True,
                       "shape_min_confidence": 0.45, **self.rules.tuning}
        self.engine = GestureEngine(self.rules)
        self.tracker = HandTracker(
            model_complexity=args.model_complexity,
            extension_ratio=self.tuning["extension_ratio"],
            thumb_ratio=self.tuning["thumb_ratio"],
        )
        self.board: Board | None = None
        self.buffer = StrokeBuffer(min_step=3.0)
        self.toolbar = Toolbar()
        self.toast = Toast()

        self.color_name = "BLUE"
        self.color = PALETTE_BY_NAME["BLUE"]
        self.eraser = False
        self.brush_index = 1
        self.eraser_index = 1
        self.shape_fix = bool(self.tuning["shape_fix"])
        self.show_help = False

        # Pen state captured at pen-down and held for the whole stroke, so
        # changing colour mid-stroke cannot recolour its earlier half.
        self.pen_kind = "ink"
        self.pen_width = BRUSH_SIZES[1]
        self.pen_color = PALETTE_BY_NAME["BLUE"]

        self.smoothed: np.ndarray | None = None
        self.fps = deque(maxlen=20)
        self._last_time = time.time()

    # -- helpers -----------------------------------------------------------

    @property
    def brush(self) -> int:
        return BRUSH_SIZES[self.brush_index]

    def smooth(self, point) -> np.ndarray:
        """Exponential smoothing: landmark jitter is a pixel or two every frame,
        and unsmoothed it makes a straight line look like a caterpillar."""
        alpha = float(self.tuning["smoothing"])
        p = np.asarray(point, dtype=np.float64)
        if self.smoothed is None:
            self.smoothed = p
        else:
            self.smoothed = alpha * self.smoothed + (1.0 - alpha) * p
        return self.smoothed

    def commit_stroke(self) -> None:
        """End the live stroke, optionally snapping it to a clean shape."""
        points = self.buffer.points
        self.buffer.cancel()
        if points is None:
            return
        if len(points) < 2:
            # One point is a tap. For the pen that is nothing; for the eraser
            # it is a deliberate dab, and dropping it would make the erasing
            # the user watched happen reappear at the next re-render.
            if self.pen_kind != "erase":
                return
            points = np.vstack([points, points])

        kind, width = self.pen_kind, self.pen_width
        stroke = Stroke(points=points, color=self.pen_color, width=width,
                        kind=kind)

        # Shape auto-correction applies to ink only. Snapping an erase path to a
        # clean circle would rub out a region the user never swept.
        if not self.shape_fix or kind == "erase":
            self.board.add(stroke)
            return

        # The raw stroke has already been painted segment-by-segment while the
        # user drew it, so it is added first and then *replaced* by the fitted
        # shape. That keeps the page history one-stroke-per-mark, so a single
        # undo removes the whole shape rather than peeling off a correction.
        self.board.add(stroke)
        try:
            shape = shape_rec.classify(points)
        except Exception as exc:                        # pragma: no cover
            self.toast.show(f"shape recognition failed: {exc}", "warn")
            return

        if shape.known and shape.confidence >= float(
            self.tuning["shape_min_confidence"]
        ):
            self.board.page.replace_last(
                Stroke(points=shape.outline, color=self.pen_color,
                       width=width, kind="ink", closed=shape.closed,
                       label=shape.label, confidence=shape.confidence)
            )
            self.toast.show(f"{shape.label}  ({shape.confidence:.0%})", "good")

    def reload_rules(self) -> None:
        self.rules = RuleSet.load(RULES_PATH)
        self.tuning = {**DEFAULTS, "shape_fix": self.shape_fix,
                       "shape_min_confidence": 0.45, **self.rules.tuning}
        self.engine.set_rules(self.rules)
        self.tracker.extension_ratio = self.tuning["extension_ratio"]
        self.tracker.thumb_ratio = self.tuning["thumb_ratio"]
        self.toast.show(f"reloaded {len(self.rules)} gesture rules", "good")

    def apply_selection(self, target) -> None:
        kind, key = target
        if kind == "color":
            self.color_name, self.color = key, PALETTE_BY_NAME[key]
            self.eraser = False
            self.toast.show(f"colour: {key.lower()}")
        elif kind == "tool":
            self.eraser = True
            self.toast.show("eraser")
        elif kind == "brush":
            self.brush_index = BRUSH_SIZES.index(key)
            self.eraser = False
            self.toast.show(f"brush {key}px")

    # -- one-shot actions --------------------------------------------------

    def fire(self, action: str) -> None:
        board = self.board
        if action == "undo":
            removed = board.undo()
            self.toast.show("undo" if removed else "nothing to undo",
                            "good" if removed else "warn")
        elif action == "clear":
            count = board.clear()
            self.toast.show(f"page cleared ({count} strokes)", "good")
        elif action == "save":
            try:
                path = save_page(board.page, OUTPUT_DIR, index=board.index)
                self.toast.show(f"saved {path.name}", "good")
            except Exception as exc:
                self.toast.show(f"save failed: {exc}", "error")
        elif action == "export_pdf":
            try:
                path = export_pdf(board, OUTPUT_DIR)
                self.toast.show(f"exported {path.name}", "good")
            except ValueError as exc:
                self.toast.show(str(exc), "warn")
            except Exception as exc:
                self.toast.show(f"export failed: {exc}", "error")
        elif action == "new_page":
            self.toast.show(f"new page {board.new_page() + 1}/{board.count}",
                            "good")
        elif action == "next_page":
            self.toast.show(f"page {board.next_page() + 1}/{board.count}")
        elif action == "prev_page":
            self.toast.show(f"page {board.prev_page() + 1}/{board.count}")

    # -- the loop ----------------------------------------------------------

    def run(self) -> int:
        camera = open_camera(self.args.camera, self.args.width, self.args.height)
        if camera is None:
            return 2

        print(f"[rules] {len(self.rules)} gesture rules loaded from "
              f"{RULES_PATH.name}")
        print("[keys]  H help  R reload  A shape-fix  N page  U undo  "
              "C clear  S save  P pdf  Q quit")

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("ERROR: lost the camera feed.", file=sys.stderr)
                    break

                # Mirror, so moving your hand right moves the cursor right.
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                if self.board is None:
                    self.board = Board((height, width))
                else:
                    self.board.resize((height, width))

                reading = self.tracker.read(frame)
                now = time.time()
                state = self.engine.update(
                    reading.pattern if reading else None, now
                )

                # A pending stroke must be committed BEFORE any one-shot
                # action runs. Lifting the pen *into* an undo gesture would
                # otherwise fire undo against the previous mark and only then
                # commit the new one -- deleting the wrong stroke.
                if self.buffer.active and state.action not in ("draw", "erase"):
                    self.commit_stroke()

                if state.fired:
                    self.fire(state.fired)

                point = None
                if reading is not None:
                    self.tracker.draw_skeleton(frame, reading)
                    action = state.action

                    # The erase gesture aims with the palm centre, not the
                    # index tip: with an open hand the index tip sits far from
                    # where the user thinks they are pointing.
                    erasing = (action == "erase") or (
                        action == "draw" and self.eraser)
                    raw_point = (reading.palm_center if action == "erase"
                                 else reading.index_tip)

                    # Every stroke starts at the true fingertip. Carrying the
                    # smoother's state across a pen-up makes the next stroke
                    # open with a sweep from wherever the hand was last seen --
                    # a hook the user never drew, which also stops the shape
                    # recognizer from ever seeing a clean straight line.
                    if action in ("draw", "erase") and not self.buffer.active:
                        self.smoothed = None
                    point = self.smooth(raw_point)

                    # Draw and erase are the same pen-down mechanism. Treating
                    # erase as a per-frame dab instead would add ~30 strokes a
                    # second to the history and make undo useless for it.
                    if action in ("draw", "erase") and point[1] > TOOLBAR_HEIGHT:
                        if not self.buffer.active:
                            self.pen_kind = "erase" if erasing else "ink"
                            self.pen_color = self.color
                            if action == "erase":
                                self.pen_width = max(
                                    24, int(reading.palm_span * 1.1))
                            elif self.eraser:
                                self.pen_width = ERASER_WIDTHS[self.eraser_index]
                            else:
                                self.pen_width = self.brush
                        head = self.buffer.head
                        added = self.buffer.extend(point)
                        tip = self.buffer.head
                        if self.pen_kind == "erase":
                            # An eraser must work on CONTACT, not only while
                            # moving. The min-step gate that stops a resting
                            # pen from piling up duplicate points would
                            # otherwise mean a palm held over a mark rubs out
                            # nothing at all, which reads as "the eraser is
                            # broken".
                            self.board.page.paint_segment(
                                head if head is not None else tip, tip,
                                self.pen_color, self.pen_width, "erase",
                            )
                        elif added and head is not None:
                            self.board.page.paint_segment(
                                head, tip, self.pen_color,
                                self.pen_width, self.pen_kind,
                            )
                    elif self.buffer.active:
                        # Still drawing, but the finger wandered up into the
                        # toolbar: end the stroke there rather than teleporting
                        # a straight line across the page when it comes back.
                        self.commit_stroke()

                    if action == "select":
                        target = self.toolbar.dwell_select(point, now)
                        if target:
                            self.apply_selection(target)
                    else:
                        self.toolbar.reset()
                else:
                    # Hand lost: the stroke was already committed above.
                    self.smoothed = None
                    self.toolbar.reset()

                # --- compose the frame ---------------------------------
                ink, mask = self.board.layers()
                composite(frame, ink, mask)

                self.toolbar.draw(
                    frame, color_name=self.color_name, eraser=self.eraser,
                    brush=self.brush, page_index=self.board.index,
                    page_count=self.board.count, shape_fix=self.shape_fix,
                )

                if point is not None:
                    draw_cursor(
                        frame, point,
                        self.color, drawing=state.is_drawing,
                        eraser=(state.action == "erase" or self.eraser),
                        radius=(max(12, int(reading.palm_span * 0.55))
                                if state.action == "erase" else self.brush),
                    )
                    if state.hold_progress > 0:
                        draw_hold_ring(frame, point, state.hold_progress,
                                       state.label)

                self._last_time, dt = now, now - self._last_time
                self.fps.append(1.0 / max(dt, 1e-6))
                draw_hud(
                    frame,
                    pattern_text=(pattern_to_text(reading.pattern)
                                  if reading else "[-,-,-,-,-]"),
                    gesture_label=state.label,
                    color_name=self.color_name, brush=self.brush,
                    eraser=self.eraser,
                    strokes=len(self.board.page.strokes),
                    fps=sum(self.fps) / len(self.fps),
                    hand=reading.handedness if reading else "-",
                )
                if reading is not None:
                    draw_finger_bars(frame, reading.measures,
                                     self.tuning["thumb_ratio"],
                                     self.tuning["extension_ratio"])
                self.toast.draw(frame)
                if self.show_help:
                    draw_rules_overlay(frame, self.rules)

                cv2.imshow(WINDOW, frame)
                if self.handle_key(cv2.waitKey(1) & 0xFF):
                    break
        finally:
            camera.release()
            self.tracker.close()
            cv2.destroyAllWindows()
        return 0

    def handle_key(self, key: int) -> bool:
        """Returns True to quit. Keyboard mirrors the gestures, which is what
        makes the app demonstrable when the lighting is too poor to track."""
        if key == 255:
            return False
        if key in (ord("q"), ord("Q"), 27):
            return True
        if key in (ord("h"), ord("H")):
            self.show_help = not self.show_help
        elif key in (ord("r"), ord("R")):
            self.reload_rules()
        elif key in (ord("a"), ord("A")):
            self.shape_fix = not self.shape_fix
            self.toast.show(
                f"shape auto-correction {'on' if self.shape_fix else 'off'}")
        elif key in (ord("u"), ord("U")):
            self.fire("undo")
        elif key in (ord("c"), ord("C")):
            self.fire("clear")
        elif key in (ord("s"), ord("S")):
            self.fire("save")
        elif key in (ord("p"), ord("P")):
            self.fire("export_pdf")
        elif key in (ord("n"), ord("N")):
            self.fire("new_page")
        elif key == ord("]"):
            self.fire("next_page")
        elif key == ord("["):
            self.fire("prev_page")
        elif key in (ord("+"), ord("=")):
            self.brush_index = min(self.brush_index + 1, len(BRUSH_SIZES) - 1)
            self.toast.show(f"brush {self.brush}px")
        elif key in (ord("-"), ord("_")):
            self.brush_index = max(self.brush_index - 1, 0)
            self.toast.show(f"brush {self.brush}px")
        elif key in (ord("e"), ord("E")):
            self.eraser = not self.eraser
            self.toast.show("eraser" if self.eraser else "pen")
        return False


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Contactless Air-Canvas & Virtual Whiteboard "
                    "with custom gesture rules.")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model-complexity", type=int, choices=[0, 1],
                        default=1,
                        help="1 = accurate landmark model (default), "
                             "0 = lite/faster")
    parser.add_argument("--calibrate", action="store_true",
                        help="show live finger measurements for tuning")
    parser.add_argument("--list-rules", action="store_true",
                        help="print the loaded gesture table and exit")
    args = parser.parse_args(argv)

    if args.list_rules:
        rules = RuleSet.load(RULES_PATH)
        print(f"\n{len(rules)} gesture rules from {RULES_PATH}\n")
        print(f"  {'pattern':18s} {'action':12s} {'hold':>6s}  description")
        print("  " + "-" * 76)
        for rule in rules:
            hold = f"{rule.hold_seconds:g}s" if rule.hold_seconds else "-"
            print(f"  {rule.pattern_text:18s} {rule.action:12s} {hold:>6s}  "
                  f"{rule.description}")
        print("\n  pattern = [Thumb, Index, Middle, Ring, Little], 1 = up\n")
        return 0

    if args.calibrate:
        return run_calibration(args)

    return AirCanvasApp(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
