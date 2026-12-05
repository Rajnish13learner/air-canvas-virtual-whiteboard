"""Perception layer: webcam frame -> 21 hand landmarks -> a five-finger pattern.

The whole point of this module is to turn a hand into ONE small, comparable
token: a five-element pattern ``[thumb, index, middle, ring, little]`` of 0/1,
exactly as described in the project synopsis. Everything downstream
(:mod:`aircanvas.gestures`) only ever sees that pattern, never a landmark, which
is what makes the gesture rules user-editable and unit-testable with no camera.

Two design decisions are worth defending in a viva.

**Why finger extension is measured from the wrist, not by comparing y values.**
The tempting test is ``tip.y < pip.y`` -- "the tip is higher up the image than
the knuckle, so the finger is up". It is what most air-canvas tutorials use and
it breaks the moment the hand tilts. Rotate the hand 90 degrees to point
sideways and every finger reads as DOWN even though the hand has not changed
shape at all. Distance from the wrist does not care which way the hand points:
an extended finger puts its tip further from the wrist than its middle joint,
whatever the hand's orientation. That makes the pattern stable when the user
drifts, which they constantly do while drawing.

**Why the thumb gets a different test entirely.** The thumb does not curl in the
plane the other four do -- it folds sideways across the palm, so a wrist-distance
test on it is near-useless (a tucked thumb tip can still sit further from the
wrist than its own joint). Instead the thumb is measured across the palm: an
extended thumb sticks out past the index knuckle, away from the little finger,
so its tip is further from the little-finger knuckle than the knuckle span
itself. A tucked thumb lands *between* the knuckles, so it scores under that
span. The comparison is a ratio of two distances measured on the same hand, so
it is free of both scale and rotation.

The project synopsis notes that thumb gestures are the least reliable, and that
remains true -- it is a real limitation of landmark-based tracking, not a bug to
be hidden. What this module does is make the threshold a *tunable number*
(``thumb_ratio``) rather than a hidden constant, and ship a calibration mode
(``python main.py --calibrate``) that shows the live measurement so a user can
set it for their own hand. See ``docs/REPORT-NOTES.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = [
    "HandTracker",
    "HandReading",
    "finger_pattern",
    "pattern_to_text",
    "FINGER_NAMES",
    "DEFAULTS",
]

# ---------------------------------------------------------------------------
# MediaPipe hand-landmark indices (the standard 21-point topology).
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Little")

# (tip, proximal joint) for the four fingers that curl in-plane.
_CURLING_FINGERS = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)

# Palm landmarks: wrist plus the four knuckles. Their mean is a stable palm
# centre no matter what the fingers are doing -- used by the eraser, because in
# an open-palm gesture the index tip is nowhere near where the user is aiming.
PALM_LANDMARKS = (WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP)

DEFAULTS = {
    # A finger counts as extended when its tip is this many times further from
    # the wrist than its middle joint. Above 1.0 rather than at 1.0 because a
    # curled finger's tip can sit marginally further out than its joint, and
    # that noise would start strokes the user never meant to draw.
    "extension_ratio": 1.12,
    # Thumb tip distance from the little-finger knuckle, as a multiple of the
    # index-to-little knuckle span. Tunable because thumb geometry varies a lot
    # between hands; run --calibrate to find your own value.
    "thumb_ratio": 1.05,
    # Exponential smoothing factor for the drawing point. Higher = steadier but
    # laggier. 0.68 keeps lines clean without the cursor feeling detached.
    "smoothing": 0.68,
}


@dataclass
class HandReading:
    """One frame of hand state, in **pixel** coordinates."""

    landmarks: np.ndarray            # (21, 2) float64, pixels
    pattern: tuple[int, int, int, int, int]
    handedness: str = "?"
    raw: object | None = field(default=None, repr=False)   # MediaPipe protobuf
    measures: dict = field(default_factory=dict)           # for --calibrate

    @property
    def index_tip(self) -> np.ndarray:
        """The pen tip: the index fingertip."""
        return self.landmarks[INDEX_TIP]

    @property
    def palm_center(self) -> np.ndarray:
        return self.landmarks[list(PALM_LANDMARKS)].mean(axis=0)

    @property
    def palm_span(self) -> float:
        """Wrist-to-middle-knuckle distance: the hand's own scale, in pixels.

        Used to size the eraser so it covers the same amount of *hand* whether
        the user is close to the camera or far from it.
        """
        return float(np.linalg.norm(self.landmarks[MIDDLE_MCP] - self.landmarks[WRIST]))


def _extended(points: np.ndarray, tip: int, joint: int, ratio: float) -> bool:
    wrist = points[WRIST]
    tip_d = float(np.linalg.norm(points[tip] - wrist))
    joint_d = float(np.linalg.norm(points[joint] - wrist))
    if joint_d <= 1e-6:
        return False
    return tip_d > ratio * joint_d


def _thumb_extended(points: np.ndarray, ratio: float) -> tuple[bool, float]:
    """Is the thumb out? Returns (verdict, the measured ratio) for calibration."""
    knuckle_span = float(np.linalg.norm(points[INDEX_MCP] - points[PINKY_MCP]))
    if knuckle_span <= 1e-6:
        return False, 0.0
    tip_to_pinky = float(np.linalg.norm(points[THUMB_TIP] - points[PINKY_MCP]))
    measured = tip_to_pinky / knuckle_span
    return measured > ratio, measured


def finger_pattern(
    landmarks,
    extension_ratio: float = DEFAULTS["extension_ratio"],
    thumb_ratio: float = DEFAULTS["thumb_ratio"],
    with_measures: bool = False,
):
    """Map 21 landmark positions to ``[thumb, index, middle, ring, little]``.

    A pure function over an array of pixel coordinates: no camera, no MediaPipe,
    no OpenCV. That is what lets ``tests/test_gestures.py`` check the gesture
    layer from hand-written numbers.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (21, 2):
        raise ValueError(f"expected (21, 2) landmarks, got {points.shape}")

    thumb_up, thumb_measure = _thumb_extended(points, thumb_ratio)
    bits = [int(thumb_up)]
    measures = {"thumb_ratio": round(thumb_measure, 3)}

    wrist = points[WRIST]
    for name, (tip, joint) in zip(FINGER_NAMES[1:], _CURLING_FINGERS):
        joint_d = float(np.linalg.norm(points[joint] - wrist))
        tip_d = float(np.linalg.norm(points[tip] - wrist))
        bits.append(int(tip_d > extension_ratio * joint_d))
        measures[name.lower()] = round(tip_d / joint_d, 3) if joint_d > 1e-6 else 0.0

    pattern = tuple(bits)
    return (pattern, measures) if with_measures else pattern


def pattern_to_text(pattern) -> str:
    """``(0,1,0,0,0)`` -> ``"[0,1,0,0,0]"`` -- the synopsis's notation."""
    return "[" + ",".join(str(int(b)) for b in pattern) + "]"


class HandTracker:
    """Thin wrapper over MediaPipe's legacy hand-landmark solution."""

    def __init__(
        self,
        max_hands: int = 1,
        model_complexity: int = 0,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.60,
        extension_ratio: float = DEFAULTS["extension_ratio"],
        thumb_ratio: float = DEFAULTS["thumb_ratio"],
    ):
        try:
            import mediapipe as mp
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError(
                "mediapipe is not installed.  Run:\n"
                "    pip install -r requirements.txt"
            ) from exc

        if not hasattr(mp, "solutions"):
            # MediaPipe deleted the legacy `solutions` API in the 1.x line AND
            # from 0.10.30 onwards, so a plain `pip install mediapipe` lands
            # here with a confusing AttributeError. The pins in
            # requirements.txt are what keep this project on an API that exists.
            raise RuntimeError(
                f"mediapipe {mp.__version__} has no legacy `solutions` API.\n"
                "This project needs mediapipe 0.10.14-0.10.29. Run:\n"
                "    pip install -r requirements.txt"
            )

        self._mp = mp
        self.extension_ratio = float(extension_ratio)
        self.thumb_ratio = float(thumb_ratio)
        # model_complexity=0 is the lite model: much faster on CPU and plenty
        # accurate for a fingertip whose path we smooth anyway.
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def read(self, frame_bgr: np.ndarray) -> HandReading | None:
        """Process one BGR frame; ``None`` when no hand is visible."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False      # lets MediaPipe skip a defensive copy
        result = self._hands.process(rgb)

        if not result.multi_hand_landmarks:
            return None

        hand = result.multi_hand_landmarks[0]
        # Pixel coordinates, not MediaPipe's normalised 0..1: the gesture tests
        # compare distances, and normalised axes stretch them by the frame's
        # aspect ratio, making a finger "longer" held vertically than sideways.
        points = np.array(
            [[lm.x * width, lm.y * height] for lm in hand.landmark], dtype=np.float64
        )
        pattern, measures = finger_pattern(
            points,
            extension_ratio=self.extension_ratio,
            thumb_ratio=self.thumb_ratio,
            with_measures=True,
        )
        handedness = "?"
        if result.multi_handedness:
            handedness = result.multi_handedness[0].classification[0].label

        return HandReading(
            landmarks=points,
            pattern=pattern,
            handedness=handedness,
            raw=hand,
            measures=measures,
        )

    def draw_skeleton(self, frame_bgr: np.ndarray, reading: HandReading) -> None:
        """Draw the tracked joints in place, deliberately faint -- the user's
        drawing should be the brightest thing on screen, not the hand mesh."""
        if reading.raw is None:
            return
        mp = self._mp
        mp.solutions.drawing_utils.draw_landmarks(
            frame_bgr,
            reading.raw,
            mp.solutions.hands.HAND_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(
                color=(120, 200, 255), thickness=1, circle_radius=2
            ),
            mp.solutions.drawing_utils.DrawingSpec(color=(90, 90, 100), thickness=1),
        )

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
