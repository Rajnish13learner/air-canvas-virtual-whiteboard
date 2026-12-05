"""Turn a raw fingertip stroke into a clean, named shape.

    stroke -> smooth -> resample -> candidate fits -> pick lowest residual -> label

Two design choices here are the ones worth defending in an interview.

**Why no trained classifier.** A learned model would hand us a label and still
leave us needing to fit a *clean* square to a wobbly stroke afterwards -- two
systems that can disagree, and a wrong answer you cannot debug. Fitting a
parametric shape gives us the label *and* the geometry in the same step, so they
cannot contradict each other, every answer is explainable, and every wrong answer
points at which feature was off.

**Why candidates are chosen by residual, not by a threshold ladder.** The hard
case is a square drawn with rounded corners: corner-count says "six-ish
vertices", circularity says "nearly a circle", and a decision tree has to guess.
Instead we fit *every* plausible shape to the stroke and keep whichever the
stroke actually lies closest to. Square-vs-circle stops being a judgement call
and becomes a measurement. The gap between the best and second-best fit is then
a genuine confidence, not a made-up number.

Pure geometry lives in `geometry.py`; this module is the only place that touches
OpenCV, and only for its fitting primitives (minAreaRect / fitEllipse /
approxPolyDP).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import (
    as_points,
    closure_ratio,
    max_perp_deviation,
    path_length,
    point_extent,
    polygon_area,
    polyline_residual,
    resample,
    smooth,
)

__all__ = ["Shape", "classify", "SHAPE_LABELS", "TUNING", "FREEFORM"]

# ---------------------------------------------------------------- tunables --
# Every magic number in the recognizer, in one place. The eval harness
# (`python evaluate.py`) exists to justify these; if you change one, re-run it.

TUNING = {
    "resample_n": 160,         # points every stroke is normalised to
    "smooth_window": 3,        # moving-average width, in points after resampling
    "min_stroke_px": 30.0,      # cheap early-out on the raw stroke, by arc length
    "min_extent_px": 30.0,      # smallest shape worth recognising, across
    "closure_threshold": 0.72,  # below this gap/length, the stroke counts as closed
    "line_deviation": 0.06,    # max bulge of a straight line, relative to its extent
    "approx_eps": 0.03,        # approxPolyDP epsilon, as a fraction of path length
    "residual_scale": 0.055,   # normalised residual that costs ~37% of fit quality
    "min_confidence": 0.30,    # below this we admit we do not know
}

# Label families. CIRCLE covers ellipses, RECT covers squares -- the specific
# label is chosen after the fit, from aspect ratio.
LINE = "line"
CIRCLE = "circle"
ELLIPSE = "ellipse"
RECT = "rectangle"
SQUARE = "square"
TRIANGLE = "triangle"
PENTAGON = "pentagon"
HEXAGON = "hexagon"
UNKNOWN = "unknown"

SHAPE_LABELS = (LINE, CIRCLE, ELLIPSE, SQUARE, RECT, TRIANGLE, PENTAGON, HEXAGON)

# Not a recognised primitive: the stroke is something the recognizer has no
# generator for -- a stick figure, a signature, a scribble. It is kept verbatim
# rather than dropped, because "I drew a person and it vanished" is a bug from
# the user's side even when the recognizer is working correctly.
FREEFORM = "freeform"


@dataclass
class Shape:
    """A recognised shape: its name, how sure we are, and the clean outline."""

    label: str
    confidence: float
    outline: np.ndarray            # (N, 2) float64 -- what actually gets drawn
    closed: bool
    residual: float = float("nan")  # mean distance from the raw stroke, in px
    features: dict = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.label != UNKNOWN


# ------------------------------------------------------------------ fitters --
# Each fitter takes the normalised stroke and returns a clean outline, or None
# if the shape cannot sensibly be fitted to it. `closed` tells the residual
# check whether to join the last vertex back to the first.


def _fit_line(pts):
    return np.stack([pts[0], pts[-1]])


def _fit_circle(pts):
    """Least-squares (Kasa) circle fit.

    The obvious approach -- centre on the stroke's centroid, average the radii --
    is biased whenever the stroke is not a *complete* loop, because the centroid
    of an arc is not the centre of its circle. Nobody closes a loop exactly, and
    the generator drops the last 5% of every closed path, which puts the centroid
    of a 342-degree arc about 4px off centre. That is the same size as the
    residuals we are comparing shapes by, so the bias alone could decide a
    classification. Solving for the centre directly removes it.

    Each point gives x^2 + y^2 = 2*cx*x + 2*cy*y + c, which is linear in
    (cx, cy, c). Solve that by least squares, then recover the radius.
    """
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    design = np.stack([2.0 * x, 2.0 * y, np.ones_like(x)], axis=1)
    try:
        solution, *_ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, constant = (float(value) for value in solution)
    squared_radius = constant + cx * cx + cy * cy
    if not np.isfinite(squared_radius) or squared_radius <= 1.0:
        return None
    radius = float(np.sqrt(squared_radius))
    angles = np.linspace(0.0, 2.0 * np.pi, 72)
    return np.asarray([cx, cy]) + radius * np.stack(
        [np.cos(angles), np.sin(angles)], axis=1
    )


def _ellipse_fit(pts):
    """Best-fit ellipse as (outline, (major, minor)), or (None, None).

    Returns the axes alongside the outline because the label step needs them:
    whether this is a circle or an oval is decided from the ellipse the fit
    itself found, not from the stroke's bounding box.
    """
    if len(pts) < 5:
        return None, None
    try:
        (cx, cy), (major, minor), angle_deg = cv2.fitEllipse(
            pts.astype(np.float32).reshape(-1, 1, 2)
        )
    except cv2.error:
        return None, None
    if major <= 1.0 or minor <= 1.0:
        return None, None

    angle = np.deg2rad(angle_deg)
    t = np.linspace(0.0, 2.0 * np.pi, 72)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    half_major, half_minor = major / 2.0, minor / 2.0
    outline = np.stack(
        [
            cx + half_major * np.cos(t) * cos_a - half_minor * np.sin(t) * sin_a,
            cy + half_major * np.cos(t) * sin_a + half_minor * np.sin(t) * cos_a,
        ],
        axis=1,
    )
    return outline, (float(max(major, minor)), float(min(major, minor)))


def _fit_ellipse(pts):
    return _ellipse_fit(pts)[0]


def _fit_rect(pts, force_square: bool = False):
    """Fit a rotated rectangle via minAreaRect -- preserves the user's rotation.

    Axis-aligning the box instead would make every square the user draws snap
    upright, which fights them the moment they deliberately draw one tilted.
    """
    rect = cv2.minAreaRect(pts.astype(np.float32).reshape(-1, 1, 2))
    (cx, cy), (w, h), angle = rect
    if w <= 1.0 or h <= 1.0:
        return None
    if force_square:
        side = (w + h) / 2.0
        w = h = side
    return cv2.boxPoints(((cx, cy), (w, h), angle)).astype(np.float64)


def _fit_polygon(pts, sides: int):
    """Snap to the corners approxPolyDP finds, keeping the user's proportions.

    We do *not* regularise to an equilateral n-gon: that would turn a
    deliberately drawn right triangle into an equilateral one. Preserving the
    drawn shape and only removing the wobble is the whole promise of the app.

    **Rounded corners are the complication.** A fingertip has no sharp edge, so
    a hand-drawn square routinely comes back from approxPolyDP with five or six
    vertices -- the two corners either side of the rounding each get their own
    vertex. Requiring an exact count therefore threw those strokes away, which
    is what capped accuracy even on clean input.

    Instead, when there are too many vertices we drop the *least significant*
    one until the count matches, using Visvalingam-Whyatt: repeatedly remove the
    vertex forming the smallest triangle with its two neighbours. Removing a
    spurious corner costs almost no area, so it goes first; a real corner of a
    real shape costs a lot, so it survives. That is the same "measure it, do not
    guess with a threshold" principle the candidate selection uses.
    """
    epsilon = TUNING["approx_eps"] * path_length(pts)
    approx = cv2.approxPolyDP(
        pts.astype(np.float32).reshape(-1, 1, 2), epsilon, True
    ).reshape(-1, 2)

    if len(approx) < sides:
        return None  # cannot invent corners the stroke does not have

    vertices = [vertex.astype(np.float64) for vertex in approx]
    while len(vertices) > sides:
        count = len(vertices)
        areas = []
        for i in range(count):
            previous = vertices[i - 1]
            current = vertices[i]
            following = vertices[(i + 1) % count]
            areas.append(
                abs(
                    (current[0] - previous[0]) * (following[1] - previous[1])
                    - (following[0] - previous[0]) * (current[1] - previous[1])
                )
                / 2.0
            )
        vertices.pop(int(np.argmin(areas)))

    return np.asarray(vertices, dtype=np.float64)


# ---------------------------------------------------------------- machinery --


def _normalised_residual(pts, outline, closed: bool, scale: float) -> float:
    """Mean distance from the raw stroke to the fitted outline, in shape units."""
    if outline is None or len(outline) < 2 or scale <= 0:
        return float("inf")
    distances = polyline_residual(pts, outline, closed=closed)
    finite = distances[np.isfinite(distances)]
    if finite.size == 0:
        return float("inf")
    return float(finite.mean() / scale)


def _radial_aspect(pts) -> float:
    """Ratio of the furthest to the nearest distance from the centroid.

    This is the **rotation-invariant** way to ask "is this round or oval?".

    The obvious approach -- compare the bounding box's width to its height -- is
    wrong, because the box is axis-aligned while the shape is not. An ellipse
    tilted to 45 degrees has a square bounding box, so an aspect test on the box
    reports a perfect ratio of 1.0 and every rotated ellipse gets labelled a
    circle. Distance from the centre does not care which way the shape is
    pointing: a circle gives ~1.0 whatever you do to it, and an oval of 2:1
    gives ~2.0 at any angle.

    Kept as the fallback for when the ellipse fit fails; the primary test uses
    the fitted ellipse's own axes, which are not thrown off by the centroid
    shift a nearly-closed loop causes.
    """
    centroid = pts.mean(axis=0)
    radii = np.linalg.norm(pts - centroid, axis=1)
    smallest = float(radii.min())
    if smallest <= 0:
        return 1.0
    return float(radii.max() / smallest)


def classify(stroke, tuning: dict | None = None) -> Shape:
    """Recognise a single stroke and return its clean outline."""
    t = {**TUNING, **(tuning or {})}
    raw = as_points(stroke)

    features: dict = {"points": int(len(raw))}
    empty = Shape(UNKNOWN, 0.0, raw, closed=False, features=features)
    if len(raw) < 8:
        return empty

    # Resample to a uniform arc-length grid *before* smoothing, not after.
    # A moving average over N captured samples covers a spatial width that
    # depends on the capture rate: five points is 4% of a 128-point stroke but
    # only 2% of a 240-point one, so the same code filters twice as hard from a
    # faster camera. Normalising first makes the window a fixed fraction of the
    # stroke, so the recognizer behaves the same whatever the frame rate.
    #
    # Deliberately a *plain* moving average, corners included. An
    # edge-preserving smoother that keeps sharp turns was tried and measured
    # (`smooth_corners`, since removed): it wins on clean input overall but is
    # worse on the hardest class, hexagons, 0.57 against 0.90. The reason is
    # that the fitters downstream are the opposite way round from intuition.
    # `approxPolyDP` turns a smoothly-rounded corner into one clean vertex, but
    # a faintly kinked one into two or three, and the Visvalingam merge in
    # `_fit_polygon` then has to guess which to drop. A uniform filter removes
    # exactly the kinks that confuse it. Softening the corners is not a cost we
    # are paying here; it is doing useful work.
    pts = smooth(resample(raw, t["resample_n"]), t["smooth_window"])
    length = path_length(pts)
    features["length"] = round(length, 1)

    # Reject accidental taps by *size*, not by how far the finger travelled.
    # Path length is the tempting measure because it is linear-time, but it
    # counts the perimeter: a square 8px on a side has a 32px perimeter and
    # sails past a 30px gate while being far too small to recognise, and it is
    # also inflated by exactly the jitter we are trying to see through. The
    # extent is the size of the shape the hand described, which is what
    # "too small to recognise" actually means. `main.py` still uses the cheap
    # arc-length test as a pre-filter on the raw stroke, where a quadratic
    # measure would be too slow; this is the authoritative one.
    extent = point_extent(pts)
    features["extent"] = round(extent, 1)
    if extent < t["min_extent_px"]:
        return empty

    closed_ratio = closure_ratio(pts)
    closed = closed_ratio < t["closure_threshold"]
    features["closure"] = round(closed_ratio, 3)
    features["closed"] = closed

    if not closed:
        # How far the stroke bulges away from the straight chord across it, as a
        # fraction of the stroke's own extent. Not of its path length -- that is
        # the third place in this file where path length is the tempting
        # denominator and the wrong one. A random-walk scribble is 611px of
        # path that only reaches 182px across, so its 32px bulge is 5% of the
        # path and looks straight, while being 18% of everything it spans. The
        # chord is what "straight" is relative to, so the extent is the scale
        # that makes the question well posed.
        deviation = max_perp_deviation(pts) / extent
        features["line_deviation"] = round(deviation, 3)
        if deviation >= t["line_deviation"]:
            # An open squiggle. We have no shape to offer, so we hand back the
            # stroke untouched rather than inventing a shape the user did not draw.
            return Shape(UNKNOWN, 0.0, pts, closed=False, features=features)
        outline = _fit_line(pts)
        return Shape(LINE, 0.95, outline, closed=False, residual=0.0, features=features)

    # --- closed stroke: fit every candidate and keep the closest one --------
    area = polygon_area(pts)
    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    perimeter = length + gap
    circularity = (4.0 * np.pi * area / (perimeter**2)) if perimeter > 0 else 0.0
    features["circularity"] = round(circularity, 3)
    features["aspect"] = round(_radial_aspect(pts), 3)

    scale = float(np.sqrt(area)) if area > 0 else length
    if scale <= 0:
        return empty

    candidates = {
        CIRCLE: _fit_circle(pts),
        ELLIPSE: _fit_ellipse(pts),
        RECT: _fit_rect(pts),
        TRIANGLE: _fit_polygon(pts, 3),
        PENTAGON: _fit_polygon(pts, 5),
        HEXAGON: _fit_polygon(pts, 6),
    }

    scored = []
    for family, outline in candidates.items():
        residual = _normalised_residual(pts, outline, closed=True, scale=scale)
        if np.isfinite(residual):
            scored.append((residual, family, outline))
    if not scored:
        return Shape(UNKNOWN, 0.0, pts, closed=True, features=features)

    scored.sort(key=lambda item: item[0])
    best_residual, family, outline = scored[0]

    # Confidence = how well the winner fits, tempered by how far clear it is of
    # the runner-up. A stroke that fits a circle and a hexagon equally well is
    # genuinely ambiguous, and the score should say so.
    fit_quality = float(np.exp(-best_residual / t["residual_scale"]))
    runner_up = scored[1][0] if len(scored) > 1 and np.isfinite(scored[1][0]) else None
    if runner_up and runner_up > 0:
        margin = float(np.clip((runner_up - best_residual) / runner_up, 0.0, 1.0))
    else:
        margin = 1.0
    confidence = float(np.clip(fit_quality * (0.6 + 0.4 * margin), 0.0, 1.0))

    features["fit_quality"] = round(fit_quality, 3)
    features["margin"] = round(margin, 3)
    features["runner_up"] = scored[1][1] if len(scored) > 1 else None
    features["residual_px"] = round(best_residual * scale, 2)

    if confidence < t["min_confidence"]:
        return Shape(UNKNOWN, confidence, pts, closed=True, features=features)

    # --- refine the family into a specific label ----------------------------
    label = family
    if family in (CIRCLE, ELLIPSE):
        # A near-perfect circle and a slightly-squashed one are the same fit;
        # only the ratio of the axes separates them. We take that ratio from the
        # ellipse the fit already found rather than from the stroke's bounding
        # box -- a box is axis-aligned while the shape is not, so a 45-degree
        # oval has a perfectly square box and would be called a circle.
        _outline, axes = _ellipse_fit(pts)
        ratio = axes[0] / axes[1] if axes else _radial_aspect(pts)
        features["round_ratio"] = round(ratio, 3)
        label = CIRCLE if ratio < 1.25 else ELLIPSE
    elif family == RECT:
        # Square vs rectangle is likewise an aspect question, so answer it by
        # re-fitting with the sides forced equal and seeing if it still fits.
        square_outline = _fit_rect(pts, force_square=True)
        square_residual = _normalised_residual(
            pts, square_outline, closed=True, scale=scale
        )
        if np.isfinite(square_residual) and square_residual <= best_residual * 1.35:
            label = SQUARE
            outline = square_outline

    return Shape(
        label,
        confidence,
        outline,
        closed=True,
        residual=best_residual * scale,
        features=features,
    )
