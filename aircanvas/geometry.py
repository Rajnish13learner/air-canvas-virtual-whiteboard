"""Pure-numpy 2-D geometry for the air-canvas recognizer.

This module deliberately imports *nothing* from OpenCV or MediaPipe. The whole
recognition pipeline therefore runs head-lessly -- `python evaluate.py` exercises
it with no camera and no GUI -- which is what makes the recognizer testable and
what lets the eval harness give an honest accuracy number.

Keep it that way: if you need something from cv2 in here, it probably belongs in
`shapes.py` instead.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "as_points",
    "path_length",
    "point_extent",
    "resample",
    "polygon_area",
    "closure_ratio",
    "max_perp_deviation",
    "segment_distances",
    "polyline_residual",
    "regular_polygon",
    "fit_regular_polygon",
    "smooth",
]


def as_points(stroke) -> np.ndarray:
    """Coerce anything array-like into a float (N, 2) array, and validate it."""
    pts = np.asarray(stroke, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"expected an (N, 2) point array, got shape {pts.shape}")
    return pts


def path_length(pts) -> float:
    """Total arc length of the polyline through `pts`."""
    pts = as_points(pts)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def smooth(pts, window: int = 5) -> np.ndarray:
    """Moving-average smoothing, endpoints preserved.

    Fingertip landmarks jitter by a pixel or two even when the hand is still;
    un-smoothed, that jitter is what makes a drawn line look like a caterpillar.
    """
    pts = as_points(pts)
    if window <= 1 or len(pts) < window:
        return pts
    kernel = np.ones(window) / window
    out = pts.copy()
    for axis in (0, 1):
        padded = np.pad(pts[:, axis], (window // 2, window // 2), mode="edge")
        out[:, axis] = np.convolve(padded, kernel, mode="valid")[: len(pts)]
    return out


def resample(pts, n: int = 64) -> np.ndarray:
    """Resample a polyline to exactly `n` points, evenly spaced by arc length.

    Every downstream feature (area, circularity, corner count) is only
    comparable between strokes if they all have the same point spacing. Without
    this, a slow deliberate square and a fast one would fingerprint differently.
    """
    pts = as_points(pts)
    if len(pts) == 0:
        return np.zeros((n, 2))
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)

    deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(deltas)])
    total = cumulative[-1]
    if total <= 0:
        return np.repeat(pts[:1], n, axis=0)

    targets = np.linspace(0.0, total, n)
    return np.stack(
        [np.interp(targets, cumulative, pts[:, i]) for i in (0, 1)], axis=1
    )


def polygon_area(pts) -> float:
    """Unsigned area enclosed by the closed polygon through `pts` (shoelace)."""
    pts = as_points(pts)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def point_extent(pts) -> float:
    """The greatest distance between any two points of the stroke.

    The size of the shape the hand actually described, as opposed to how far the
    fingertip travelled while describing it. Those two come apart badly under
    jitter -- see `closure_ratio`, where the difference is what makes a shaky
    straight line look like a loop -- and they also come apart for a small shape:
    a square 8px on a side has a 32px perimeter but is 11px across, so a
    perimeter test waves through a scribble nobody could recognise.

    Quadratic in the point count, so it is only cheap because callers pass an
    already-resampled stroke (a few hundred points). Do not call it on raw
    camera output.
    """
    pts = as_points(pts)
    if len(pts) < 2:
        return 0.0
    offsets = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt((offsets**2).sum(axis=2)).max())


def closure_ratio(pts) -> float:
    """How closed the stroke is, as a fraction in [0, 1]. Low means closed.

    ~0.0 means the stroke came back to where it started (a loop),
    ~1.0 means it never turned back (a straight line). This single number is
    what separates "closed shape" from "line" before anything else runs.

    Two measurements, and we take whichever says *less* closed:

    * the end-to-end gap over the path length -- the obvious one, but it divides
      by a quantity that fingertip jitter inflates. Noise wiggles every sample
      sideways without moving the endpoints, so a straight line's arc length
      grows without bound as the hand shakes while the gap across it stays put.
      Measured on the synthetic set at 9% jitter, a drawn line's path length goes
      from 268px to 3570px while its endpoints barely move: the ratio falls to
      0.04 and a straight line is confidently declared a closed loop. Rejecting a
      line is not a small error -- it sends the stroke into the shape fitters,
      which then have to fit a circle to a line.
    * the same gap over the stroke's *spatial extent* (the greatest distance
      between any two of its points). Jitter cannot inflate this, because it is
      bounded by the size of the shape the hand actually drew.

    A real loop scores low on both, and a real line scores high on both, so the
    two agree wherever the answer is clear. They differ exactly where the
    arc-length measure is being fooled, and there the larger value is the honest
    one: a stroke is only closed if its ends are near each other *and* it
    actually went somewhere.

    Precondition: `pts` is already resampled to a few hundred points (see
    `classify`). The extent is the exact maximum pairwise distance, which is
    quadratic -- fine at that size, not at raw camera rates.
    """
    pts = as_points(pts)
    length = path_length(pts)
    if length <= 0 or len(pts) < 2:
        return 1.0

    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    extent = point_extent(pts)
    if extent <= 0:
        return 1.0
    return max(gap / length, gap / extent)


def max_perp_deviation(pts) -> float:
    """Largest distance of any point from the chord joining the two endpoints.

    Near zero means the stroke is straight; large means it bulges (so it is not
    a line, however closed it looks).
    """
    pts = as_points(pts)
    if len(pts) < 2:
        return 0.0
    a, b = pts[0], pts[-1]
    span = b - a
    span_len = float(np.linalg.norm(span))
    if span_len <= 0:
        return float(np.linalg.norm(pts - a, axis=1).max())
    cross = np.abs((pts[:, 0] - a[0]) * span[1] - (pts[:, 1] - a[1]) * span[0])
    return float((cross / span_len).max())


def segment_distances(pts, a, b) -> np.ndarray:
    """Distance from every point in `pts` to the segment a->b."""
    pts = as_points(pts)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    span = b - a
    denom = float(np.dot(span, span))
    if denom <= 0:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ span) / denom, 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * span), axis=1)


def polyline_residual(pts, poly, closed: bool = False) -> np.ndarray:
    """Distance from every point in `pts` to the nearest edge of polyline `poly`.

    This is the recognizer's honesty check: it measures how far the user's real
    stroke strays from the clean shape we are about to draw instead of it.
    """
    pts = as_points(pts)
    poly = as_points(poly)
    if len(poly) < 2:
        return np.full(len(pts), np.inf)

    pairs = list(zip(poly[:-1], poly[1:]))
    if closed:
        pairs.append((poly[-1], poly[0]))
    stacked = np.stack([segment_distances(pts, a, b) for a, b in pairs])
    return stacked.min(axis=0)


def regular_polygon(center, radius: float, n: int, phase: float = 0.0) -> np.ndarray:
    """Vertices of a regular n-gon at `center`, first vertex at angle `phase`."""
    center = np.asarray(center, dtype=np.float64)
    angles = phase + np.arange(n) * (2.0 * np.pi / n)
    return center + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def fit_regular_polygon(pts, n: int) -> np.ndarray | None:
    """Best-fit *regular* n-gon to a stroke: centroid, mean radius, mean phase.

    Snapping a hand-drawn triangle to a true equilateral one is the difference
    between "the computer traced my wobble" and "the computer understood me".

    The phase is the circular mean of each vertex's angular offset from its
    nearest ideal vertex position -- i.e. we find the rotation that lines the
    ideal polygon up with what the user actually drew.
    """
    pts = as_points(pts)
    if len(pts) < 3 or n < 3:
        return None

    center = pts.mean(axis=0)
    offsets = pts - center
    radii = np.linalg.norm(offsets, axis=1)
    radius = float(radii.mean())
    if radius <= 0:
        return None

    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    step = 2.0 * np.pi / n
    # Residual of each point from the nearest ideal vertex, wrapped to [-pi/n, pi/n]
    residuals = np.mod(angles, step) - step / 2.0
    # Circular mean via the mean resultant vector, so wrap-around is harmless.
    mean_vector = np.arctan2(
        np.sin(residuals / step * 2 * np.pi).mean(),
        np.cos(residuals / step * 2 * np.pi).mean(),
    )
    phase = float(mean_vector * step / (2 * np.pi)) + step / 2.0
    return regular_polygon(center, radius, n, phase)
