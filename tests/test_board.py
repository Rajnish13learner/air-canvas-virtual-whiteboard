"""Tests for the board: strokes, undo, erasing, pages, and shape correction.

Headless: a page is just a numpy buffer, so every one of these runs without a
camera or a window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aircanvas import shapes as shape_rec           # noqa: E402
from aircanvas.canvas import Board, Page, Stroke     # noqa: E402
from aircanvas.export import export_pdf, save_page   # noqa: E402
from aircanvas.stroke import StrokeBuffer            # noqa: E402

SIZE = (480, 640)


def line(y=200, x0=100, x1=400, n=40) -> np.ndarray:
    return np.stack([np.linspace(x0, x1, n), np.full(n, float(y))], axis=1)


def circle(cx=320, cy=240, r=90, n=120, close=0.97) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi * close, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def square(cx=320, cy=240, s=140, n=160) -> np.ndarray:
    half = s / 2
    corners = np.array([[cx - half, cy - half], [cx + half, cy - half],
                        [cx + half, cy + half], [cx - half, cy + half],
                        [cx - half, cy - half]])
    out = []
    per = n // 4
    for a, b in zip(corners[:-1], corners[1:]):
        out.append(np.linspace(a, b, per, endpoint=False))
    return np.concatenate(out)


def triangle(cx=320, cy=260, r=110, n=150) -> np.ndarray:
    angles = np.array([-np.pi / 2, -np.pi / 2 + 2 * np.pi / 3,
                       -np.pi / 2 + 4 * np.pi / 3, -np.pi / 2])
    corners = np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], axis=1)
    out = []
    per = n // 3
    for a, b in zip(corners[:-1], corners[1:]):
        out.append(np.linspace(a, b, per, endpoint=False))
    return np.concatenate(out)


class TestPage:
    def test_new_page_is_empty(self):
        page = Page(SIZE)
        assert page.is_empty
        _ink, mask = page.layers()
        assert mask.sum() == 0

    def test_a_stroke_leaves_ink(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        _ink, mask = page.layers()
        assert mask.sum() > 0

    def test_undo_removes_the_ink_too(self):
        """The point of vector strokes: undo must clear pixels, not just history."""
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        before = page.layers()[1].sum()
        assert before > 0
        page.undo()
        assert page.is_empty
        assert page.layers()[1].sum() == 0

    def test_undo_on_empty_page_is_safe(self):
        assert Page(SIZE).undo() is None

    def test_undo_removes_only_the_last_stroke(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(y=150), color=(255, 0, 0), width=8))
        page.add(Stroke(points=line(y=300), color=(0, 255, 0), width=8))
        page.undo()
        assert len(page.strokes) == 1
        assert page.layers()[1].sum() > 0        # the first stroke survives

    def test_clear_reports_how_much_it_destroyed(self):
        page = Page(SIZE)
        for y in (120, 200, 280):
            page.add(Stroke(points=line(y=y), color=(255, 0, 0), width=6))
        assert page.clear() == 3
        assert page.is_empty
        assert page.layers()[1].sum() == 0

    def test_erase_stroke_removes_existing_ink(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(y=200), color=(255, 255, 255), width=10))
        inked = page.layers()[1].sum()
        page.add(Stroke(points=line(y=200), kind="erase", width=60))
        assert page.layers()[1].sum() < inked

    def test_a_stationary_erase_dab_removes_ink(self):
        """A palm held still must rub out, not just a palm swept across.

        The eraser is driven by the same stroke buffer as the pen, and that
        buffer ignores movement below a few pixels so a resting pen does not
        pile up duplicate points. Applied to the eraser that rule meant a palm
        held over a mark erased nothing, and a one-point stroke was discarded
        entirely -- so whatever the user watched disappear came back at the
        next re-render.
        """
        page = Page(SIZE)
        page.add(Stroke(points=line(y=200), color=(255, 255, 255), width=10))
        before = int((page.layers()[1] > 0).sum())
        assert before > 0

        dab = np.array([[250.0, 200.0], [250.0, 200.0]])   # zero movement
        page.add(Stroke(points=dab, kind="erase", width=80))
        after = int((page.layers()[1] > 0).sum())
        assert after < before, "a stationary erase dab removed nothing"

        # force a full re-render and confirm the erasing persists
        page.add(Stroke(points=line(y=400), color=(255, 255, 255), width=10))
        page.undo()
        assert int((page.layers()[1] > 0).sum()) == after, \
            "erasing was lost when the page re-rendered"

    def test_erase_only_affects_what_it_covers(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(y=200), color=(255, 255, 255), width=10))
        page.add(Stroke(points=np.array([[250.0, 200.0], [250.0, 200.0]]),
                        kind="erase", width=60))
        _ink, mask = page.layers()
        assert mask[195:205, 240:260].sum() == 0, "did not erase under itself"
        assert mask[195:205, 110:140].sum() > 0, "erased far beyond itself"

    def test_black_ink_is_distinguishable_from_no_ink(self):
        """Why the mask exists: a BGR-only canvas cannot tell these apart."""
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(0, 0, 0), width=10))
        _ink, mask = page.layers()
        assert mask.sum() > 0, "black ink must still register in the mask"

    def test_replace_last_swaps_the_mark(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        page.replace_last(Stroke(points=circle(), color=(0, 255, 0), width=8,
                                 closed=True, label="circle"))
        assert len(page.strokes) == 1
        assert page.strokes[0].label == "circle"

    def test_flatten_puts_ink_on_white(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=10))
        flat = page.flatten()
        assert flat.shape == (480, 640, 3)
        # corners untouched -> white; somewhere on the line -> not white
        assert tuple(flat[0, 0]) == (255, 255, 255)
        assert (flat != 255).any()

    def test_resize_keeps_strokes(self):
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        page.resize((720, 1280))
        assert len(page.strokes) == 1
        assert page.layers()[1].shape == (720, 1280)
        assert page.layers()[1].sum() > 0


class TestBoard:
    def test_starts_with_one_page(self):
        board = Board(SIZE)
        assert board.count == 1 and board.index == 0

    def test_new_page_moves_to_it(self):
        board = Board(SIZE)
        board.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        board.new_page()
        assert board.count == 2 and board.index == 1
        assert board.page.is_empty

    def test_pages_are_independent(self):
        board = Board(SIZE)
        board.add(Stroke(points=line(y=150), color=(255, 0, 0), width=8))
        board.new_page()
        board.add(Stroke(points=line(y=350), color=(0, 255, 0), width=8))
        assert len(board.pages[0].strokes) == 1
        assert len(board.pages[1].strokes) == 1
        board.undo()
        assert len(board.pages[0].strokes) == 1, "undo hit the wrong page"
        assert board.pages[1].is_empty

    def test_navigation_clamps_at_the_start(self):
        board = Board(SIZE)
        board.prev_page()
        assert board.index == 0

    def test_next_page_appends_when_on_the_last(self):
        board = Board(SIZE)
        assert board.next_page() == 1
        assert board.count == 2

    def test_clear_only_affects_the_current_page(self):
        board = Board(SIZE)
        board.add(Stroke(points=line(y=150), color=(255, 0, 0), width=8))
        board.new_page()
        board.add(Stroke(points=line(y=350), color=(0, 255, 0), width=8))
        board.clear()
        assert board.pages[0].strokes and board.pages[1].is_empty

    def test_drop_trailing_blanks(self):
        board = Board(SIZE)
        board.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        board.new_page()
        board.new_page()
        board.drop_trailing_blanks()
        assert board.count == 1


class TestStrokeBuffer:
    def test_ignores_a_jittering_still_finger(self):
        """Thirty identical points would make arc-length resampling divide by zero."""
        buffer = StrokeBuffer(min_step=3.0)
        buffer.begin((100.0, 100.0))
        for _ in range(20):
            buffer.extend((100.5, 100.5))
        assert buffer.point_count == 1

    def test_accumulates_real_movement(self):
        buffer = StrokeBuffer(min_step=3.0)
        buffer.begin((0.0, 0.0))
        for i in range(1, 20):
            buffer.extend((i * 10.0, 0.0))
        assert buffer.point_count == 20

    def test_a_tap_produces_no_stroke(self):
        buffer = StrokeBuffer()
        buffer.begin((10.0, 10.0))
        assert buffer.end() is None

    def test_end_clears_the_buffer(self):
        buffer = StrokeBuffer(min_step=1.0)
        buffer.begin((0.0, 0.0))
        buffer.extend((50.0, 50.0))
        assert buffer.end() is not None
        assert not buffer.active
        assert buffer.end() is None


class TestShapeCorrection:
    """The vendored recognizer, checked against the synopsis's three shapes."""

    def test_circle_is_recognised(self):
        shape = shape_rec.classify(circle())
        assert shape.label in ("circle", "ellipse")
        assert shape.confidence > 0.4
        assert shape.closed

    def test_square_is_recognised(self):
        shape = shape_rec.classify(square())
        assert shape.label in ("square", "rectangle")
        assert shape.confidence > 0.4

    def test_triangle_is_recognised(self):
        shape = shape_rec.classify(triangle())
        assert shape.label == "triangle"
        assert shape.confidence > 0.4

    def test_straight_stroke_is_a_line(self):
        shape = shape_rec.classify(line())
        assert shape.label == "line"
        assert not shape.closed

    def test_a_shaky_circle_still_reads_as_a_circle(self):
        """The actual promise: wobble removed, shape kept."""
        rng = np.random.default_rng(7)
        noisy = circle() + rng.normal(0, 3.5, (120, 2))
        shape = shape_rec.classify(noisy)
        assert shape.label in ("circle", "ellipse")

    def test_a_scribble_is_left_alone(self):
        """Handwriting must not be snapped to a shape it never was."""
        rng = np.random.default_rng(3)
        scribble = np.cumsum(rng.normal(0, 14, (90, 2)), axis=0) + 300
        shape = shape_rec.classify(scribble)
        assert shape.label == "unknown" or shape.confidence < 0.5

    def test_a_tiny_tap_is_not_a_shape(self):
        tiny = np.array([[300.0, 300.0], [302.0, 301.0], [301.0, 303.0]] * 4)
        assert not shape_rec.classify(tiny).known

    def test_correction_preserves_position(self):
        """A fitted circle must land where the user drew it, not drift."""
        drawn = circle(cx=200, cy=300, r=70)
        shape = shape_rec.classify(drawn)
        assert shape.known
        centre = shape.outline.mean(axis=0)
        assert centre[0] == pytest.approx(200, abs=18)
        assert centre[1] == pytest.approx(300, abs=18)


class TestExport:
    def test_save_page_writes_a_png(self, tmp_path):
        page = Page(SIZE)
        page.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        path = save_page(page, tmp_path, index=0)
        assert path.exists() and path.suffix == ".png"
        assert path.stat().st_size > 0

    def test_export_pdf_writes_one_file_for_many_pages(self, tmp_path):
        board = Board(SIZE)
        board.add(Stroke(points=line(y=150), color=(255, 0, 0), width=8))
        board.new_page()
        board.add(Stroke(points=circle(), color=(0, 255, 0), width=8))
        path = export_pdf(board, tmp_path)
        assert path.exists() and path.suffix == ".pdf"
        assert path.read_bytes().startswith(b"%PDF")

    def test_export_refuses_an_empty_board(self, tmp_path):
        """Silently writing a zero-page PDF would look like success."""
        with pytest.raises(ValueError, match="blank"):
            export_pdf(Board(SIZE), tmp_path)

    def test_export_skips_blank_pages(self, tmp_path):
        board = Board(SIZE)
        board.add(Stroke(points=line(), color=(255, 0, 0), width=8))
        board.new_page()                         # left blank
        path = export_pdf(board, tmp_path)
        assert path.exists()
