"""Tests for the gesture layer: rule loading, safe-hold, latching, patterns.

All of it runs with no camera and no display. The engine takes the current time
as an argument rather than calling the clock itself, which is what lets the
two-second safe-hold be verified in microseconds by simply passing a later
timestamp.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aircanvas.gestures import (GestureEngine, Rule, RuleError,  # noqa: E402
                                RuleSet)
from aircanvas.hand import finger_pattern, pattern_to_text  # noqa: E402
from aircanvas.synthetic import make_hand  # noqa: E402


class TestFingerPattern:
    def test_fist_is_all_zeros(self):
        assert finger_pattern(make_hand()) == (0, 0, 0, 0, 0)

    def test_index_only(self):
        assert finger_pattern(make_hand(index=1)) == (0, 1, 0, 0, 0)

    def test_open_palm_is_all_ones(self):
        assert finger_pattern(
            make_hand(1, 1, 1, 1, 1)) == (1, 1, 1, 1, 1)

    def test_index_and_middle(self):
        assert finger_pattern(make_hand(index=1, middle=1)) == (0, 1, 1, 0, 0)

    def test_little_only(self):
        assert finger_pattern(make_hand(little=1)) == (0, 0, 0, 0, 1)

    def test_thumb_only(self):
        assert finger_pattern(make_hand(thumb=1)) == (1, 0, 0, 0, 0)

    def test_pattern_is_rotation_invariant(self):
        """The whole reason extension is measured from the wrist.

        A y-coordinate test would fail this outright: rotating the hand to point
        sideways makes every "up" finger stop being higher than its knuckle.
        """
        hand = make_hand(index=1, middle=1)
        upright = finger_pattern(hand)
        centre = hand.mean(axis=0)
        for degrees in (30, 60, 90, 180, 270):
            theta = np.deg2rad(degrees)
            rot = np.array([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta), np.cos(theta)]])
            rotated = (hand - centre) @ rot.T + centre
            assert finger_pattern(rotated) == upright, f"failed at {degrees}deg"

    def test_pattern_is_scale_invariant(self):
        """Moving closer to the camera must not change the gesture."""
        hand = make_hand(index=1)
        expected = finger_pattern(hand)
        for scale in (0.5, 0.75, 1.5, 3.0):
            assert finger_pattern(hand * scale) == expected

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            finger_pattern(np.zeros((5, 2)))

    def test_pattern_text_matches_synopsis_notation(self):
        assert pattern_to_text((0, 1, 0, 0, 0)) == "[0,1,0,0,0]"


class TestRuleLoading:
    def test_defaults_cover_the_synopsis_table(self):
        rules = RuleSet.defaults()
        actions = {rule.action for rule in rules}
        for expected in ("draw", "select", "erase", "pause", "undo", "save",
                         "clear"):
            assert expected in actions

    def test_clear_requires_a_hold(self):
        rule = RuleSet.defaults().for_action("clear")
        assert rule is not None and rule.hold_seconds == 2.0

    def test_draw_has_no_hold(self):
        assert RuleSet.defaults().for_action("draw").hold_seconds == 0.0

    def test_shipped_rules_json_is_valid(self):
        path = Path(__file__).resolve().parents[1] / "rules.json"
        rules = RuleSet.load(path, fall_back=False)
        assert len(rules) >= 7
        assert rules.match((0, 1, 0, 0, 0)).action == "draw"

    def test_duplicate_pattern_is_rejected(self):
        """Two actions on one pattern would make behaviour depend on dict order."""
        with pytest.raises(RuleError, match="mapped twice"):
            RuleSet([
                Rule((0, 1, 0, 0, 0), "draw"),
                Rule((0, 1, 0, 0, 0), "erase"),
            ])

    def test_unknown_action_is_rejected(self):
        with pytest.raises(RuleError, match="unknown action"):
            Rule.from_dict({"pattern": [0, 1, 0, 0, 0], "action": "teleport"})

    def test_wrong_length_pattern_is_rejected(self):
        with pytest.raises(RuleError, match="exactly 5"):
            Rule.from_dict({"pattern": [0, 1, 0], "action": "draw"})

    def test_non_binary_pattern_is_rejected(self):
        with pytest.raises(RuleError, match="must be 0 or 1"):
            Rule.from_dict({"pattern": [0, 2, 0, 0, 0], "action": "draw"})

    def test_negative_hold_is_rejected(self):
        with pytest.raises(RuleError, match="negative"):
            Rule.from_dict({"pattern": [0, 1, 0, 0, 0], "action": "clear",
                            "hold_seconds": -1})

    def test_bad_json_falls_back_instead_of_crashing(self, tmp_path):
        """A half-finished hand edit must not leave the user with no board."""
        bad = tmp_path / "rules.json"
        bad.write_text("{ this is not json", encoding="utf-8")
        rules = RuleSet.load(bad, fall_back=True)
        assert len(rules) == len(RuleSet.defaults())

    def test_missing_file_falls_back(self, tmp_path):
        rules = RuleSet.load(tmp_path / "nope.json", fall_back=True)
        assert rules.match((0, 1, 0, 0, 0)).action == "draw"

    def test_round_trip_save_and_load(self, tmp_path):
        path = tmp_path / "rules.json"
        RuleSet.defaults().save(path)
        reloaded = RuleSet.load(path, fall_back=False)
        assert [r.pattern for r in reloaded] == [
            r.pattern for r in RuleSet.defaults()]

    def test_user_can_rebind_an_action(self):
        """The project's central claim: gestures are data, not code."""
        custom = RuleSet.from_dict({"rules": [
            {"pattern": [0, 0, 1, 0, 0], "action": "draw"},
            {"pattern": [0, 1, 0, 0, 0], "action": "pause"},
        ]})
        assert custom.match((0, 0, 1, 0, 0)).action == "draw"
        assert custom.match((0, 1, 0, 0, 0)).action == "pause"


class TestGestureEngine:
    def engine(self) -> GestureEngine:
        return GestureEngine(RuleSet.defaults())

    def test_draw_is_continuous(self):
        """Draw must fire every frame -- that is what makes a line."""
        engine = self.engine()
        for i in range(5):
            state = engine.update((0, 1, 0, 0, 0), now=i * 0.033)
            assert state.action == "draw"
            assert state.is_drawing

    def test_undo_fires_once_per_gesture(self):
        """Held for a second at 30fps, undo must not eat thirty strokes."""
        engine = self.engine()
        fired = [
            engine.update((0, 0, 0, 0, 1), now=i * 0.033).fired
            for i in range(30)
        ]
        assert fired.count("undo") == 1
        assert fired[0] == "undo"

    def test_undo_can_fire_again_after_releasing(self):
        engine = self.engine()
        assert engine.update((0, 0, 0, 0, 1), 0.0).fired == "undo"
        engine.update((0, 0, 0, 0, 0), 0.1)             # release to a fist
        assert engine.update((0, 0, 0, 0, 1), 0.2).fired == "undo"

    def test_clear_does_not_fire_before_the_hold_elapses(self):
        engine = self.engine()
        clear = (0, 1, 0, 0, 1)
        for t in (0.0, 0.5, 1.0, 1.5, 1.99):
            state = engine.update(clear, now=t)
            assert state.fired is None, f"cleared early at t={t}"
            assert state.action is None
            assert 0.0 <= state.hold_progress < 1.0

    def test_clear_fires_exactly_once_at_two_seconds(self):
        engine = self.engine()
        clear = (0, 1, 0, 0, 1)
        engine.update(clear, now=0.0)
        assert engine.update(clear, now=2.0).fired == "clear"
        for t in (2.1, 2.5, 3.0, 5.0):
            assert engine.update(clear, now=t).fired is None

    def test_hold_progress_rises_monotonically(self):
        engine = self.engine()
        clear = (0, 1, 0, 0, 1)
        engine.update(clear, now=0.0)
        progress = [engine.update(clear, now=t).hold_progress
                    for t in (0.5, 1.0, 1.5, 2.0)]
        assert progress == sorted(progress)
        assert progress[0] == pytest.approx(0.25, abs=0.01)
        assert progress[-1] == 1.0

    def test_aborting_a_hold_resets_it(self):
        """Changing gesture mid-hold must disarm, not bank the elapsed time."""
        engine = self.engine()
        clear = (0, 1, 0, 0, 1)
        engine.update(clear, now=0.0)
        engine.update(clear, now=1.9)
        engine.update((0, 0, 0, 0, 0), now=1.95)        # abort
        state = engine.update(clear, now=2.0)
        assert state.fired is None
        assert state.hold_progress == pytest.approx(0.0, abs=0.01)

    def test_losing_the_hand_releases_the_latch(self):
        engine = self.engine()
        assert engine.update((0, 0, 0, 0, 1), 0.0).fired == "undo"
        assert engine.update(None, 0.1).label == "NO HAND"
        assert engine.update((0, 0, 0, 0, 1), 0.2).fired == "undo"

    def test_unmapped_pattern_does_nothing(self):
        engine = self.engine()
        state = engine.update((1, 0, 1, 0, 1), now=0.0)   # no such rule
        assert state.action is None
        assert state.fired is None
        assert state.label == "UNMAPPED"

    def test_no_hand_never_draws(self):
        engine = self.engine()
        state = engine.update(None, now=0.0)
        assert not state.is_drawing
        assert state.action is None

    def test_pause_is_not_drawing(self):
        engine = self.engine()
        assert engine.update((0, 0, 0, 0, 0), 0.0).action == "pause"
        assert not engine.update((0, 0, 0, 0, 0), 0.1).is_drawing

    def test_swapping_rules_changes_behaviour_live(self):
        engine = self.engine()
        assert engine.update((0, 1, 0, 0, 0), 0.0).action == "draw"
        engine.set_rules(RuleSet.from_dict({"rules": [
            {"pattern": [0, 1, 0, 0, 0], "action": "pause"},
        ]}))
        assert engine.update((0, 1, 0, 0, 0), 1.0).action == "pause"
