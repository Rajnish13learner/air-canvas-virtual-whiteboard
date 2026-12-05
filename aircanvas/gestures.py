"""The gesture rule engine: finger pattern -> action, with safe-hold.

This is the project's central idea. Most air-drawing demos hard-code their
gestures in ``if`` statements, so the user has to learn the developer's hand.
Here the mapping lives in a JSON file the user owns, and this module is the only
thing that reads it. Rebinding "erase" to a different finger combination is a
text edit, not a code change.

Three mechanisms do the real work.

**The rule table.** A list of rules, each a pattern plus an action. Lookup is a
dict keyed by the five-tuple, so matching is O(1) and, more importantly,
*total*: a pattern with no rule means "do nothing", which is the safe default
for the many half-formed hand shapes a camera sees while a user is moving
between gestures.

**Continuous vs one-shot actions.** ``draw`` must fire on every frame the
pattern is held -- that is what makes a line. ``undo`` must fire exactly *once*
however long the pattern is held, or a single gesture would eat the entire
drawing in half a second. So one-shot actions latch: they fire on the frame the
gesture is entered and then refuse to fire again until a different pattern is
seen. This is the gesture equivalent of edge-triggering, and leaving it out is
the single most common bug in student air-canvas projects.

**Safe-hold.** A rule may carry ``hold_seconds``. The action then fires only
after the pattern has been held continuously for that long, and the engine
publishes ``hold_progress`` (0.0 to 1.0) so the UI can draw a filling ring.
``Clear Screen`` uses it, because the cost of a false positive there is the
user's entire page -- an unrecoverable loss caused by a momentarily
misread finger. A two-second hold makes an accidental clear essentially
impossible while costing a deliberate one almost nothing.

The engine is a pure state machine over ``(pattern, now)``. It never touches a
camera or a clock of its own -- the caller passes the timestamp -- which is what
lets ``tests/test_gestures.py`` verify the two-second hold in a few
microseconds by simply lying about the time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

__all__ = [
    "Rule",
    "RuleSet",
    "GestureEngine",
    "GestureState",
    "ACTIONS",
    "CONTINUOUS_ACTIONS",
    "ONE_SHOT_ACTIONS",
    "DEFAULT_RULES",
    "RuleError",
]


class RuleError(ValueError):
    """A rules file that cannot be trusted to drive the board."""


# Actions the board understands. A rules file naming anything else is rejected
# at load time rather than silently ignored -- a typo'd action in a config the
# user hand-edited should be a loud error, not a gesture that mysteriously does
# nothing.
CONTINUOUS_ACTIONS = frozenset({"draw", "erase", "select", "pause"})
ONE_SHOT_ACTIONS = frozenset(
    {"undo", "save", "clear", "next_page", "prev_page", "new_page", "export_pdf"}
)
ACTIONS = CONTINUOUS_ACTIONS | ONE_SHOT_ACTIONS

# The synopsis's default table. Shipped in code as well as in rules.json so a
# deleted or corrupt config degrades to a working board instead of a crash.
DEFAULT_RULES: tuple[dict, ...] = (
    {"pattern": [0, 1, 0, 0, 0], "action": "draw",
     "description": "Index only - draws lines following the fingertip"},
    {"pattern": [0, 1, 1, 0, 0], "action": "select",
     "description": "Index + Middle - pick a colour or tool without drawing"},
    {"pattern": [1, 1, 1, 1, 1], "action": "erase",
     "description": "Open palm - erases under the palm"},
    {"pattern": [0, 0, 0, 0, 0], "action": "pause",
     "description": "Fist - stops drawing so the hand can move freely"},
    {"pattern": [0, 0, 0, 0, 1], "action": "undo",
     "description": "Little finger - removes the last stroke"},
    {"pattern": [1, 0, 0, 0, 0], "action": "save",
     "description": "Thumbs up - saves the current page as a PNG"},
    {"pattern": [0, 1, 0, 0, 1], "action": "clear", "hold_seconds": 2.0,
     "description": "Index + Little, held 2s - clears the whole page safely"},
    {"pattern": [1, 1, 0, 0, 0], "action": "new_page",
     "description": "Thumb + Index - adds a new blank page"},
    {"pattern": [0, 1, 1, 1, 0], "action": "export_pdf",
     "description": "Index + Middle + Ring - exports every page as one PDF"},
)


@dataclass(frozen=True)
class Rule:
    """One row of the gesture table."""

    pattern: tuple[int, int, int, int, int]
    action: str
    hold_seconds: float = 0.0
    description: str = ""

    @property
    def is_one_shot(self) -> bool:
        return self.action in ONE_SHOT_ACTIONS

    @property
    def pattern_text(self) -> str:
        return "[" + ",".join(str(b) for b in self.pattern) + "]"

    @classmethod
    def from_dict(cls, raw: dict, where: str = "<rules>") -> "Rule":
        if not isinstance(raw, dict):
            raise RuleError(f"{where}: each rule must be an object, got {type(raw).__name__}")

        pattern = raw.get("pattern")
        if not isinstance(pattern, (list, tuple)) or len(pattern) != 5:
            raise RuleError(
                f"{where}: 'pattern' must be a list of exactly 5 values "
                f"[thumb, index, middle, ring, little], got {pattern!r}"
            )
        bits = []
        for value in pattern:
            if value not in (0, 1, True, False):
                raise RuleError(
                    f"{where}: pattern values must be 0 or 1, got {value!r}"
                )
            bits.append(int(value))

        action = raw.get("action")
        if action not in ACTIONS:
            raise RuleError(
                f"{where}: unknown action {action!r}.\n"
                f"  Valid actions: {', '.join(sorted(ACTIONS))}"
            )

        hold = raw.get("hold_seconds", 0.0)
        try:
            hold = float(hold)
        except (TypeError, ValueError):
            raise RuleError(f"{where}: 'hold_seconds' must be a number, got {hold!r}")
        if hold < 0:
            raise RuleError(f"{where}: 'hold_seconds' cannot be negative ({hold})")

        return cls(
            pattern=tuple(bits),
            action=action,
            hold_seconds=hold,
            description=str(raw.get("description", "")),
        )

    def to_dict(self) -> dict:
        out = {
            "pattern": list(self.pattern),
            "action": self.action,
            "description": self.description,
        }
        if self.hold_seconds > 0:
            out["hold_seconds"] = self.hold_seconds
        return out


class RuleSet:
    """The loaded gesture table, plus the tuning values that go with it."""

    def __init__(self, rules: Iterable[Rule], tuning: dict | None = None):
        rules = list(rules)
        table: dict[tuple, Rule] = {}
        for rule in rules:
            if rule.pattern in table:
                # Two rules on one pattern means the board's behaviour depends
                # on dict ordering. Refuse rather than pick one arbitrarily.
                raise RuleError(
                    f"pattern {rule.pattern_text} is mapped twice: "
                    f"'{table[rule.pattern].action}' and '{rule.action}'. "
                    "Each finger pattern may have only one action."
                )
            table[rule.pattern] = rule
        self._table = table
        self.rules = rules
        self.tuning = dict(tuning or {})

    def __len__(self) -> int:
        return len(self._table)

    def __iter__(self):
        return iter(self.rules)

    def match(self, pattern) -> Rule | None:
        """The rule for this pattern, or ``None`` for an unmapped hand shape."""
        return self._table.get(tuple(int(b) for b in pattern))

    def for_action(self, action: str) -> Rule | None:
        for rule in self.rules:
            if rule.action == action:
                return rule
        return None

    # -- persistence -------------------------------------------------------

    @classmethod
    def defaults(cls) -> "RuleSet":
        return cls([Rule.from_dict(r, "<defaults>") for r in DEFAULT_RULES])

    @classmethod
    def load(cls, path: str | Path, fall_back: bool = True) -> "RuleSet":
        """Load a rules file.

        With ``fall_back`` (the default for the live app) an unreadable or
        invalid file logs the reason and yields the built-in defaults, so a
        half-finished hand edit cannot leave the user with no board at all. The
        tests load with ``fall_back=False`` to assert the validation really bites.
        """
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if not fall_back:
                raise RuleError(f"no rules file at {path}")
            print(f"[rules] {path} not found - using built-in defaults")
            return cls.defaults()
        except json.JSONDecodeError as exc:
            if not fall_back:
                raise RuleError(f"{path} is not valid JSON: {exc}") from exc
            print(f"[rules] {path} is not valid JSON ({exc}) - using built-in defaults")
            return cls.defaults()

        try:
            return cls.from_dict(raw, where=str(path))
        except RuleError as exc:
            if not fall_back:
                raise
            print(f"[rules] {exc}\n[rules] using built-in defaults instead")
            return cls.defaults()

    @classmethod
    def from_dict(cls, raw: dict, where: str = "<rules>") -> "RuleSet":
        if not isinstance(raw, dict):
            raise RuleError(f"{where}: top level must be a JSON object")
        rules_raw = raw.get("rules")
        if not isinstance(rules_raw, list) or not rules_raw:
            raise RuleError(f"{where}: 'rules' must be a non-empty list")
        rules = [
            Rule.from_dict(item, f"{where} rule #{i + 1}")
            for i, item in enumerate(rules_raw)
        ]
        return cls(rules, tuning=raw.get("tuning", {}))

    def save(self, path: str | Path) -> None:
        payload = {
            "_comment": (
                "Gesture rules for the Contactless Air-Canvas. "
                "pattern is [thumb, index, middle, ring, little], 1 = finger up. "
                "Edit freely; add hold_seconds to make an action require a hold."
            ),
            "tuning": self.tuning,
            "rules": [rule.to_dict() for rule in self.rules],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass
class GestureState:
    """What the engine decided for one frame."""

    pattern: tuple[int, int, int, int, int] | None
    rule: Rule | None = None
    action: str | None = None           # the action in force this frame
    fired: str | None = None            # a one-shot/hold action completing NOW
    hold_progress: float = 0.0          # 0..1, for the UI ring
    hold_target: float = 0.0
    label: str = "NO HAND"
    held_seconds: float = 0.0

    @property
    def is_drawing(self) -> bool:
        return self.action == "draw"


class GestureEngine:
    """Turns a stream of finger patterns into a stream of actions.

    The state machine is deliberately small::

        pattern changes  ->  reset the hold timer, clear the latch
        pattern repeats  ->  accumulate held time
        continuous rule  ->  action is live every frame
        one-shot rule    ->  action fires once, then latches until release
        hold rule        ->  action fires when held_seconds elapses, then latches
    """

    def __init__(self, rules: RuleSet):
        self.rules = rules
        self._pattern: tuple | None = None
        self._since: float = 0.0
        self._latched: bool = False

    def set_rules(self, rules: RuleSet) -> None:
        """Swap the table at run time (used by the 'R' reload key)."""
        self.rules = rules
        self.reset()

    def reset(self) -> None:
        self._pattern = None
        self._since = 0.0
        self._latched = False

    def update(self, pattern, now: float) -> GestureState:
        """Advance the machine by one frame.

        ``pattern`` is a five-tuple, or ``None`` when no hand is visible.
        ``now`` is a monotonic timestamp in seconds, supplied by the caller.
        """
        if pattern is None:
            # Losing the hand must release any latch: otherwise a user who
            # undoes, drops their hand, and raises the same gesture again would
            # find it dead.
            self.reset()
            return GestureState(pattern=None, label="NO HAND")

        pattern = tuple(int(b) for b in pattern)

        if pattern != self._pattern:
            self._pattern = pattern
            self._since = now
            self._latched = False

        held = max(0.0, now - self._since)
        rule = self.rules.match(pattern)

        if rule is None:
            return GestureState(
                pattern=pattern,
                label="UNMAPPED",
                held_seconds=held,
            )

        state = GestureState(
            pattern=pattern,
            rule=rule,
            label=rule.action.replace("_", " ").upper(),
            hold_target=rule.hold_seconds,
            held_seconds=held,
        )

        if rule.hold_seconds > 0:
            state.hold_progress = min(1.0, held / rule.hold_seconds)
            if state.hold_progress >= 1.0 and not self._latched:
                self._latched = True
                state.fired = rule.action
                state.action = rule.action
            # Before the hold completes the action is deliberately NOT in force.
            return state

        if rule.is_one_shot:
            if not self._latched:
                self._latched = True
                state.fired = rule.action
                state.action = rule.action
            return state

        state.action = rule.action
        return state
