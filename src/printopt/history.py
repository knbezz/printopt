"""Undo and redo for the setup: supports, loads, load cases, surfaces, the safety factor, the
print direction, the walls and infill and the optimizer's goal, everything a project saves
about it. Not the selection, nor results: going back to a setup that was analyzed shows its
results again anyway (the app keeps the last few).

Each edit keeps a copy of the setup from just before it, up to UNDO_STEPS of them. The same
setting changed again within MERGE_SECONDS is the same step, so typing 250 into a box, or
clicking its arrows a few times, undoes in one go. What a step is called ("Undo print
direction") comes from comparing the setups before and after it."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, fields

from .project import Load, LoadCase, Setup, Support, Zone

UNDO_STEPS = 100
MERGE_SECONDS = 2.0

# What each part of the setup is called in the Edit menu ("Undo print direction").
AREAS = {
    "supports": "supports",
    "cases": "load cases",
    "zones": "surfaces",
    "safety_factor": "safety factor",
    "up_axis": "up direction",
    "material": "material",
    "print_up": "print direction",
    "detail": "detail",
    "goal": "optimizer goal",
    "keep_percent": "optimizer goal",
    "overhang_limit": "overhang limit",
    "infill": "walls and infill",
    "solid_spots": "walls and infill",
    "custom_infill": "walls and infill",
    "spot_percent": "spots",
}
_NESTED = (Setup, Support, Load, LoadCase, Zone)  # compared field by field


def differences(before, after, path: tuple = ()) -> list[tuple[tuple, bool]]:
    """Where two setups differ: the path of each value that changed, like ("cases", 0,
    "loads", 1, "amount"), and whether it's a list that got longer or shorter."""
    if isinstance(before, _NESTED) and type(before) is type(after):
        return [d for f in fields(before)
                for d in differences(getattr(before, f.name), getattr(after, f.name), (*path, f.name))]
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            return [(path, True)]
        return [d for i, (b, a) in enumerate(zip(before, after)) for d in differences(b, a, (*path, i))]
    return [] if before == after else [(path, False)]


def describe(paths) -> str:
    """What changed, for the Edit menu: "print direction", or "changes" for several things."""
    areas = []
    for path in paths:
        area = AREAS.get(path[0], "setup") if path else "setup"
        if path[:1] == ("cases",) and len(path) >= 3 and path[2] == "loads":
            area = "loads"
        if area not in areas:
            areas.append(area)
    return areas[0] if len(areas) == 1 else "changes"


@dataclass
class _Step:
    setup: Setup         # the setup on the other side of the step: before it, on the undo list
    paths: frozenset     # what the step changes
    label: str           # what it's called: "print direction"
    merges: bool         # only values changed (no list got longer or shorter), so it can take more
    when: float          # when it last changed (time.monotonic)


class SetupHistory:
    """The setups to go back to (undo) and forward to again (redo). Tell it about each edit
    with record(); undo() and redo() give the setup to show instead."""

    def __init__(self, setup: Setup | None = None, clock=time.monotonic):
        self._clock = clock
        self.reset(setup if setup is not None else Setup())

    def reset(self, setup: Setup) -> None:
        """Start over from `setup`: a part or project was opened."""
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._current = copy.deepcopy(setup)

    @property
    def undo_label(self) -> str | None:
        """What Undo would undo, like "print direction"; None when there's nothing to undo."""
        return self._undo[-1].label if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1].label if self._redo else None

    def record(self, setup: Setup) -> bool:
        """Call after an edit, with the setup as it is now. Returns whether it changed."""
        found = differences(self._current, setup)
        if not found:
            return False
        paths = frozenset(path for path, _ in found)
        merges = not any(resized for _, resized in found)
        now = self._clock()
        last = self._undo[-1] if self._undo else None
        if (last is not None and not self._redo and merges and last.merges and last.paths == paths
                and now - last.when <= MERGE_SECONDS):
            last.when = now
            if not differences(last.setup, setup):
                self._undo.pop()  # changed and changed back: no step at all
        else:
            self._undo.append(_Step(self._current, paths, describe(paths), merges, now))
            del self._undo[:-UNDO_STEPS]
            self._redo.clear()
        self._current = copy.deepcopy(setup)
        return True

    def undo(self, setup: Setup) -> tuple[Setup, frozenset, str] | None:
        """Go back a step from `setup`, the setup as it is now. Returns the setup to show (a
        copy, the caller's to keep), the paths that change and what the step is called; None
        when there's nothing to undo."""
        self.record(setup)  # an edit not recorded yet is the one to undo
        return self._move(self._undo, self._redo)

    def redo(self, setup: Setup) -> tuple[Setup, frozenset, str] | None:
        """Go forward again a step undone. Like undo()."""
        self.record(setup)  # an edit not recorded yet ends redoing
        return self._move(self._redo, self._undo)

    def _move(self, source: list[_Step], target: list[_Step]):
        if not source:
            return None
        step = source.pop()
        # Never merged into: only new edits are.
        target.append(_Step(self._current, step.paths, step.label, False, -math.inf))
        self._current = step.setup
        return copy.deepcopy(step.setup), step.paths, step.label
