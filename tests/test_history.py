"""Undo and redo for the setup (history.py)."""

import copy

import numpy as np
import pytest

from printopt.history import MERGE_SECONDS, UNDO_STEPS, SetupHistory, describe, differences
from printopt.infill import SolidSpots
from printopt.project import Load, LoadCase, Setup, Support


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def wait(self, seconds=MERGE_SECONDS + 1):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


def setup():
    return Setup(supports=[Support("bolted", [1, 2])],
                 cases=[LoadCase("Weight", [Load("bolt", [3], amount=3.0)]), LoadCase("Knock")])


def test_what_changed():
    a, b = setup(), setup()
    assert differences(a, b) == []
    b.cases[0].loads[0].amount = 5.0
    b.print_up = (0.0, 1.0, 0.0)
    assert differences(a, b) == [(("cases", 0, "loads", 0, "amount"), False), (("print_up",), False)]
    b = setup()
    b.supports.append(Support("fixed", [4]))
    assert differences(a, b) == [(("supports",), True)]  # a list got longer


def test_steps_are_named_for_what_they_change():
    assert describe([("cases", 0, "loads", 0, "amount")]) == "loads"
    assert describe([("cases", 1, "loads")]) == "loads"
    assert describe([("cases",)]) == "load cases" and describe([("cases", 0, "shock")]) == "load cases"
    assert describe([("print_up",)]) == "print direction" and describe([("zones",)]) == "surfaces"
    assert describe([("infill",), ("custom_infill",), ("solid_spots",)]) == "walls and infill"
    assert describe([("goal",), ("keep_percent",)]) == "optimizer goal"
    assert describe([("print_up",), ("infill",)]) == "changes"


def test_undo_and_redo(clock):
    s = setup()
    history = SetupHistory(s, clock)
    assert history.undo_label is None and history.undo(s) is None
    s.cases[0].loads[0].amount = 5.0
    assert history.record(s) and history.undo_label == "loads"
    clock.wait()
    s.supports.append(Support("fixed", [4]))
    history.record(s)
    assert not history.record(s)  # nothing new
    back, paths, label = history.undo(s)
    assert label == "supports" and paths == {("supports",)}
    assert len(back.supports) == 1 and back.cases[0].loads[0].amount == 5.0
    assert history.undo_label == "loads" and history.redo_label == "supports"
    back, _, _ = history.undo(back)
    assert back.cases[0].loads[0].amount == 3.0 and back == setup()
    assert history.undo(back) is None
    forward, _, label = history.redo(back)
    assert label == "loads" and forward.cases[0].loads[0].amount == 5.0
    forward, _, _ = history.redo(forward)
    assert len(forward.supports) == 2 and history.redo_label is None


def test_what_undo_gives_back_is_the_callers_to_change(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.safety_factor = 3.0
    history.record(s)
    back, _, _ = history.undo(s)
    back.safety_factor = 9.0  # the panels change the setup in place
    assert history.record(back) and history.undo_label == "safety factor" and history.redo_label is None
    assert history.undo(back)[0].safety_factor == 2.0


def test_typing_a_number_is_one_step(clock):
    s = setup()
    history = SetupHistory(s, clock)
    for amount in (2.0, 25.0, 250.0):  # typing 250
        s.cases[0].loads[0].amount = amount
        history.record(s)
        clock.wait(0.3)
    back, _, _ = history.undo(s)
    assert back.cases[0].loads[0].amount == 3.0 and history.undo_label is None


def test_a_number_changed_again_later_is_a_new_step(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.safety_factor = 2.5
    history.record(s)
    clock.wait()
    s.safety_factor = 3.0
    history.record(s)
    assert history.undo(s)[0].safety_factor == 2.5


def test_other_settings_and_new_items_are_steps_of_their_own(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.safety_factor = 2.5
    history.record(s)
    s.cases[0].loads[0].amount = 4.0  # another setting, at once
    history.record(s)
    s.supports.append(Support("fixed", [4]))
    history.record(s)
    s.supports.append(Support("fixed", [5]))  # another new item, at once
    history.record(s)
    lengths = []
    while (step := history.undo(s)) is not None:
        s = step[0]
        lengths.append((len(s.supports), s.cases[0].loads[0].amount, s.safety_factor))
    assert lengths == [(2, 4.0, 2.5), (1, 4.0, 2.5), (1, 3.0, 2.5), (1, 3.0, 2.0)]


def test_changed_and_changed_back_is_no_step(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.cases[1].shock = True
    history.record(s)
    s.cases[1].shock = False
    history.record(s)
    assert history.undo_label is None


def test_an_edit_after_undo_ends_redo(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.detail = "fine"
    history.record(s)
    s = history.undo(s)[0]
    s.detail = "fine"  # within a moment, but not merged into the step undone
    history.record(s)
    assert history.redo_label is None and history.undo_label == "detail"
    assert history.undo(s)[0].detail == "draft"


def test_an_edit_not_recorded_yet_is_undone_first(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.overhang_limit = 50.0
    back, _, label = history.undo(s)
    assert label == "overhang limit" and back.overhang_limit == 45.0


def test_it_keeps_the_last_hundred_steps(clock):
    s = setup()
    history = SetupHistory(s, clock)
    for n in range(UNDO_STEPS + 20):
        s.safety_factor = 3.0 + n
        history.record(s)
        clock.wait()
    steps = 0
    while (step := history.undo(s)) is not None:
        s, steps = step[0], steps + 1
    assert steps == UNDO_STEPS and s.safety_factor == 3.0 + 19


def test_reset_forgets_everything(clock):
    s = setup()
    history = SetupHistory(s, clock)
    s.goal = "strongest"
    history.record(s)
    history.reset(Setup())
    assert history.undo_label is None and history.redo_label is None
    assert history.undo(Setup()) is None


def test_copies_share_the_solid_spots():
    spots = SolidSpots(np.zeros((4, 3)), np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))
    s = Setup(infill="standard", solid_spots=spots)
    assert copy.deepcopy(s).solid_spots is spots and copy.copy(spots) is spots
