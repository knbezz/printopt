"""Smoke tests for the setup panel. Qt runs offscreen, so no window shows up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel, QSpinBox

from printopt import samples
from printopt.geometry import part_from_shape
from printopt.project import Load, LoadCase, Setup
from printopt.setup_panel import SetupPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture
def panel(app, bracket):
    panel = SetupPanel()
    panel.set_project(bracket, Setup())
    panel.edits = []
    panel.changed.connect(lambda: panel.edits.append(1))
    return panel


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


def enabled(panel):
    return {kind for kind, (button, _tip) in panel.add_buttons.items() if button.isEnabled()}


def listed(panel):
    return [panel.item_list.item(i).text() for i in range(panel.item_list.count())]


def test_buttons_follow_the_selection(panel, bracket):
    h = holes(bracket)
    assert enabled(panel) == set()
    panel.set_selection([h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])
    # Bolt load and torque take one hole.
    assert enabled(panel) == {"fixed", "bolted", "rests", "force", "smooth", "keep_in", "infill"}
    panel.set_selection([h["Hole Ø6.5 mm"]])
    assert enabled(panel) == set(panel.add_buttons)


def test_add_and_edit_a_bolt_load(panel, bracket):
    m6 = holes(bracket)["Hole Ø6.5 mm"]
    panel.set_selection([m6])
    panel.add_item("bolt")
    load = panel.setup.cases[0].loads[0]
    assert (load.kind, load.features) == ("bolt", [m6])
    assert panel.editor_box.title() == "Bolt load"
    spins = panel.editor_box.findChildren(QDoubleSpinBox)
    assert len(spins) == 1
    spins[0].setValue(3)
    assert load.amount == 3
    assert listed(panel) == ["Bolt load 3 kg down: Hole Ø6.5 mm"]
    assert panel.edits


def test_add_and_edit_an_infill_area(panel, bracket):
    m6 = holes(bracket)["Hole Ø6.5 mm"]
    panel.set_selection([m6])
    panel.add_item("infill")
    (zone,) = panel.setup.zones
    assert (zone.kind, zone.features, zone.thickness, zone.walls, zone.percent) == ("infill", [m6], 5.0, 4, 40)
    assert panel.editor_box.title() == "Infill area"
    notes = [label.text() for label in panel.editor_box.findChildren(QLabel)]
    assert any("changes nothing until you pick walls and infill" in n for n in notes)  # it prints solid
    (depth,) = panel.editor_box.findChildren(QDoubleSpinBox)
    walls, percent = panel.editor_box.findChildren(QSpinBox)
    depth.setValue(3)
    walls.setValue(6)
    percent.setValue(70)
    assert (zone.thickness, zone.walls, zone.percent) == (3.0, 6, 70)
    assert listed(panel) == ["Infill area 3 mm deep, 6 walls, 70%: Hole Ø6.5 mm"]
    assert len(panel.edits) == 4  # adding it, and each change


def test_selecting_other_faces_leaves_the_editor(panel, bracket):
    h = holes(bracket)
    panel.set_selection([h["Hole Ø6.5 mm"]])
    panel.add_item("torque")
    assert panel.editor_box.title() == "Torque"
    panel.set_selection([h["Hole Ø5.5 mm #1"]])
    assert panel.item_list.currentRow() == -1
    assert panel.editor_box.title() == "Edit"


def test_loads_belong_to_one_case_and_supports_to_all(panel, bracket):
    h = holes(bracket)
    panel.set_selection([h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])
    panel.add_item("bolted")
    panel.set_selection([h["Hole Ø6.5 mm"]])
    panel.add_item("bolt")
    assert len(listed(panel)) == 2

    shown = []
    panel.caseChanged.connect(shown.append)
    panel.add_case()
    assert shown == [1] and panel.case_combo.currentText() == "Load case 2"
    assert listed(panel) == ["Bolted hole: Hole Ø5.5 mm #1, Hole Ø5.5 mm #2"]
    panel.shock_check.setChecked(True)
    assert panel.setup.cases[1].shock and not panel.setup.cases[0].shock
    assert panel.case_factor_label.text().startswith("4.0")

    panel.case_combo.setCurrentIndex(0)
    assert shown == [1, 0] and len(listed(panel)) == 2
    assert not panel.shock_check.isChecked()


def test_problems_and_delete(panel, bracket):
    assert "No supports yet" in panel.problems_label.text()
    flat = next(f.index for f in bracket.features if f.kind == "flat")
    panel.set_selection([flat])
    panel.add_item("fixed")
    assert "No supports yet" not in panel.problems_label.text()
    assert "has no loads yet" in panel.problems_label.text()
    panel.delete_current()
    assert panel.setup.supports == []
    assert "No supports yet" in panel.problems_label.text()


def test_resting_on_a_face_lets_the_bolts_clamp(panel, bracket):
    def notes():
        return " ".join(label.text() for label in panel.editor_box.findChildren(QLabel))

    h = holes(bracket)
    panel.set_selection([h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])
    panel.add_item("bolted")
    assert "Held rigidly" in notes()
    assert "Tip: mark the face the part sits against" in panel.problems_label.text()
    bottom = next(f.index for f in bracket.features if f.kind == "flat" and np.allclose(f.normal, [0, 0, -1]))
    panel.set_selection([bottom])
    panel.add_item("rests")
    assert panel.editor_box.title() == "Rests against"
    assert listed(panel)[1] == "Rests against: Flat face (-Z)"
    assert "Tip" not in panel.problems_label.text()
    panel.item_list.setCurrentRow(0)
    assert "Clamps the part to the face it rests against" in notes()


def test_up_axis(panel):
    panel.up_combo.setCurrentIndex(1)
    assert panel.setup.up_axis == "+Y" and panel.edits


def test_it_shows_the_setup_again_after_it_changed_elsewhere(panel, bracket):
    m6 = holes(bracket)["Hole Ø6.5 mm"]
    panel.set_selection([m6])
    panel.add_item("bolt")
    assert panel.item_list.currentRow() == 0 and panel.edits == [1]
    # Undo, say: another amount, a second load case and another safety factor.
    panel.setup.cases[0].loads[0].amount = 7.0
    panel.setup.cases.append(LoadCase("Knock", [Load("force", [m6])]))
    panel.setup.safety_factor = 3.0
    panel.refresh()
    assert listed(panel) == ["Bolt load 7 kg down: Hole Ø6.5 mm"] and panel.item_list.currentRow() == 0
    assert panel.editor_box.findChildren(QDoubleSpinBox)[0].value() == 7.0  # the editor shows it too
    assert panel.safety_spin.value() == 3.0 and panel.case_combo.count() == 2
    panel.refresh(case_index=1)  # where the change was
    assert panel.case_index == 1 and panel.case_combo.currentText() == "Knock"
    assert listed(panel) == ["Force 5 kg down: Hole Ø6.5 mm"] and panel.item_list.currentRow() == -1
    del panel.setup.cases[1]
    panel.refresh()
    assert panel.case_index == 0 and panel.case_combo.count() == 1
    panel.item_list.setCurrentRow(0)
    panel.setup.cases[0].loads.clear()
    panel.refresh()
    assert panel.item_list.currentRow() == -1 and panel.editor_box.title() == "Edit"
    assert panel.edits == [1]  # showing it isn't an edit
