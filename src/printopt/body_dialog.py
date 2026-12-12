"""Picking one part from a file that holds several (a 3MF with a whole plate, say)."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QVBoxLayout

from .formats import Body


class BodyDialog(QDialog):
    """The bodies in a file, largest first, to open one."""

    def __init__(self, file_name: str, bodies: list[Body], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pick a part")
        self.bodies = bodies
        layout = QVBoxLayout(self)
        label = QLabel(f"{file_name} holds {len(bodies)} parts. Which one do you want to open?")
        label.setWordWrap(True)
        layout.addWidget(label)
        self.list = QListWidget()
        for body in bodies:
            sx, sy, sz = body.size
            text = f"{body.name}   ·   {sx:.1f} × {sy:.1f} × {sz:.1f} mm"
            if body.problem:
                text += "   ·   can't be opened"
            item = QListWidgetItem(text)
            if body.problem:
                item.setToolTip(body.problem)
            self.list.addItem(item)
        self.list.setCurrentRow(0)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        rows = min(len(bodies), 12)  # as tall as its rows, up to 12; more scroll
        self.list.setFixedHeight(self.list.sizeHintForRow(0) * rows + 2 * self.list.frameWidth() + 4)
        layout.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(460)

    def chosen(self) -> Body:
        return self.bodies[max(self.list.currentRow(), 0)]


def pick_body(parent, file_name: str, bodies: list[Body]) -> Body | None:
    """Ask which body to open; None if the user cancels."""
    dialog = BodyDialog(file_name, bodies, parent)
    return dialog.chosen() if dialog.exec() == QDialog.DialogCode.Accepted else None
