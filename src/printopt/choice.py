"""Picking a print direction side by side. When the strongest way to print balances on an
edge or a corner, Find best direction shows it next to the strongest way standing on a
face, each on the plate as it'll print, and you pick one, as a chat app asks which of two
answers you prefer. The two views move together: turn one, and the other turns the same
way around its own plate, so both are seen from the same side of the printer."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import navigation as nav
from .geometry import Part
from .orientation import DirectionSearch, PrintDirection
from .setup_panel import MUTED
from .viewer import PartView


class DirectionChoice(QWidget):
    """Two print directions side by side, each in a 3D view of its own, with what it says
    about them and a button to print that way; "Keep as it is" under them. Whoever shows it
    fills the views (see views)."""
    picked = Signal(object)  # the PrintDirection picked
    kept = Signal()          # neither: the print direction stays as it is

    def __init__(self, parent=None):
        super().__init__(parent)
        self.search: DirectionSearch | None = None  # what it shows the choice from
        self.directions: list[PrintDirection] = []
        self.views: list[PartView] = []  # made the first time they're needed: each is a 3D view of its own
        self.titles: list[QLabel] = []
        self.details: list[QLabel] = []
        self.buttons: list[QPushButton] = []
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        heading = QLabel("Which way do you want to print it?")
        font = heading.font()
        font.setPointSizeF(font.pointSizeF() * 1.3)
        heading.setFont(font)
        layout.addWidget(heading)
        colors = QLabel("Printed solid, colored by how much of its strength it uses, as on the Print tab. "
                        "Turn one and the other turns along.")
        colors.setWordWrap(True)
        colors.setStyleSheet(f"color: {MUTED};")
        layout.addWidget(colors)
        self.columns = QHBoxLayout()
        layout.addLayout(self.columns, 1)
        self.keep_button = QPushButton("Keep as it is")
        self.keep_button.setToolTip("Print the way it's set now. The suggestions stay in the list on the Print tab.")
        self.keep_button.clicked.connect(lambda _checked=False: self.kept.emit())
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.keep_button)
        row.addStretch(1)
        layout.addLayout(row)

    def set_choice(self, part: Part, search: DirectionSearch, directions: list[PrintDirection], titles: list[str],
                   details: list[str], axes: list) -> None:
        """Show `directions` (two) with their `titles` and `details`, each view turned to its
        `axes` (see PartView.set_axes). Call home() once it's showing."""
        self._make_views()
        self.search, self.directions = search, list(directions)
        for i, view in enumerate(self.views):
            self.titles[i].setText(titles[i])
            self.details[i].setText(details[i])
            view.set_axes(axes[i], animate=False)
            if view.part is not part:
                view.show_part(part)

    def home(self) -> None:
        """Both views to the iso view, fitted to their size (only known once they show), and
        so seen from the same side."""
        for view in self.views:
            view.home()

    def _make_views(self) -> None:
        if self.views:
            return
        for i in range(2):
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            column = QVBoxLayout(card)
            title = QLabel()
            font = title.font()
            font.setBold(True)
            title.setFont(font)
            view = PartView(card)
            view.setMinimumSize(200, 200)
            view.legend = False  # no room: the line under the heading says what the colors are
            details = QLabel()
            details.setWordWrap(True)
            details.setStyleSheet(f"color: {MUTED};")
            button = QPushButton("Print this way")
            button.clicked.connect(lambda _checked=False, i=i: self.picked.emit(self.directions[i]))
            view.cameraMoved.connect(lambda i=i: self._follow(i))
            column.addWidget(title)
            column.addWidget(view, 1)
            column.addWidget(details)
            column.addWidget(button)
            self.columns.addWidget(card, 1)
            self.titles.append(title)
            self.details.append(details)
            self.buttons.append(button)
            self.views.append(view)

    def _follow(self, i: int) -> None:
        """View `i` moved: the other one turns the same, around its own plate."""
        if self._syncing or len(self.views) < 2:
            return
        source, target = self.views[i], self.views[1 - i]
        self._syncing = True
        try:
            target.set_camera(nav.carried(source.camera(), source.axes, target.axes, source.center()))
        finally:
            self._syncing = False

    def view_for(self, d: PrintDirection) -> PartView | None:
        """The view showing `d`."""
        return next((view for view, shown in zip(self.views, self.directions) if shown is d), None)

    def close_views(self) -> None:
        for view in self.views:
            view.close()
