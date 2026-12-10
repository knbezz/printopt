"""Sample parts for trying the app and for tests. All sizes in mm."""

from __future__ import annotations

from pathlib import Path


def bracket():
    """L-bracket: 60 x 40 x 5 base with two M5 holes, 45 mm upright with one M6 hole,
    and a 4 mm fillet in the inside corner."""
    from build123d import Align, Axis, Box, Cylinder, Pos, Rot

    corner = (Align.MIN, Align.CENTER, Align.MIN)
    body = (Box(60, 40, 5, align=corner) + Box(5, 40, 45, align=corner)).solids()[0]

    # Fillet the inside corner: the edge along Y at x = 5, z = 5.
    inside = [
        e for e in body.edges().filter_by(Axis.Y)
        if abs(e.center().X - 5) < 1e-6 and abs(e.center().Z - 5) < 1e-6
    ]
    body = body.fillet(4, inside)

    base_holes = [Pos(42, y, 0) * Cylinder(2.75, 30) for y in (-10, 10)]  # M5 clearance
    upright_hole = Pos(0, 0, 32) * Rot(0, 90, 0) * Cylinder(3.25, 30)    # M6 clearance
    for hole in [*base_holes, upright_hole]:
        body = body - hole
    return body


def clevis():
    """U-shaped clevis: a base with an M6 mounting hole and two arms with one
    8 mm pin hole going through both, so one hole is made of two faces."""
    from build123d import Align, Box, Cylinder, Pos, Rot

    bottom = (Align.CENTER, Align.CENTER, Align.MIN)
    body = Box(36, 30, 8, align=bottom)
    for x in (-15, 15):
        body = body + Pos(x, 0, 0) * Box(6, 30, 38, align=bottom)
    body = body - Pos(0, 0, 28) * Rot(0, 90, 0) * Cylinder(4, 60)  # pin hole through both arms
    body = body - Cylinder(3.25, 30)                                # mounting hole in the base
    return body


SAMPLES = {"bracket": bracket, "clevis": clevis}


def write_samples(folder: Path) -> list[Path]:
    """Write every sample as a STEP file into `folder`."""
    from build123d import export_step

    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, make in SAMPLES.items():
        path = folder / f"{name}.step"
        export_step(make(), str(path))
        written.append(path)
    return written


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples")
    for p in write_samples(target):
        print("wrote", p)
