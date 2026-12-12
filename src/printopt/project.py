"""What the user sets up on a part, and saving it as a project file (.printopt, JSON).

Supports are shared by every load case; each load case has its own loads. Smooth and
keep-in faces apply to the whole part, and so do infill areas (your own walls and infill
within some mm of some faces). Units: forces in N or kg, torque in N·m or as
kg on a lever, lengths in mm.

While the app runs, items point at features by index. Project files describe each
feature instead (kind, a point on it, area, size), so a project still fits after the
part is re-exported from Fusion and its faces come out in a different order.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import Feature, Part, direction_name, format_number
from .infill import SOLID, SPOT_START, SPOT_START_RANGE, SolidSpots, custom_option, infill_option, known_infill

G = 9.80665  # m/s^2, to turn kg into N

DEFAULT_SAFETY_FACTOR = 2.0
# PLA slowly sags (creeps) under a load that's always on. With the default factor of 2 this
# means using at most a third of its strength, a common rule of thumb for plastics.
CONSTANT_LOAD_FACTOR = 1.5
# A load that hits suddenly (a drop, a knock) briefly pushes about twice as hard as the same
# load set down gently.
SHOCK_FACTOR = 2.0
DEFAULT_KEEP_IN_MM = 2.0
# An infill area (Zone "infill"): how far into the part it reaches from its faces, its walls
# and its infill, to start with, and the range of each.
DEFAULT_AREA_MM = 5.0
DEFAULT_AREA_WALLS = 4
DEFAULT_AREA_PERCENT = 40
AREA_MM = (1.0, 50.0)
AREA_WALLS = (1, 10)
AREA_PERCENT = (10, 100)

FILE_SUFFIX = ".printopt"
FILE_FORMAT = "printopt-project"
FILE_VERSION = 1

AXES = {
    "+X": (1, 0, 0), "-X": (-1, 0, 0),
    "+Y": (0, 1, 0), "-Y": (0, -1, 0),
    "+Z": (0, 0, 1), "-Z": (0, 0, -1),
}
FORCE_DIRECTIONS = ["down", "into", "out", *AXES]
BOLT_DIRECTIONS = ["down", *AXES, "axis", "-axis"]
UP_AXES = ["+Z", "+Y"]

SUPPORT_KINDS = {"fixed": "Fixed", "bolted": "Bolted hole", "rests": "Rests against"}
LOAD_KINDS = {"force": "Force", "bolt": "Bolt load", "torque": "Torque"}
ZONE_KINDS = {"smooth": "Smooth", "keep_in": "Keep-in", "infill": "Infill area"}
DETAIL_LEVELS = {"draft": "Draft", "fine": "Fine"}  # how fine the analysis voxels are
GOALS = {"lightest": "Lightest that holds", "strongest": "Strongest for a weight"}
DEFAULT_KEEP_PERCENT = 40.0  # strongest for a weight: how much of the plastic to keep
# How far past vertical a surface may lean before it needs supports, degrees. Bambu's PLA
# Basic sheet says 55° at most.
DEFAULT_OVERHANG = 45.0
OVERHANG_RANGE = (30.0, 55.0)


@dataclass
class Support:
    kind: str                  # "fixed", "bolted" or "rests" (see SUPPORT_KINDS)
    features: list[int]
    tool_access: bool = True   # bolted: keep room for the bolt head and a hex key


@dataclass
class Load:
    kind: str                  # "force", "bolt" or "torque"
    features: list[int]
    amount: float = 5.0
    unit: str = "kg"           # force and bolt: "kg" or "N". torque: "N·m", or "kg" on a lever
    direction: str = "down"    # force: FORCE_DIRECTIONS, bolt: BOLT_DIRECTIONS
    lever_cm: float = 10.0     # torque given as kg on a lever this long
    reverse: bool = False      # torque: twist the other way
    tool_access: bool = True   # bolt: keep room for the bolt head and a hex key

    @property
    def newtons(self) -> float:
        """Force and bolt loads: total force in N."""
        return self.amount * G if self.unit == "kg" else self.amount

    @property
    def newton_meters(self) -> float:
        """Torque in N·m."""
        return self.amount * G * self.lever_cm / 100 if self.unit == "kg" else self.amount


@dataclass
class LoadCase:
    name: str
    loads: list[Load] = field(default_factory=list)
    constant: bool = False     # always on, so PLA creep matters
    shock: bool = False        # hits suddenly


@dataclass
class Zone:
    kind: str                  # "smooth", "keep_in" or "infill"
    features: list[int]
    thickness: float = DEFAULT_KEEP_IN_MM  # keep-in: mm of material kept under the faces; infill: how far in it reaches
    # An infill area: its own walls and infill (whole percent), printed within `thickness` mm
    # of its faces, when the part is printed with walls and infill (infill.InfillArea).
    walls: int = DEFAULT_AREA_WALLS
    percent: int = DEFAULT_AREA_PERCENT

    @staticmethod
    def area(features: list[int]) -> Zone:
        """A new infill area on these faces."""
        return Zone("infill", list(features), DEFAULT_AREA_MM)


@dataclass
class Setup:
    supports: list[Support] = field(default_factory=list)
    cases: list[LoadCase] = field(default_factory=lambda: [LoadCase("Load case 1")])
    zones: list[Zone] = field(default_factory=list)
    safety_factor: float = DEFAULT_SAFETY_FACTOR
    up_axis: str = "+Z"
    material: str = "Bambu PLA Basic"
    # Which way is up on the printer, as a direction in the model. None: the model's own up.
    print_up: tuple[float, float, float] | None = None
    detail: str = "draft"
    goal: str = "lightest"     # what the optimizer aims for, see GOALS
    keep_percent: float = DEFAULT_KEEP_PERCENT  # strongest for a weight: % of the part's plastic
    overhang_limit: float = DEFAULT_OVERHANG    # degrees past vertical before supports are needed
    infill: str = SOLID        # walls and infill to print with: a key of infill.OPTIONS, or your own (infill.custom_key)
    # With walls and infill: spots where the infill prints solid too (Bambu Studio modifiers).
    # They're made for one print direction and setup (analysis.solid_spots), but stay put
    # when those change, like the infill picked.
    solid_spots: SolidSpots | None = None
    # Your own walls and infill (infill.custom_key), one at a time. It's kept while another is
    # picked, for the Infill setting to list and Compare walls and infill to add. When `infill`
    # is your own, it's this.
    custom_infill: str | None = None
    # The least infill (%) a spot gets when Compare walls and infill looks for them: one that
    # needs only a little more than the rest gets this (infill.spot_levels).
    spot_percent: int = SPOT_START

    def print_up_vector(self) -> np.ndarray:
        if self.print_up is None:
            return self.up_vector()
        v = np.asarray(self.print_up, dtype=float)
        return v / np.linalg.norm(v)

    def spots(self) -> SolidSpots | None:
        """The solid spots it prints with: none when it prints solid anyway."""
        return None if infill_option(self.infill).solid else self.solid_spots

    def infill_areas(self) -> list[Zone]:
        """Your own infill areas it prints with: none when it prints solid anyway."""
        return [] if infill_option(self.infill).solid else [z for z in self.zones if z.kind == "infill"]

    def case_safety_factor(self, case: LoadCase) -> float:
        factor = self.safety_factor
        if case.constant:
            factor *= CONSTANT_LOAD_FACTOR
        if case.shock:
            factor *= SHOCK_FACTOR
        return factor

    def up_vector(self) -> np.ndarray:
        return np.array(AXES[self.up_axis], dtype=float)

    def new_case_name(self) -> str:
        names = {c.name for c in self.cases}
        n = len(self.cases) + 1
        while f"Load case {n}" in names:
            n += 1
        return f"Load case {n}"

    def problems(self, part: Part) -> list[str]:
        """Things to fix before the part can be analysed."""
        found = []
        if not self.supports:
            found.append("No supports yet. Add a fixed face, a bolted hole or a face it rests against.")
        for case in self.cases:
            if not case.loads:
                found.append(f"“{case.name}” has no loads yet.")
            for load in case.loads:
                if load.amount <= 0:
                    found.append(f"A {LOAD_KINDS[load.kind].lower()} in “{case.name}” is zero.")
        held = {f for s in self.supports for f in s.features}
        loaded = {f for c in self.cases for load in c.loads for f in load.features}
        for f in sorted(held & loaded):
            found.append(f"{part.features[f].label} is both held and loaded, so that load does nothing.")
        return found

    def tips(self, part: Part) -> list[str]:
        """Ways to make the setup more like how the part is really mounted. Unlike problems,
        the part can be analysed without them."""
        holes = [part.features[i] for s in self.supports if s.kind == "bolted" for i in s.features
                 if part.features[i].kind == "hole" and part.features[i].axial_range is not None]
        rigid = [hole.index for hole in holes if not bolt_hold(part, self, hole).clamped]
        if not rigid:
            return []
        if not any(s.kind == "rests" for s in self.supports):
            return ["Tip: mark the face the part sits against as “Rests against”. "
                    "Then the bolts clamp it there, like a real mount."]
        verb, pronoun = ("isn't", "it's") if len(rigid) == 1 else ("aren't", "they're")
        return [f"Tip: {feature_list(rigid, part)} {verb} on a face the part rests against, "
                f"so {pronoun} held rigidly at both ends."]

    def smooth_faces(self, part: Part) -> list[int]:
        """The CAD faces (indices into part.faces) of the features marked smooth."""
        features = {i for zone in self.zones if zone.kind == "smooth" for i in zone.features}
        return sorted({face for i in features if 0 <= i < len(part.features) for face in part.features[i].faces})


# ------------------------------------------------------------------ rules

def can_add(kind: str, features: list[int], part: Part) -> tuple[bool, str]:
    """Whether an item of `kind` can be made from the selected features, and if not, why."""
    if not features:
        return False, "Select one or more faces first."
    kinds = [part.features[i].kind for i in features]
    if kind == "bolted" and any(k != "hole" for k in kinds):
        return False, "Select only holes."
    if kind == "bolt" and (len(features) != 1 or kinds[0] != "hole"):
        return False, "Select exactly one hole."
    if kind == "torque" and (len(features) != 1 or kinds[0] not in ("hole", "pin", "flat")):
        return False, "Select one hole, pin or flat face."
    return True, ""


@dataclass
class BoltHold:
    """Where a bolted hole holds the part, see bolt_hold."""
    heads: list[float]  # ends under a bolt head or washer, as positions along the hole's axis
    wall: bool          # the hole wall is held too
    clamped: bool       # bolted to a face the part rests against


def bolt_hold(part: Part, setup: Setup, hole: Feature) -> BoltHold:
    """Where a bolted hole holds the part.

    With one end on a face the part rests against, the bolt clamps the part to it: only the
    other end, under the bolt head, is held, and the wall is free, since a bolt has some room
    in its hole. If that end is closed (a blind hole, say with a threaded insert), the bolt
    grips the wall instead. With neither end on such a face, the hole is held as if bolted to
    something rigid: the wall and the rings at both ends."""
    ends = [float(e) for e in hole.axial_range]
    resting = {f for s in setup.supports if s.kind == "rests" for f in s.features}
    if not resting:
        return BoltHold(ends, True, False)
    mesh = part.mesh
    rel = mesh.points - hole.axis_point
    t = rel @ hole.axis_dir
    radial = np.linalg.norm(rel - np.outer(t, hole.axis_dir), axis=1)
    r = hole.diameter / 2
    tolerance = 1e-3 * float(np.linalg.norm(part.size)) + 1e-6
    slack = max(tolerance, 0.05 * r)  # the diameter of a hole in an STL file is a fit
    owner = part.feature_of_triangle()
    rims = []  # the other features that meet the hole's rim, at each end
    for end in ends:
        rim = (np.abs(t - end) <= tolerance) & (np.abs(radial - r) <= slack)
        rims.append(set(owner[rim[mesh.triangles].any(axis=1)].tolist()) - {hole.index})
    resting_end = [bool(rim & resting) for rim in rims]
    if not any(resting_end):
        return BoltHold(ends, True, False)

    def reaches_out(features: set[int]) -> bool:
        """Whether these faces reach out past the rim, giving a bolt head something to press on."""
        corners = np.unique(mesh.triangles[np.isin(owner, list(features))])
        return bool(np.any(radial[corners] > r + slack))

    heads = [end for end, rim, rests in zip(ends, rims, resting_end) if not rests and rim and reaches_out(rim)]
    return BoltHold(heads, not heads, True)


def load_direction(load: Load, part: Part, setup: Setup) -> np.ndarray | None:
    """Direction of a force or bolt load as a unit vector. None for 'into' and 'out of the
    face', which follow each face's own normal."""
    d = load.direction
    if d == "down":
        return -setup.up_vector()
    if d in AXES:
        return np.array(AXES[d], dtype=float)
    if d in ("axis", "-axis"):
        axis = part.features[load.features[0]].axis_dir
        return axis.copy() if d == "axis" else -axis
    return None


def torque_axis(load: Load, part: Part) -> np.ndarray:
    """Unit axis of a torque. Positive twist follows the right-hand rule around it."""
    feature = part.features[load.features[0]]
    axis = feature.axis_dir if feature.axis_dir is not None else feature.mean_normal
    return -axis if load.reverse else axis.copy()


def direction_label(direction: str, load: Load | None = None, part: Part | None = None) -> str:
    if direction in ("axis", "-axis") and load is not None and part is not None and load.features:
        axis = part.features[load.features[0]].axis_dir
        shown = direction_name(axis if direction == "axis" else -axis)
        return f"Along the hole ({shown})"
    return {
        "down": "Down",
        "into": "Into the face",
        "out": "Out of the face",
        "axis": "Along the hole",
        "-axis": "Along the hole, reversed",
    }.get(direction, direction)


# ------------------------------------------------------------------ describing items

def feature_list(features: list[int], part: Part, limit: int = 2) -> str:
    labels = [part.features[i].label for i in features]
    if len(labels) <= limit:
        return ", ".join(labels)
    return ", ".join(labels[:limit]) + f" +{len(labels) - limit} more"


def describe_support(support: Support, part: Part) -> str:
    return f"{SUPPORT_KINDS[support.kind]}: {feature_list(support.features, part)}"


def describe_load(load: Load, part: Part) -> str:
    if load.kind == "torque":
        if load.unit == "kg":
            amount = f"{format_number(load.amount)} kg on {format_number(load.lever_cm)} cm"
        else:
            amount = f"{format_number(load.amount)} N·m"
    else:
        amount = f"{format_number(load.amount)} {load.unit} {direction_label(load.direction, load, part).lower()}"
    return f"{LOAD_KINDS[load.kind]} {amount}: {feature_list(load.features, part)}"


def describe_zone(zone: Zone, part: Part) -> str:
    extra = f" {format_number(zone.thickness)} mm" if zone.kind == "keep_in" else ""
    if zone.kind == "infill":
        extra = f" {format_number(zone.thickness)} mm deep, {zone.walls} walls, {zone.percent}%"
    return f"{ZONE_KINDS[zone.kind]}{extra}: {feature_list(zone.features, part)}"


# ------------------------------------------------------------------ project files

def feature_ref(feature: Feature) -> dict:
    """A description of a feature that survives re-exporting the part."""
    return {
        "kind": feature.kind,
        "label": feature.label,
        "point": [round(float(v), 5) for v in feature.center],
        "area": round(float(feature.area), 5),
        "size": None if feature.diameter is None else round(float(feature.diameter), 5),
    }


def match_feature(ref: dict, part: Part) -> int | None:
    """Find the feature a reference describes: same kind and size, about the same area,
    and the closest point. None if nothing close enough is left in the part."""
    tolerance = max(0.05, 1e-3 * float(np.linalg.norm(part.size)))
    point = np.array(ref["point"], dtype=float)
    best, best_distance = None, tolerance
    for f in part.features:
        if f.kind != ref["kind"]:
            continue
        if ref.get("size") is not None and (f.diameter is None or abs(f.diameter - ref["size"]) > 1e-3):
            continue
        if abs(f.area - ref["area"]) > 0.02 * ref["area"] + 1e-6:
            continue
        distance = float(np.linalg.norm(f.center - point))
        if distance <= best_distance:
            best, best_distance = f.index, distance
    return best


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_project(path: str | Path, part: Part, setup: Setup, optimization: dict | None = None) -> None:
    """Save the setup, pointing to the part's file (and which part of it, if it holds several:
    part.body). `optimization` is an optimized
    result to keep with it (see optimize.result_record)."""
    path = Path(path)
    if part.source is None:
        raise ValueError("The part has no file to point to.")
    source = Path(part.source).resolve()
    try:
        relative = os.path.relpath(source, path.resolve().parent)
    except ValueError:  # on a different drive
        relative = None

    refs = lambda ids: [feature_ref(part.features[i]) for i in ids]  # noqa: E731
    data = {
        "format": FILE_FORMAT,
        "version": FILE_VERSION,
        "part": {
            "name": part.name,
            "file": relative or str(source),
            "file_absolute": str(source),
            "sha256": file_sha256(source),
            **({"body": part.body} if part.body else {}),
        },
        "settings": {
            "safety_factor": setup.safety_factor,
            "up_axis": setup.up_axis,
            "material": setup.material,
            "print_up": None if setup.print_up is None else [round(float(v), 6) for v in setup.print_up],
            "detail": setup.detail,
            "goal": setup.goal,
            "keep_percent": setup.keep_percent,
            "overhang_limit": setup.overhang_limit,
            "infill": setup.infill,
            "custom_infill": setup.custom_infill,
            "spot_percent": setup.spot_percent,
            "solid_spots": setup.spots().record() if setup.spots() is not None else None,
        },
        "supports": [
            {"kind": s.kind, "features": refs(s.features), "tool_access": s.tool_access}
            for s in setup.supports
        ],
        "cases": [
            {
                "name": c.name,
                "constant": c.constant,
                "shock": c.shock,
                "loads": [
                    {
                        "kind": load.kind, "features": refs(load.features), "amount": load.amount,
                        "unit": load.unit, "direction": load.direction, "lever_cm": load.lever_cm,
                        "reverse": load.reverse, "tool_access": load.tool_access,
                    }
                    for load in c.loads
                ],
            }
            for c in setup.cases
        ],
        "zones": [
            {"kind": z.kind, "features": refs(z.features), "thickness": z.thickness,
             **({"walls": z.walls, "percent": z.percent} if z.kind == "infill" else {})}
            for z in setup.zones
        ],
    }
    if optimization is not None:
        data["optimization"] = optimization
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class ProjectFile:
    data: dict
    part_path: Path | None  # the part's file, if it could be found


def read_project(path: str | Path) -> ProjectFile:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FILE_FORMAT:
        raise ValueError(f"{path.name} isn't a printopt project file.")
    if data.get("version", 0) > FILE_VERSION:
        raise ValueError(f"{path.name} was saved by a newer version of printopt.")
    part = data["part"]
    candidates = [path.parent / part["file"]]
    if part.get("file_absolute"):
        candidates.append(Path(part["file_absolute"]))
    found = next((c.resolve() for c in candidates if c.is_file()), None)
    return ProjectFile(data, found)


def saved_optimization(project: ProjectFile) -> dict | None:
    """The optimized result saved with the project (see optimize.result_record), unless the
    part file changed since: a changed part needs optimizing again."""
    record = project.data.get("optimization")
    saved = project.data["part"].get("sha256")
    if not isinstance(record, dict) or project.part_path is None or not saved:
        return None
    return record if file_sha256(project.part_path) == saved else None


def _within(value, limits: tuple, default):
    """A number read from a project file, or `default` if it isn't one within `limits`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not limits[0] <= value <= limits[1]:
        return default
    return value


def setup_from_project(project: ProjectFile, part: Part) -> tuple[Setup, list[str]]:
    """Rebuild the setup on a loaded part. Returns the setup and warnings about anything
    that couldn't be matched to the part."""
    data = project.data
    warnings: list[str] = []
    if project.part_path and data["part"].get("sha256") and file_sha256(project.part_path) != data["part"]["sha256"]:
        warnings.append("The part file changed since the project was saved. Faces were matched up again by position.")

    missing: list[str] = []

    def features(refs: list[dict]) -> list[int]:
        out = []
        for ref in refs:
            index = match_feature(ref, part)
            if index is None:
                missing.append(ref.get("label", ref["kind"]))
            elif index not in out:
                out.append(index)
        return out

    settings = data.get("settings", {})
    try:
        print_up = np.asarray(settings.get("print_up"), dtype=float)
        if print_up.shape != (3,) or not np.isfinite(print_up).all() or np.linalg.norm(print_up) < 1e-9:
            print_up = None
    except (TypeError, ValueError):
        print_up = None
    detail = settings.get("detail")
    if not (isinstance(detail, str) and detail in DETAIL_LEVELS):
        detail = "draft"
    goal = settings.get("goal")
    if not (isinstance(goal, str) and goal in GOALS):
        goal = "lightest"
    keep = settings.get("keep_percent", DEFAULT_KEEP_PERCENT)
    if isinstance(keep, bool) or not isinstance(keep, (int, float)) or not 1.0 <= keep <= 100.0:
        keep = DEFAULT_KEEP_PERCENT
    overhang = settings.get("overhang_limit", DEFAULT_OVERHANG)
    if (isinstance(overhang, bool) or not isinstance(overhang, (int, float))
            or not OVERHANG_RANGE[0] <= overhang <= OVERHANG_RANGE[1]):
        overhang = DEFAULT_OVERHANG
    infill = settings.get("infill")
    infill = infill_option(infill).key if known_infill(infill) else SOLID
    custom = custom_option(settings.get("custom_infill"))
    custom_infill = infill if custom_option(infill) is not None else custom.key if custom is not None else None
    spots = None
    if isinstance(settings.get("solid_spots"), dict) and not infill_option(infill).solid:
        spots = SolidSpots.from_record(settings["solid_spots"])
        if spots is None:
            warnings.append("The solid spots saved with the project couldn't be read, so they were left out.")
    setup = Setup(
        safety_factor=float(settings.get("safety_factor", DEFAULT_SAFETY_FACTOR)),
        up_axis=settings.get("up_axis", "+Z") if settings.get("up_axis") in UP_AXES else "+Z",
        material=settings.get("material", "Bambu PLA Basic"),
        print_up=None if print_up is None else tuple(float(v) for v in print_up),
        detail=detail,
        goal=goal,
        keep_percent=float(keep),
        overhang_limit=float(overhang),
        infill=infill,
        solid_spots=spots,
        custom_infill=custom_infill,
        spot_percent=int(_within(settings.get("spot_percent"), SPOT_START_RANGE, SPOT_START)),
        cases=[],
    )
    dropped = 0
    for s in data.get("supports", []):
        ids = features(s["features"])
        if ids:
            setup.supports.append(Support(s["kind"], ids, s.get("tool_access", True)))
        else:
            dropped += 1
    for c in data.get("cases", []):
        case = LoadCase(c["name"], constant=c.get("constant", False), shock=c.get("shock", False))
        for raw in c.get("loads", []):
            ids = features(raw["features"])
            if not ids:
                dropped += 1
                continue
            case.loads.append(Load(
                raw["kind"], ids, amount=raw.get("amount", 5.0), unit=raw.get("unit", "kg"),
                direction=raw.get("direction", "down"), lever_cm=raw.get("lever_cm", 10.0),
                reverse=raw.get("reverse", False), tool_access=raw.get("tool_access", True),
            ))
        setup.cases.append(case)
    if not setup.cases:
        setup.cases.append(LoadCase("Load case 1"))
    for z in data.get("zones", []):
        if z.get("kind") not in ZONE_KINDS:
            warnings.append(f"A surface of a kind this version doesn't know (“{z.get('kind')}”) was left out.")
            continue
        ids = features(z["features"])
        if not ids:
            dropped += 1
        elif z["kind"] == "infill":
            setup.zones.append(Zone("infill", ids, _within(z.get("thickness"), AREA_MM, DEFAULT_AREA_MM),
                                    int(_within(z.get("walls"), AREA_WALLS, DEFAULT_AREA_WALLS)),
                                    int(_within(z.get("percent"), AREA_PERCENT, DEFAULT_AREA_PERCENT))))
        else:
            setup.zones.append(Zone(z["kind"], ids, z.get("thickness", DEFAULT_KEEP_IN_MM)))

    if missing:
        warnings.append("Couldn't find these in the part any more: " + ", ".join(missing) + ".")
    if dropped:
        warnings.append(f"{dropped} item{'s' if dropped > 1 else ''} had no faces left and {'were' if dropped > 1 else 'was'} removed.")
    return setup, warnings
