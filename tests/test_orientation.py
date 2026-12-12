"""The print direction search: the directions tried, how the part prints each way (bridges
included), the ranking, and the whole search on the sample bracket."""

import copy
import itertools

import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Pos, Rot

from printopt import samples
from printopt.analysis import Stopped, check, run_analysis
from printopt.geometry import part_from_shape
from printopt.orientation import (
    APART, SAME, SHOWN, SMOOTH_OUT, TIE, TOO_BIG, WORTH_CHOOSING, DirectionSearch, PrintDirection, _fine_tuned,
    _ranked, candidate_directions, describe_direction, find_directions, printing_measures, search_signature,
    stands_on_a_face,
)
from printopt.project import Load, LoadCase, Setup, Support, Zone

BOTTOM = (Align.CENTER, Align.CENTER, Align.MIN)


@pytest.fixture(scope="module")
def block():
    return part_from_shape(Box(40, 20, 10), name="block")  # x -20..20, y -10..10, z -5..5


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def flat(part, normal, **at):
    """The flat face with this outward normal (and centre coordinates, if given)."""
    for f in part.features:
        if f.kind == "flat" and np.allclose(f.normal, normal) and all(
                abs(f.center["xyz".index(k)] - v) < 1e-6 for k, v in at.items()):
            return f.index
    raise LookupError(normal)


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


@pytest.fixture(scope="module")
def setup(bracket):
    """The bracket hanging a weight and getting knocked, with its outside face smooth."""
    h = holes(bracket)
    return Setup(
        supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
        cases=[
            LoadCase("Hanging weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")], constant=True),
            LoadCase("Knock", [Load("force", [flat(bracket, [1, 0, 0], x=5.0)], amount=2, unit="kg",
                                    direction="into")], shock=True),
        ],
        zones=[Zone("smooth", [flat(bracket, [-1, 0, 0])])],
    )


@pytest.fixture(scope="module")
def result(bracket, setup):
    return run_analysis(bracket, setup)


@pytest.fixture(scope="module")
def search(bracket, setup, result):
    return find_directions(bracket, setup, result)


def leaning(degrees, toward=(1.0, 0.0, 0.0)):
    """+Z tipped this far toward a side."""
    a = np.radians(degrees)
    return np.cos(a) * np.array([0.0, 0.0, 1.0]) + np.sin(a) * np.asarray(toward, dtype=float)


# ------------------------------------------------------------------ the directions tried

def test_each_flat_face_on_the_bed_and_directions_all_around(block):
    ups = candidate_directions(block)
    assert np.allclose(np.linalg.norm(ups, axis=1), 1.0)
    faces = [-np.asarray(f.normal) for f in block.features if f.kind == "flat"]
    assert len(faces) == 6 and np.allclose(ups[:6], faces)  # first, so they win over nearby ones
    cosines = ups @ ups.T
    np.fill_diagonal(cosines, -1.0)
    assert cosines.max() < np.cos(np.radians(SAME))  # no two the same
    assert 190 <= len(ups) <= 206
    anywhere = np.random.default_rng(3).normal(size=(5000, 3))
    anywhere /= np.linalg.norm(anywhere, axis=1, keepdims=True)
    gap = np.degrees(np.arccos(np.clip((anywhere @ ups.T).max(axis=1), -1.0, 1.0)))
    assert gap.max() < 12.0  # every direction is close to one that's tried


# ------------------------------------------------------------------ how it prints each way

def test_how_a_block_prints(block):
    on_its_bottom, on_its_end, on_an_edge = printing_measures(block, Setup(), [[0, 0, 1], [1, 0, 0], leaning(60)])
    assert on_its_bottom["height"] == pytest.approx(10.0) and on_its_bottom["base"] == pytest.approx(800.0)
    assert on_its_bottom["bed_face"] == flat(block, [0, 0, -1]) and on_its_bottom["supports"] == 0.0
    assert on_its_bottom["fits"] and not on_its_bottom["smooth_out"]
    assert on_its_end["height"] == pytest.approx(40.0) and on_its_end["base"] == pytest.approx(200.0)
    assert on_its_end["bed_face"] == flat(block, [-1, 0, 0]) and on_its_end["supports"] == 0.0
    # Balanced on an edge: nothing flat on the bed, and the -X end hangs over at 60°.
    a = np.radians(60)
    assert on_an_edge["height"] == pytest.approx(40 * np.sin(a) + 10 * np.cos(a))
    assert on_an_edge["base"] == 0.0 and on_an_edge["bed_face"] is None
    assert on_an_edge["supports"] == pytest.approx(200.0)


def test_a_bigger_overhang_limit_needs_fewer_supports(block):
    up = leaning(50)  # the -X end leans 50° past vertical
    at_45, = printing_measures(block, Setup(overhang_limit=45.0), [up])
    at_55, = printing_measures(block, Setup(overhang_limit=55.0), [up])
    assert at_45["supports"] == pytest.approx(200.0) and at_55["supports"] == 0.0


def test_a_smooth_face_must_not_hang_over(block):
    setup = Setup(zones=[Zone("smooth", [flat(block, [1, 0, 0])])])
    upright, hanging, lying_on_it = printing_measures(block, setup, [[0, 0, 1], leaning(60, (-1, 0, 0)), [-1, 0, 0]])
    assert not upright["smooth_out"] and hanging["smooth_out"]
    assert not lying_on_it["smooth_out"]  # on the bed it needs no supports


def test_a_part_too_big_for_the_printer():
    bar = part_from_shape(Box(400, 20, 10), name="bar")
    lying, standing, tilted = printing_measures(bar, Setup(), [[0, 0, 1], [1, 0, 0], leaning(35)])
    assert not lying["fits"] and not standing["fits"]
    assert tilted["fits"]  # sloping up at 35°, and corner to corner on the plate, it just fits


# ------------------------------------------------------------------ bridges

def table(gap):
    """Two legs 5 mm thick and 10 mm tall, `gap` mm apart, and a 5 mm top over them."""
    return part_from_shape(Box(gap + 10, 10, 15, align=BOTTOM) - Box(gap, 12, 10, align=BOTTOM), name="table")


@pytest.mark.parametrize("diameter, bridged", [(6.5, True), (24, True), (50, False)])
def test_the_top_of_a_hole_lying_sideways_is_a_bridge(diameter, bridged):
    """It leans past the overhang limit, but it closes over: no supports, unless the part
    leaning past the limit (about 70% of the hole's width at 45°) is longer than a bridge."""
    shape = Box(70, 20, 60, align=BOTTOM) - Pos(0, 0, 30) * Rot(90, 0, 0) * Cylinder(diameter / 2, 40)
    block = part_from_shape(shape, name="block")
    counted, = printing_measures(block, Setup(), [[0, 0, 1]])
    every_overhang, = printing_measures(block, Setup(), [[0, 0, 1]], bridge=0)
    assert every_overhang["supports"] > 0.3 * diameter * 20
    assert counted["supports"] == (0.0 if bridged else pytest.approx(every_overhang["supports"]))


@pytest.mark.parametrize("gap, bridged", [(20, True), (28, True), (32, False)])
def test_a_gap_between_two_walls_is_a_bridge_up_to_30_mm(gap, bridged):
    level, = printing_measures(table(gap), Setup(), [[0, 0, 1]])
    assert level["supports"] == (0.0 if bridged else pytest.approx(10.0 * gap))


def test_a_bridge_reaches_across_level():
    """Tilted across the gap, each layer of the top still reaches from leg to leg. Tilted along
    it, the top grows out from the lower leg layer by layer instead: an overhang. Either way
    the ends of the legs need supports, since it's balanced on their edges."""
    across, along = printing_measures(table(20), Setup(), [leaning(10, (0, 1, 0)), leaning(10)])
    legs = 2 * 5.0 * 10.0
    assert across["supports"] == pytest.approx(legs, abs=10.0)
    assert along["supports"] > legs + 0.75 * 200.0


def test_a_shelf_sloping_down_away_from_its_wall_still_needs_supports():
    """Looking level from under it, it meets its own underside further out: that's no wall."""
    corner = (Align.MIN, Align.CENTER, Align.MIN)
    shelf = part_from_shape(Box(5, 20, 30, align=corner) + Pos(5, 0, 26) * Box(20, 20, 4, align=corner), name="shelf")
    level, sloping = printing_measures(shelf, Setup(), [[0, 0, 1], leaning(10, (-1, 0, 0))])
    assert level["supports"] == pytest.approx(400.0)
    assert sloping["supports"] == pytest.approx(500.0)  # the wall's foot too, tipped onto its edge


def test_ledges_reaching_toward_each_other_still_need_supports():
    """Walls on both sides, but there's a slot in the ceiling: two ledges, not a bridge."""
    shape = (Box(30, 10, 15, align=BOTTOM) - Pos(0, 0, 2) * Box(20, 12, 8, align=BOTTOM)
             - Pos(0, 0, 9) * Box(8, 12, 8, align=BOTTOM))
    up, = printing_measures(part_from_shape(shape, name="channel"), Setup(), [[0, 0, 1]])
    assert up["supports"] == pytest.approx(2 * 6.0 * 10.0)


# ------------------------------------------------------------------ ranking

def direction(name, up, ratio, supports=0.0, height=10.0, base=800.0, ruled_out=""):
    """A made-up direction: needs 3×, holds `ratio` times that. The name goes in `case`."""
    up = np.asarray(up, dtype=float)
    return PrintDirection(up / np.linalg.norm(up), 3.0 * ratio, 3.0, name, supports, height, base,
                          0 if base else None, ruled_out)


def names(directions):
    return [d.case for d in directions]


def test_the_strongest_on_a_face_then_others_about_as_strong_that_print_more_easily(block):
    ranked = _ranked([
        direction("lots of supports", [0, 0, 1], 1.0, supports=500.0),
        direction("tall", [1, 0, 0], 0.95, height=40.0, base=900.0),
        direction("low", [0, 1, 0], 0.95, height=20.0, base=400.0),
        direction("on an edge", [1, 1, 1], 0.97, height=15.0, base=0.0),  # needs a brim and supports
        direction("weak", [0, 0, -1], 0.5),
        direction("left out", leaning(10), 1.2, ruled_out=SMOOTH_OUT),
    ], block, standing=100.0)
    assert names(ranked) == ["lots of supports", "low", "tall", "weak"]


def test_the_strongest_of_all_comes_next_and_is_yours_to_pick(block):
    """Balanced on an edge it needs a brim and supports to stay up: whether being stronger is
    worth that is up to you, when it's enough stronger to tell."""
    side = direction("on its side", [0, 1, 0], 1.0)

    def edge(ratio):
        return direction("on an edge", [1, 1, 1], ratio, height=15.0, base=0.0)

    for ratio, listed, choice in ((1.0005, ["on its side"], False),  # as strong
                                  (1.01, ["on its side", "on an edge"], False),  # too close to call
                                  (1.0 + 1.5 * WORTH_CHOOSING, ["on its side", "on an edge"], True)):
        directions = [side, edge(ratio)]
        search = DirectionSearch(_ranked(directions, block, standing=100.0), directions, "", standing=100.0)
        assert names(search.suggestions) == listed
        assert search.on_face is side and (search.overall is not None) == (len(listed) == 2)
        assert search.choice == ((side, search.overall) if choice else None)

    alone = [edge(1.0)]  # nothing stands on a face
    search = DirectionSearch(_ranked(alone, block, standing=100.0), alone, "", standing=100.0)
    assert names(search.suggestions) == ["on an edge"] and search.on_face is None and search.choice is None


def test_suggestions_are_apart(block):
    upright = direction("upright", [0, 0, 1], 1.0)
    assert names(_ranked([upright, direction("nearby", leaning(10), 1.0, height=9.0),
                          direction("further", leaning(30), 1.0, height=9.0)],
                         block, standing=100.0)) == ["upright", "further"]


def test_no_twins_and_nothing_worse_on_every_count(block):
    ranked = _ranked([
        direction("upright", [0, 0, 1], 1.0, base=800.0),
        direction("upside down", [0, 0, -1], 1.0, base=805.0),  # a symmetric part prints the same
        direction("worse", [1, 0, 0], 0.95, supports=300.0, height=40.0, base=200.0),
    ], block, standing=100.0)
    assert names(ranked) == ["upside down"]


def test_nothing_to_suggest_when_every_direction_is_left_out(block):
    assert _ranked([direction("too big", [0, 0, 1], 1.0, ruled_out=TOO_BIG)], block, standing=100.0) == []


def test_standing_on_a_face_or_balancing(block):
    assert stands_on_a_face(block, [0, 0, 1]) and stands_on_a_face(block, [-1, 0, 0])
    assert not stands_on_a_face(block, leaning(20)) and not stands_on_a_face(block, [1, 1, 1])


# ------------------------------------------------------------------ fine-tuning

def strongest_toward(target):
    """A made-up strength: one load case, strongest printed with `target` up."""
    def strength(ups):
        ratio = 2.0 + np.asarray(ups) @ target
        return ratio[:, None], ratio
    return strength


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def test_fine_tuning_finds_a_tilted_direction_as_it_is(block):
    target = leaning(23.4, (0.0, 1.0, 0.0))
    ups = candidate_directions(block)
    strength = strongest_toward(target)
    _holds, ratios = strength(ups)
    assert min(angle(up, target) for up in ups) > 1.0  # none of those tried is it
    tuned, holds = _fine_tuned(ups, ratios, strength, lambda up: True)
    best = tuned[np.argmax(holds[:, 0])]
    assert angle(best, target) < 0.3
    assert holds[:, 0] == pytest.approx(strength(tuned)[1])


def test_fine_tuning_stays_where_its_allowed(block):
    target = leaning(23.4, (0.0, 1.0, 0.0))

    def allowed(up):  # not within 10° of the strongest
        return angle(up, target) > 10.0

    ups = np.array([up for up in candidate_directions(block) if allowed(up)])
    strength = strongest_toward(target)
    tuned, holds = _fine_tuned(ups, strength(ups)[1], strength, allowed)
    assert all(allowed(up) for up in tuned)
    assert 10.0 < angle(tuned[np.argmax(holds[:, 0])], target) < 10.6  # as close as it may get


def test_fine_tuning_leaves_the_top_alone(block):
    up = np.array([0.0, 0.0, 1.0])
    strength = strongest_toward(up)
    tuned, holds = _fine_tuned(up[None], strength(up[None])[1], strength, lambda u: True)
    assert len(tuned) == 0 and len(holds) == 0  # already the strongest around: nothing new


# ------------------------------------------------------------------ words

@pytest.mark.parametrize("up, model_up, words", [
    ([0, 0, 1], "+Z", "+Z up (as modeled)"),
    ([0, 0, 1], "+Y", "+Z up"),
    ([0, -2, 0], "+Z", "−Y up"),
    (leaning(30, (-1, 0, 0)), "+Z", "+Z up, tilted 30° toward −X"),
    (leaning(40, (np.sqrt(0.5), np.sqrt(0.5), 0)), "+Z", "+Z up, tilted 40° toward +X and +Y"),
    ([1, 0.05, 0.9], None, "+X up, tilted 42° toward +Z"),
])
def test_words_for_a_direction(up, model_up, words):
    assert describe_direction(up, model_up) == words


# ------------------------------------------------------------------ the bracket

def test_the_bracket(bracket, setup, result, search):
    allowed = [d for d in search.directions if not d.ruled_out]
    assert 1 <= len(search.suggestions) <= SHOWN
    assert all(not d.ruled_out for d in search.suggestions)
    assert search.suggestions[0].ratio >= TIE * max(d.ratio for d in allowed)
    assert search.suggestions[0] is search.on_face
    assert all(search.stands(d) for d in search.suggestions if d is not search.overall)
    assert len(search.directions) >= len(candidate_directions(bracket))  # the fine-tuned ones besides
    for a, b in itertools.combinations(search.suggestions, 2):
        assert np.dot(a.up, b.up) < np.cos(np.radians(APART))
    for d in search.suggestions:  # the same numbers as the full check
        trial = copy.deepcopy(setup)
        trial.print_up = tuple(d.up)
        worst = min(check(result, bracket, trial), key=lambda c: c.holds / c.required)
        assert d.holds == pytest.approx(worst.holds, rel=1e-9) and d.required == worst.required
        assert d.case == worst.name
    assert search.left_out(TOO_BIG) == 0


def test_the_bracket_needs_no_supports_upright_or_on_its_side(bracket, search):
    """Only the tops of its holes lean past 45° those ways, and they're bridges."""
    ups = [[0, 0, 1], [0, 1, 0], [0, -1, 0]]
    for up in ups:
        assert next(d for d in search.directions if np.dot(d.up, up) > 0.999).supports == 0.0
    assert all(m["supports"] > 20.0 for m in printing_measures(bracket, Setup(), ups, bridge=0))


def test_the_bracket_never_hangs_its_smooth_face_over(search):
    # The smooth outside face points to -X: it hangs over when up leans more than 45° toward +X.
    for d in search.directions:
        if 0.75 < d.up[0] < 0.99:
            assert d.ruled_out == SMOOTH_OUT
        elif d.up[0] < 0.65:
            assert d.ruled_out == ""
    assert search.left_out(SMOOTH_OUT) > 0


def test_the_search_reports_progress_and_can_be_stopped(bracket, setup, result):
    seen = []
    find_directions(bracket, setup, result, progress=lambda text, fraction: seen.append(fraction))
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    with pytest.raises(Stopped):
        find_directions(bracket, setup, result, should_stop=lambda: True)


def test_what_the_suggestions_depend_on(setup):
    before = search_signature(setup)
    trial = copy.deepcopy(setup)
    trial.print_up = (1.0, 0.0, 0.0)
    assert search_signature(trial) == before  # the print direction is what they're for
    changes = [
        lambda s: setattr(s, "overhang_limit", 50.0),
        lambda s: setattr(s, "safety_factor", 3.0),
        lambda s: s.zones.clear(),
        lambda s: setattr(s.cases[0].loads[0], "amount", 4),
    ]
    for change in changes:
        trial = copy.deepcopy(setup)
        change(trial)
        assert search_signature(trial) != before
