"""`core/sprite_check.py`: the Sprite Check rules, their Fixes and the report.

Every picture is drawn once in logical codes and built twice: indexed, with
the transparent entry at index 5 and no ball shade on 5 (a fixture with the
transparent index at 0 lets a "writes index 0" bug pass), and truecolour.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.components import label_runs
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter, Cancelled, RecordingProgress
from daubed.core.sprite_check import (
    FLAT_MIN,
    LIST_CAP,
    NO_DOCUMENT_HEADLINE,
    NO_LAYER_HEADLINE,
    RULES,
    SKIPPED_NOTE,
    Severity,
    check,
    fix_description,
    fix_patch,
    flatness,
    prune_switches,
    read_switches,
)

# Logical codes, drawn once and mapped to either kind.
CLEAR, OUTLINE = 0, 1
SHADES = (2, 3, 4, 5, 6)  # dark to light
FUSE, SPARK, SPARK_HOT, HALF, OTHER = 7, 8, 9, 10, 11

#: Palette index of each logical code. Transparent is 5; no shade sits on it.
INDEX_OF = {CLEAR: 5, OUTLINE: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 6,
            FUSE: 7, SPARK: 8, SPARK_HOT: 9, HALF: 10, OTHER: 11}
ENTRIES = np.array([
    (24, 20, 37, 255),  # 0 outline
    (25, 60, 62, 255), (38, 92, 66, 255), (62, 137, 72, 255), (99, 199, 77, 255),  # 1-4 shades
    (0, 0, 0, 0),  # 5 transparent
    (190, 236, 128, 255),  # 6 highlight
    (139, 155, 180, 255),  # 7 fuse
    (247, 118, 34, 255), (254, 231, 97, 255),  # 8, 9 spark
    (200, 200, 200, 128),  # 10 half alpha
    (162, 38, 51, 255),  # 11 another colour
], dtype=np.uint8)
TRANSPARENT_INDEX = 5

KINDS = ("indexed", "truecolour")


def build(logical, kind, *, entries=ENTRIES, name="Sprite") -> Document:
    logical = np.asarray(logical, dtype=np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    for code, index in INDEX_OF.items():
        lut[code] = index
    indices = lut[logical]
    h, w = logical.shape
    if kind == "indexed":
        return Document(
            size=Size(w, h), kind=PixelKind.INDEX8,
            layers=[Layer(pixels=indices, name=name)],
            palette=Palette(entries=entries, trns_length=len(entries)),
        )
    rgba = np.ascontiguousarray(ENTRIES[indices])
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=rgba, name=name)])


def _erode4(m):
    p = np.pad(m, 1)
    return m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def ball(n=24):
    """A small shaded ball with an outline, a fuse and a spark; flat enough to pass the gate."""
    a = np.zeros((n, n), np.uint8)
    yy, xx = np.mgrid[0:n, 0:n]
    dx, dy, r = xx + 0.5 - 12.0, yy + 0.5 - 14.0, 8.3
    d2 = (dx * dx + dy * dy) / (r * r)
    inside = d2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - d2, 0, 1))
    light = np.array([-0.55, -0.60, 0.58])
    light = light / np.linalg.norm(light)
    lam = dx / r * light[0] + dy / r * light[1] + nz * light[2]
    a[inside] = np.array(SHADES)[np.digitize(lam, [0.05, 0.35, 0.62, 0.86])][inside]
    a[inside & ~_erode4(inside)] = OUTLINE
    # The fuse leaves the ball diagonally, so it is one piece only with diagonal links.
    for x, y in ((13, 5), (14, 4), (15, 3)):
        a[y, x] = FUSE
    for x, y in ((15, 2), (17, 2), (16, 1), (16, 3)):
        a[y, x] = SPARK
    a[2, 16] = SPARK_HOT
    return a


def planted_ball():
    """The ball with four planted mistakes, and where each is as `(x, y)`."""
    a = ball()
    a[16, 14] = SHADES[4]  # a highlight alone in a darker band
    a[13, 10] = CLEAR  # a see-through pixel inside the ball
    a[21, 21] = SHADES[2]  # a speck off the sprite
    corner = None
    for y in range(6, 14):  # thicken one diagonal step of the outline, upper right
        for x in range(12, 22):
            if a[y, x] in SHADES and a[y - 1, x] == OUTLINE and a[y, x + 1] == OUTLINE:
                a[y, x] = OUTLINE
                corner = (x, y)
                break
        if corner:
            break
    assert corner is not None
    # The step is now two corners, the planted one and the pixel above it.
    # Row order lists the upper.
    return a, {"stray": (21, 21), "pinholes": (10, 13), "orphans": (14, 16),
               "doubled_corners": (corner[0], corner[1] - 1)}


def where(result):
    return [tuple(int(v) for v in f.pixels[0]) for f in result.findings]


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


# Stray pixels, pinholes and semi-transparent pixels.


def test_the_clean_ball_reports_nothing_and_passes_the_gate(kind):
    report = check(build(ball(), kind))
    assert report.checked
    for result in report.results:
        assert result.enabled and not result.skipped, result.rule
        assert result.findings == () and result.total == 0 and result.note == "", result.rule
    assert report.headline == 'Layer "Sprite": no findings'


def test_the_planted_ball_reports_one_finding_per_planted_mistake(kind):
    logical, planted = planted_ball()
    report = check(build(logical, kind))
    for rule_id, at in planted.items():
        assert where(report.result(rule_id)) == [at], rule_id
    assert report.result("semi_transparent").findings == ()
    assert report.finding_count == 4
    assert report.headline == 'Layer "Sprite": 4 findings'


def test_messages_give_coordinates_as_the_status_bar_does(kind):
    logical, _ = planted_ball()
    report = check(build(logical, kind))
    messages = {r.rule: [f.message for f in r.findings] for r in report.results}
    assert messages["stray"] == ["1 pixel at 21, 21, apart from the sprite"]
    assert messages["pinholes"] == ["1 see-through pixel at 10, 13 inside the sprite"]
    assert messages["orphans"] == ["Pixel at 14, 16 matches none of its neighbours"]
    assert messages["doubled_corners"] == ["Corner at 15, 6 doubles a 1-pixel line"]
    finding = report.result("stray").findings[0]
    assert finding.rect == Rect(21, 21, 1, 1)
    assert finding.severity is Severity.WARNING


def test_six_specks_read_as_one_spatter_row_with_no_findings_and_no_fix(kind):
    a = ball()
    for x, y in ((1, 20), (3, 22), (22, 20), (22, 23), (2, 10), (22, 9)):
        a[y, x] = SHADES[1]
    report = check(build(a, kind))
    result = report.result("stray")
    assert result.findings == () and result.fixable == ()
    assert result.is_summary and result.total == 6
    assert result.note == "6 small pieces, which looks deliberate (spatter or sparks)"
    # The headline must not read clean while the row shows a count.
    assert report.headline == 'Layer "Sprite": no findings, 1 note'


def test_a_doubled_corner_at_the_layer_edge_says_why_it_has_no_fix(kind):
    a = np.zeros((7, 4), np.uint8)
    for x, y in ((0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (1, 5), (1, 6)):
        a[y, x] = OUTLINE
    (finding,) = check(build(a, kind)).result("doubled_corners").findings
    assert finding.rect == Rect(0, 3, 1, 1)
    assert finding.fix is None and "edge" in finding.tip


def test_two_small_pieces_and_nothing_bigger_are_not_strays(kind):
    a = np.zeros((10, 10), np.uint8)
    a[2, 2:4] = SHADES[0]  # 2 px
    a[6, 5:8] = SHADES[0]  # 3 px
    result = check(build(a, kind)).result("stray")
    assert result.findings == () and result.total == 0


def test_a_diagonal_chain_off_the_body_is_part_of_it(kind):
    a = np.zeros((20, 20), np.uint8)
    a[8:16, 8:16] = SHADES[0]
    for k in (1, 2, 3):  # three pixels running diagonally off the top-left corner
        a[8 - k, 8 - k] = SHADES[0]
    assert check(build(a, kind)).result("stray").findings == ()


def test_a_transparent_pixel_two_away_spoils_a_pinholes_surround(kind):
    a = np.zeros((14, 14), np.uint8)
    a[1:13, 1:13] = SHADES[2]
    a[7, 6] = CLEAR
    assert where(check(build(a, kind)).result("pinholes")) == [(6, 7)]
    # A notch from outside ending exactly 2 px above the hole: no longer a pinhole.
    a[1:6, 6] = CLEAR
    assert check(build(a, kind)).result("pinholes").findings == ()
    # Ending 3 px above, the 2 px surround is whole again.
    a[5, 6] = SHADES[2]
    assert where(check(build(a, kind)).result("pinholes")) == [(6, 7)]


def test_a_hole_too_near_the_edge_or_too_big_is_not_a_pinhole(kind):
    a = np.full((12, 12), SHADES[2], np.uint8)
    a[1, 6] = CLEAR  # its surround would leave the layer
    a[6:8, 3:6] = CLEAR  # 6 px
    assert check(build(a, kind)).result("pinholes").findings == ()


def test_a_partial_alpha_entry_or_pixel_is_semi_transparent(kind):
    a = ball()
    a[10:12, 3:5] = HALF  # one piece
    a[20, 22] = HALF  # another
    result = check(build(a, kind)).result("semi_transparent")
    assert where(result) == [(3, 10), (22, 20)]
    assert result.severity is Severity.INFO
    assert result.fixable == ()
    assert all("Alpha Threshold" in f.tip for f in result.findings)
    assert result.findings[0].message == "4 semi-transparent pixels at 3, 10"


def test_a_palette_with_no_alpha_0_entry_gives_strays_no_fix():
    entries = ENTRIES.copy()
    entries[TRANSPARENT_INDEX] = (0, 0, 0, 255)
    logical, _ = planted_ball()
    doc = build(logical, "indexed", entries=entries)
    # Background off the palette's end counts as transparent, so the ball still stands alone.
    doc.layers[0].pixels[doc.layers[0].pixels == TRANSPARENT_INDEX] = 200
    assert doc.palette.transparent_index is None
    result = check(doc).result("stray")
    assert where(result) == [(21, 21)]
    assert result.findings[0].fix is None
    assert "no see-through entry" in result.findings[0].tip
    assert fix_patch(doc, 0, result.findings) is None


def test_a_pinhole_ringed_by_two_colours_equally_has_no_fix(kind):
    a = np.zeros((11, 11), np.uint8)
    a[1:10, 1:10] = SHADES[1]
    a[1:10, 6:10] = SHADES[3]
    a[6:10, 5] = SHADES[3]
    a[5, 5] = CLEAR  # ring: four of each
    finding, = check(build(a, kind)).result("pinholes").findings
    assert finding.fix is None and finding.tip
    # One more of either colour in the ring settles it.
    a[6, 4] = SHADES[3]
    finding, = check(build(a, kind)).result("pinholes").findings
    assert finding.fix is not None


def test_a_stray_fix_writes_the_transparent_index_not_0():
    logical, _ = planted_ball()
    finding, = check(build(logical, "indexed")).result("stray").findings
    assert finding.fix == TRANSPARENT_INDEX


def _apply(doc, findings):
    rect, pixels = fix_patch(doc, 0, findings)
    commands.commit_pixel_rects(
        doc, [(0, rect, pixels)], description="Fix", checkpoint=lambda last: None
    )


@pytest.mark.parametrize("rule_id", ["stray", "pinholes", "orphans", "doubled_corners"])
def test_applying_a_rules_fix_patch_leaves_that_rule_clean(kind, rule_id):
    logical, _ = planted_ball()
    doc = build(logical, kind)
    report = check(doc)
    before = doc.layers[0].pixels.copy()
    fixing = report.result(rule_id).fixable
    assert fixing
    rect, pixels = fix_patch(doc, 0, fixing)
    changed = np.argwhere((pixels != before[rect.slices()]).reshape(rect.h, rect.w, -1).any(axis=2))
    assert len(changed) == sum(len(f.pixels) for f in fixing)
    _apply(doc, fixing)
    assert not report.is_current(doc)
    after = check(doc)
    assert after.result(rule_id).findings == ()
    assert after.finding_count == 3


def test_the_planted_fixes_restore_the_clean_ball(kind):
    logical, planted = planted_ball()
    doc = build(logical, kind)
    clean = build(ball(), kind).layers[0].pixels
    report = check(doc)
    _apply(doc, [f for r in report.results for f in r.fixable])
    assert check(doc).finding_count == 0
    # The orphan takes its neighbours' colour, and the doubled step loses its upper pixel
    # where the clean ball had the lower one: only those three may differ.
    x, y = planted["doubled_corners"]
    differ = np.argwhere((doc.layers[0].pixels != clean).reshape(24, 24, -1).any(axis=2))
    assert {(int(x), int(y)) for y, x in differ} <= {planted["orphans"], (x, y), (x, y + 1)}


# Switches.


def test_switch_pruning_keeps_only_the_diff_and_unknown_ids():
    stored = {"stray": True, "orphans": False, "doom_offsets": True, "pinholes": True}
    assert prune_switches(stored) == {"orphans": False, "doom_offsets": True}
    assert prune_switches({}) == {}


@pytest.mark.parametrize("stored", ["stray", None, 3, ["stray"], {"stray": "off"}, {1: True}])
def test_a_malformed_switch_store_reads_as_empty(stored):
    assert read_switches(stored) == {}


def test_a_well_formed_switch_store_reads_back_as_it_is():
    stored = {"orphans": False, "doom_offsets": True}
    assert read_switches(stored) == stored


def test_a_switched_off_rule_does_not_run(kind):
    logical, _ = planted_ball()
    report = check(build(logical, kind), enabled={"stray": False})
    result = report.result("stray")
    assert not result.enabled and result.findings == ()
    assert report.finding_count == 3


def test_every_rule_is_on_by_default_in_order():
    assert [r.id for r in RULES] == [
        "stray", "pinholes", "semi_transparent", "orphans", "doubled_corners",
    ]
    assert all(r.default_on for r in RULES)
    assert [r.fix is not None for r in RULES] == [True, True, False, True, True]


# The report.


def test_no_document_and_a_selected_group_are_reports_with_no_results(kind):
    report = check(None)
    assert not report.checked and report.results == () and report.headline == NO_DOCUMENT_HEADLINE
    doc = build(ball(), kind)
    group = LayerGroup(next_uid(), "Group")
    doc.layers[0].set_group(group.uid)
    doc.layer_groups = (group,)
    doc.active_group = group.uid
    report = check(doc)
    assert not report.checked and report.results == () and report.headline == NO_LAYER_HEADLINE
    assert not report.is_current(doc)
    # An explicit layer index checks that layer whatever is selected.
    assert check(doc, 0).checked


def test_a_hidden_layer_is_checked_and_says_so(kind):
    doc = build(ball(), kind)
    doc.layers[0].set_visible(False)
    report = check(doc)
    assert report.checked and report.headline == 'Layer "Sprite" (hidden): no findings'


def test_a_report_is_current_until_its_layer_palette_or_document_changes(kind):
    logical, _ = planted_ball()
    doc = build(logical, kind)
    report = check(doc)
    assert report.is_current(doc)
    assert report.layer_uid == doc.layers[0].uid and report.revision == doc.layers[0].revision
    assert report.document_id == id(doc) and report.layer_name == "Sprite"
    assert not report.is_current(build(logical, kind))
    assert not report.is_current(None)
    doc.layers[0].touch()
    assert not report.is_current(doc)
    if kind == "indexed":
        doc = build(logical, kind)
        report = check(doc)
        doc.palette = doc.palette.with_entry(11, (1, 2, 3, 255))
        assert not report.is_current(doc)


def test_a_layer_replaced_under_the_same_uid_at_revision_0_is_stale(kind):
    # A palette remap or reorder installs a replacement keeping the uid, at revision 0.
    doc = build(planted_ball()[0], kind)
    report = check(doc)
    layer = doc.layers[0]
    assert layer.revision == report.revision == 0
    doc.layers[0] = layer.replacement(build(ball(), kind).layers[0].pixels, keep_uid=True)
    assert doc.layers[0].uid == report.layer_uid and doc.layers[0].revision == 0
    assert not report.is_current(doc)


def test_a_rule_lists_at_most_the_cap_and_fix_all_still_reaches_every_finding(kind):
    a = np.full((3 * 16 + 4, 3 * 16 + 4), SHADES[2], np.uint8)
    for y in range(16):
        for x in range(16):
            a[3 + 3 * y, 3 + 3 * x] = CLEAR  # 256 one-pixel holes, 3 apart
    result = check(build(a, kind)).result("pinholes")
    assert len(result.findings) == result.total == 256
    assert len(result.listed) == LIST_CAP and result.unlisted == 256 - LIST_CAP
    assert result.more_line == f"...and {256 - LIST_CAP} more"
    assert len(result.fixable) == 256


def test_fix_descriptions():
    assert fix_description("stray", 1) == "Fix Stray Pixels"
    assert fix_description("pinholes", 3) == "Fix 3 Pinholes"


def test_progress_hears_each_rule_and_can_cancel(kind):
    doc = build(planted_ball()[0], kind)
    recorder = RecordingProgress()
    check(doc, progress=recorder)
    assert [note for _, _, note in recorder.calls][:5] == [r.label for r in RULES]
    with pytest.raises(Cancelled):
        check(doc, progress=CancelAfter(2))


# The flat-colour rules.


def box_outline(size=12, side=8):
    a = np.zeros((size, size), np.uint8)
    lo, hi = 2, 2 + side - 1
    a[lo, lo:hi + 1] = a[hi, lo:hi + 1] = OUTLINE
    a[lo:hi + 1, lo] = a[lo:hi + 1, hi] = OUTLINE
    return a


def test_a_hollow_box_outline_has_no_doubled_corners(kind):
    report = check(build(box_outline(), kind))
    result = report.result("doubled_corners")
    assert not result.skipped and result.findings == ()


def staircase(steps=8):
    """A 1:1 diagonal drawn with doubles: (k, k) and (k + 1, k) for each step."""
    a = np.zeros((steps + 4, steps + 4), np.uint8)
    for k in range(1, steps + 1):
        a[k, k] = OUTLINE
        if k < steps:
            a[k, k + 1] = OUTLINE
    return a


def test_a_doubled_staircase_reports_every_second_corner_and_fix_all_leaves_a_clean_diagonal(kind):
    doc = build(staircase(), kind)
    result = check(doc).result("doubled_corners")
    assert where(result) == [(k + 1, k) for k in range(1, 8)]
    assert len(result.fixable) == 7
    _apply(doc, result.fixable)
    after = check(doc)
    opaque = (doc.layers[0].pixels != TRANSPARENT_INDEX) if kind == "indexed" else (
        doc.layers[0].pixels[:, :, 3] > 0)
    expected = np.zeros_like(opaque)
    for k in range(1, 9):
        expected[k, k] = True
    assert np.array_equal(opaque, expected)
    ids, roots, _areas = label_runs(opaque, diagonal=True)
    assert np.unique(roots[ids[opaque]]).size == 1
    assert after.result("doubled_corners").findings == ()


def test_a_dither_inside_a_flat_sprite_is_checked_and_has_no_orphans(kind):
    a = np.zeros((34, 34), np.uint8)
    a[2:32, 2:32] = SHADES[1]
    yy, xx = np.mgrid[0:4, 0:4]
    a[14:18, 14:18] = np.where((yy + xx) % 2 == 0, SHADES[3], OTHER)
    doc = build(a, kind)
    report = check(doc)
    result = report.result("orphans")
    assert not result.skipped and result.findings == ()


def test_art_shaded_pixel_by_pixel_skips_the_flat_colour_rules(kind):
    rng = np.random.default_rng(7)
    a = np.zeros((20, 20), np.uint8)
    a[2:18, 2:18] = rng.choice([*SHADES, OTHER, FUSE], size=(16, 16))
    report = check(build(a, kind))
    for rule_id in ("orphans", "doubled_corners"):
        result = report.result(rule_id)
        assert result.skipped and result.note == SKIPPED_NOTE and result.findings == ()
    assert not report.result("stray").skipped


def test_the_gate_compares_shown_colours_not_indices():
    a = np.zeros((6, 6), np.uint8)
    a[1:5, 1:5] = np.where(np.indices((4, 4)).sum(axis=0) % 2 == 0, SHADES[0], OTHER)
    assert check(build(a, "indexed")).result("orphans").skipped
    # With the two entries the same RGBA, alternating them is one flat colour.
    entries = ENTRIES.copy()
    entries[INDEX_OF[OTHER]] = entries[INDEX_OF[SHADES[0]]]
    assert not check(build(a, "indexed", entries=entries)).result("orphans").skipped


def test_flatness_is_the_share_of_opaque_pixels_touching_their_own_colour():
    key = np.array([[1, 1, 2], [3, 0, 2], [4, 0, 0]], dtype=np.uint32)
    assert flatness(key, key != 0) == pytest.approx(4 / 6)
    assert flatness(np.zeros((2, 2), np.uint32), np.zeros((2, 2), bool)) == 1.0
    assert 0 < FLAT_MIN < 1
