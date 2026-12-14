"""Flatten tests: the compositor's correctness rests entirely on these.

These were written before any viewer, so `save_flatten` could not be checked by
looking at it. Everything here is therefore asserted against independent
oracles written in this file: a per-pixel pure-Python loop that shares no code
with the numpy implementation, and (for RGBA) a cross-check against an
integer premultiplied "over", a deliberately different arithmetic convention.

Two further things this file pins that nothing else can:
- the single-visible-layer short-circuit is **byte-identical**, which is what
  makes the corpus gate meaningful (every corpus document is single-layer);
- the multiple-transparent-index case, where a `!= T` implementation is
  actively wrong: the test asserts both that the two paths agree and that a
  sentinel-only implementation would fail.

It also asserts the import discipline directly rather than relying on the
headless-import guard, which cannot see a core -> io dependency.
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daubed.core import blend as blend_module
from daubed.core import flatten as flatten_module
from daubed.core import layer_tree as layer_tree_module
from daubed.core.blend import blend_separable
from daubed.core.flatten import (
    flatten_indices,
    flatten_rgba,
    opaque_mask_via_lut,
    opaque_mask_via_sentinel,
)
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer
from daubed.core.palette import Palette

# ----------------------------------------------------------------------
# Independent oracles: pure Python, per pixel, sharing no code with the
# numpy implementation under test.
# ----------------------------------------------------------------------


def oracle_flatten_indices(layers, size, palette, rect):
    """Topmost visible layer whose index is not fully transparent wins."""
    alphas = [int(a) for a in palette.alphas]

    def is_opaque(index):
        return index < len(alphas) and alphas[index] != 0

    base = palette.transparent_index
    base = 0 if base is None else base
    out = np.full((rect.h, rect.w), base, dtype=np.uint8)
    for row in range(rect.h):
        for col in range(rect.w):
            for layer in layers:
                if not layer.visible:
                    continue
                value = int(layer.pixels[rect.y + row, rect.x + col])
                if is_opaque(value):
                    out[row, col] = value
    return out


def _oracle_soft_light_d(cb):
    """The soft-light helper D(Cb). Piecewise at Cb = 0.25. Soft light is the
    only mode that branches on the *backdrop* as well as on the source, and
    that inner branch is the one an implementation forgets."""
    if cb <= 0.25:
        return ((16.0 * cb - 12.0) * cb + 4.0) * cb
    return math.sqrt(cb)


def _oracle_hard_light(cb, cs):
    """Multiply below Cs = 0.5, screen above it."""
    if cs <= 0.5:
        return cb * (2.0 * cs)
    d = 2.0 * cs - 1.0
    return cb + d - cb * d


def oracle_blend(mode, cb, cs):
    """B(Cb, Cs) for one channel, backdrop and source both straight in 0..1.

    Typed from the spec text, per channel, deliberately as a chain of
    conditionals rather than a table. It shares no code with `core.blend`:
    importing that module's function table here would make every comparison
    below a tautology, and the argument-swap defect it is meant to catch is
    exactly the kind that survives a shared implementation.
    """
    if mode is BlendMode.NORMAL:
        return cs
    if mode is BlendMode.MULTIPLY:
        return cb * cs
    if mode is BlendMode.SCREEN:
        return cb + cs - cb * cs
    if mode is BlendMode.OVERLAY:
        # Hard light with the arguments swapped. Getting this the wrong way
        # round is the classic defect in this code, and it is invisible
        # whenever the two layers happen to be identical.
        return _oracle_hard_light(cs, cb)
    if mode is BlendMode.DARKEN:
        return min(cb, cs)
    if mode is BlendMode.LIGHTEN:
        return max(cb, cs)
    # Dodge's "Cb = 0" and burn's "Cb = 1" mean "rounds there as a uint8".
    if mode is BlendMode.COLOR_DODGE:
        if cb < 0.5 / 255.0:
            return 0.0
        if cs == 1.0:
            return 1.0
        return min(1.0, cb / (1.0 - cs))
    if mode is BlendMode.COLOR_BURN:
        if cb > 1.0 - 0.5 / 255.0:
            return 1.0
        if cs == 0.0:
            return 0.0
        return 1.0 - min(1.0, (1.0 - cb) / cs)
    if mode is BlendMode.HARD_LIGHT:
        return _oracle_hard_light(cb, cs)
    if mode is BlendMode.SOFT_LIGHT:
        if cs <= 0.5:
            return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
        return cb + (2.0 * cs - 1.0) * (_oracle_soft_light_d(cb) - cb)
    if mode is BlendMode.DIFFERENCE:
        return abs(cb - cs)
    if mode is BlendMode.EXCLUSION:
        return cb + cs - 2.0 * cb * cs
    raise AssertionError(f"the oracle has no definition for {mode}")


def oracle_flatten_rgba(layers, size, rect):
    """Straight-alpha 'over' with the blend step, one pixel at a time.

    Normal is branched rather than routed through `oracle_blend` returning Cs,
    for the same reason the implementation branches: with B the identity the
    blend step is algebraically a no-op but not a *floating-point* no-op, and
    the byte-identity assertions elsewhere in this file depend on it being one.
    """
    out = np.zeros((rect.h, rect.w, 4), dtype=np.uint8)
    for row in range(rect.h):
        for col in range(rect.w):
            dst = [0.0, 0.0, 0.0]
            dst_a = 0.0
            for layer in layers:
                if not layer.visible or layer.opacity == 0.0:
                    continue
                px = layer.pixels[rect.y + row, rect.x + col]
                sa = (int(px[3]) / 255.0) * layer.opacity
                inv = 1.0 - sa
                for i in range(3):
                    cs = int(px[i]) / 255.0
                    if layer.blend_mode is BlendMode.NORMAL:
                        blended = cs
                    else:
                        # Unpremultiply the backdrop to get Cb. Where the
                        # backdrop is empty its colour is meaningless *and*
                        # the blend term carries a factor of that same zero,
                        # so any finite stand-in gives the right answer,
                        # but 0/0 does not, and nan survives a clip.
                        cb = dst[i] / dst_a if dst_a > 0.0 else 0.0
                        blended = (1.0 - dst_a) * cs + dst_a * oracle_blend(
                            layer.blend_mode, cb, cs
                        )
                    dst[i] = sa * blended + dst[i] * inv
                # After the channels: Cb above is the backdrop as it was
                # *before* this layer.
                dst_a = sa + dst_a * inv
            if dst_a > 0.0:
                vals = [dst[0] / dst_a, dst[1] / dst_a, dst[2] / dst_a]
            else:
                vals = [0.0, 0.0, 0.0]
            for i, v in enumerate(vals):
                out[row, col, i] = int(round(min(max(v, 0.0), 1.0) * 255.0))
            out[row, col, 3] = int(round(min(max(dst_a, 0.0), 1.0) * 255.0))
    return out


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _palette(n=8, transparent=(0,), partial=None):
    rng = np.random.default_rng(7)
    rgb = bytes(rng.integers(0, 256, size=n * 3, dtype=np.uint8))
    alphas = [255] * n
    for i in transparent:
        alphas[i] = 0
    for i, a in (partial or {}).items():
        alphas[i] = a
    return Palette.from_rgb_bytes(rgb, bytes(alphas))


def _indexed_layer(h, w, seed, n=8, **kwargs):
    pixels = np.random.default_rng(seed).integers(0, n, size=(h, w), dtype=np.uint8)
    return Layer(pixels=pixels, **kwargs)


def _rgba_layer(h, w, seed, **kwargs):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    return Layer(pixels=pixels, **kwargs)


# ----------------------------------------------------------------------
# Import discipline
# ----------------------------------------------------------------------


#: The modules held to the discipline. `core.blend` joined when it was split
#: out of the compositor: a new module in `core/` is exempt from the rule by
#: accident unless it is named here, and nothing else would have noticed.
DISCIPLINED_MODULES = (flatten_module, blend_module, layer_tree_module)

FORBIDDEN_IMPORTS = ("daubed.io", "daubed.render", "daubed.core.document")


def imported_module_names(source: str) -> list[str]:
    """Every module name a source file imports.

    Parsed rather than grepped, so a module's own docstring naming the rule
    doesn't trip its own test, and so `import daubed.io` is caught as well as
    `from daubed.io import ...`.
    """
    tree = ast.parse(source)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def forbidden_imports_in(source: str) -> list[str]:
    return [
        name
        for name in imported_module_names(source)
        if any(name.startswith(bad) for bad in FORBIDDEN_IMPORTS)
    ]


@pytest.mark.parametrize(
    "module", DISCIPLINED_MODULES, ids=lambda m: m.__name__
)
def test_the_compositor_modules_import_neither_io_nor_render(module):
    """Asserted here directly: the headless-import guard checks for PyQt5, so
    it cannot see a core -> io or core -> render dependency creeping in."""
    source = Path(module.__file__).read_text()
    assert forbidden_imports_in(source) == []


def test_the_import_scan_would_notice_a_violation():
    """The positive control. A scan that silently matched nothing would pass
    the test above forever, and the change that added a module to the list is
    exactly when that goes unnoticed."""
    assert forbidden_imports_in("from daubed.io import png_doc") == ["daubed.io"]
    assert forbidden_imports_in("import daubed.render.compositor") == [
        "daubed.render.compositor"
    ]
    allowed = "import numpy\nfrom daubed.core.layer import Layer"
    assert forbidden_imports_in(allowed) == []


@pytest.mark.parametrize(
    "module_name",
    [module.__name__ for module in DISCIPLINED_MODULES],
)
def test_importing_a_compositor_module_does_not_pull_in_render_or_io(module_name):
    """The runtime half of the rule above, checked in a **subprocess**.

    This used to be a scan of this process's own sys.modules, which was only
    ever meaningful while `daubed/render/` was empty stubs that nothing
    imported. Once they were filled in, any earlier test in the session
    importing `daubed.render` made the check fail regardless of what
    core.flatten does: it was measuring test ordering, not import discipline.

    A clean interpreter measures the real invariant: importing these must not
    transitively drag in the Qt-dependent half of the program. That is what
    keeps the fidelity suite runnable headless.
    """
    leaked = _leaked_after_importing(module_name)
    assert not leaked, f"importing {module_name} pulled in {leaked}"


def test_the_subprocess_check_would_notice_a_violation():
    """The positive control for the runtime half: a module that *does* import
    the Qt side must be reported, or the check above proves nothing."""
    leaked = _leaked_after_importing("daubed.ui.layers_panel")
    assert "PyQt5" in leaked or any(n.startswith("PyQt5") for n in leaked)


def _leaked_after_importing(module_name: str) -> list[str]:
    program = (
        f"import sys; import {module_name}; "
        "leaked = sorted(n for n in sys.modules "
        "if n.startswith(('daubed.render', 'daubed.io', 'daubed.ui', 'PyQt5'))); "
        "print(','.join(leaked))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stderr
    return [name for name in result.stdout.strip().split(",") if name]


# ----------------------------------------------------------------------
# Indexed
# ----------------------------------------------------------------------


def test_indexed_matches_the_per_pixel_oracle_on_random_stacks():
    size = Size(8, 8)
    palette = _palette()
    layers = [_indexed_layer(8, 8, seed=i) for i in range(3)]
    rect = Rect.from_size(size)
    got = flatten_indices(layers, size, palette, rect)
    assert np.array_equal(got, oracle_flatten_indices(layers, size, palette, rect))


def test_indexed_skips_a_hidden_middle_layer():
    size = Size(8, 8)
    palette = _palette()
    layers = [
        _indexed_layer(8, 8, seed=1),
        _indexed_layer(8, 8, seed=2, visible=False),
        _indexed_layer(8, 8, seed=3),
    ]
    rect = Rect.from_size(size)
    got = flatten_indices(layers, size, palette, rect)
    assert np.array_equal(got, oracle_flatten_indices(layers, size, palette, rect))
    # And it genuinely differs from the same stack with that layer shown.
    layers[1].set_visible(True)
    assert not np.array_equal(got, flatten_indices(layers, size, palette, rect))


def test_two_transparent_indices_both_paths_agree_and_sentinel_alone_would_fail():
    """The real files with two zero-alpha indices. A `!= T`
    implementation renders index 1 as an opaque black hole."""
    palette = _palette(n=8, transparent=(0, 1))
    assert palette.transparent_indices == (0, 1)

    size = Size(6, 6)
    bottom = Layer(pixels=np.full((6, 6), 5, dtype=np.uint8))
    top = Layer(pixels=np.full((6, 6), 1, dtype=np.uint8))  # transparent index 1
    layers = [bottom, top]
    rect = Rect.from_size(size)

    correct = flatten_indices(layers, size, palette, rect)
    assert np.array_equal(correct, oracle_flatten_indices(layers, size, palette, rect))
    # Index 1 is transparent, so the bottom layer shows through everywhere.
    assert (correct == 5).all()

    # Both code paths must agree; with two transparent indices the caller must
    # not take the sentinel path, and the flag makes no difference either way.
    forced_lut = flatten_indices(
        layers, size, palette, rect, use_sentinel_fast_path=False
    )
    assert np.array_equal(correct, forced_lut)

    # A sentinel-only implementation, spelled out, gets it wrong. This is
    # what the LUT is protecting against.
    naive = np.full((6, 6), 5, dtype=np.uint8)
    np.copyto(naive, top.pixels, where=opaque_mask_via_sentinel(top.pixels, 0))
    assert not np.array_equal(naive, correct)


def test_single_transparent_index_sentinel_and_lut_paths_agree():
    palette = _palette(n=8, transparent=(3,))
    size = Size(8, 8)
    layers = [_indexed_layer(8, 8, seed=i) for i in range(3)]
    rect = Rect.from_size(size)

    fast = flatten_indices(layers, size, palette, rect, use_sentinel_fast_path=True)
    slow = flatten_indices(layers, size, palette, rect, use_sentinel_fast_path=False)
    assert np.array_equal(fast, slow)
    assert np.array_equal(fast, oracle_flatten_indices(layers, size, palette, rect))


def test_opaque_mask_helpers_agree_when_there_is_one_transparent_index():
    palette = _palette(n=8, transparent=(3,))
    indices = np.arange(8, dtype=np.uint8).reshape(2, 4)
    assert np.array_equal(
        opaque_mask_via_lut(indices, palette),
        opaque_mask_via_sentinel(indices, 3),
    )


def test_partial_alpha_indices_occlude():
    """Partial alpha is a colour property, not a stacking one: index 4 at
    alpha 128 still hides what is beneath it."""
    palette = _palette(n=8, transparent=(0,), partial={4: 128})
    size = Size(4, 4)
    layers = [
        Layer(pixels=np.full((4, 4), 6, dtype=np.uint8)),
        Layer(pixels=np.full((4, 4), 4, dtype=np.uint8)),
    ]
    got = flatten_indices(layers, size, palette, Rect.from_size(size))
    assert (got == 4).all()


def test_all_hidden_falls_back_to_the_transparent_index():
    palette = _palette(n=8, transparent=(2,))
    size = Size(4, 4)
    layers = [_indexed_layer(4, 4, seed=1, visible=False)]
    got = flatten_indices(layers, size, palette, Rect.from_size(size))
    assert (got == 2).all()


def test_all_hidden_with_no_transparent_index_falls_back_to_zero():
    palette = _palette(n=8, transparent=())
    assert palette.transparent_index is None
    size = Size(4, 4)
    layers = [_indexed_layer(4, 4, seed=1, visible=False)]
    got = flatten_indices(layers, size, palette, Rect.from_size(size))
    assert (got == 0).all()


def test_locked_layers_still_composite():
    """Locked means 'not editable', not 'hidden'."""
    palette = _palette(n=8, transparent=(0,))
    size = Size(4, 4)
    layers = [
        Layer(pixels=np.full((4, 4), 5, dtype=np.uint8)),
        Layer(pixels=np.full((4, 4), 6, dtype=np.uint8), locked=True),
    ]
    got = flatten_indices(layers, size, palette, Rect.from_size(size))
    assert (got == 6).all()


def test_out_of_range_index_neither_raises_nor_occludes():
    palette = _palette(n=5, transparent=(0,))
    size = Size(3, 3)
    layers = [
        Layer(pixels=np.full((3, 3), 2, dtype=np.uint8)),
        Layer(pixels=np.full((3, 3), 200, dtype=np.uint8)),  # past the palette
    ]
    got = flatten_indices(
        layers, size, palette, Rect.from_size(size), use_sentinel_fast_path=False
    )
    assert (got == 2).all()


# ----------------------------------------------------------------------
# The short-circuit: the gate-critical case
# ----------------------------------------------------------------------


def test_single_visible_layer_is_byte_identical_indexed():
    palette = _palette(n=8, transparent=(0,))
    size = Size(8, 8)
    layer = _indexed_layer(8, 8, seed=11)
    got = flatten_indices([layer], size, palette, Rect.from_size(size))
    assert got.tobytes() == layer.pixels.tobytes()


def test_single_visible_layer_is_byte_identical_rgba():
    """Straight-alpha compositing is not exactly idempotent through a float
    round trip, so this has to be a deliberate short-circuit."""
    size = Size(8, 8)
    layer = _rgba_layer(8, 8, seed=12)
    got = flatten_rgba([layer], size, Rect.from_size(size))
    assert got.tobytes() == layer.pixels.tobytes()


def test_short_circuit_ignores_hidden_layers_around_the_visible_one():
    size = Size(6, 6)
    visible = _rgba_layer(6, 6, seed=13)
    layers = [
        _rgba_layer(6, 6, seed=14, visible=False),
        visible,
        _rgba_layer(6, 6, seed=15, visible=False),
    ]
    got = flatten_rgba(layers, size, Rect.from_size(size))
    assert got.tobytes() == visible.pixels.tobytes()


def test_short_circuit_does_not_apply_when_the_layer_is_not_plain():
    size = Size(4, 4)
    layer = _rgba_layer(4, 4, seed=16, opacity=0.5)
    got = flatten_rgba([layer], size, Rect.from_size(size))
    assert got.tobytes() != layer.pixels.tobytes()
    assert np.array_equal(got, oracle_flatten_rgba([layer], size, Rect.from_size(size)))


# ----------------------------------------------------------------------
# RGBA
# ----------------------------------------------------------------------


@pytest.mark.parametrize("opacity", [0.0, 0.5, 1.0])
def test_rgba_matches_the_per_pixel_oracle_at_each_opacity(opacity):
    size = Size(8, 8)
    layers = [
        _rgba_layer(8, 8, seed=20),
        _rgba_layer(8, 8, seed=21, opacity=opacity),
    ]
    rect = Rect.from_size(size)
    got = flatten_rgba(layers, size, rect)
    assert np.array_equal(got, oracle_flatten_rgba(layers, size, rect))


def test_rgba_all_hidden_is_transparent_black():
    size = Size(4, 4)
    layers = [_rgba_layer(4, 4, seed=22, visible=False)]
    got = flatten_rgba(layers, size, Rect.from_size(size))
    assert (got == 0).all()


def test_rgba_fully_transparent_source_leaves_the_layer_below_untouched():
    size = Size(4, 4)
    bottom = _rgba_layer(4, 4, seed=23)
    bottom.pixels[:, :, 3] = 255
    clear = Layer(pixels=np.zeros((4, 4, 4), dtype=np.uint8))
    got = flatten_rgba([bottom, clear], size, Rect.from_size(size))
    assert np.array_equal(got, bottom.pixels)


# ----------------------------------------------------------------------
# Blend modes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda m: m.value)
def test_every_blend_mode_matches_the_per_pixel_oracle(mode):
    """This file's central check: all twelve, over a randomised three-layer
    stack with partial alpha throughout, against an oracle written from the
    spec rather than from the implementation.

    Exact equality on uint8 output, not a tolerance. A boundary case that
    disagrees by one is a finding about the arithmetic, not a number to widen.
    """
    size = Size(8, 8)
    rect = Rect.from_size(size)
    layers = [
        _rgba_layer(8, 8, seed=60),
        _rgba_layer(8, 8, seed=61, blend_mode=mode),
        _rgba_layer(8, 8, seed=62, blend_mode=mode, opacity=0.6),
    ]
    got = flatten_rgba(layers, size, rect)
    assert np.array_equal(got, oracle_flatten_rgba(layers, size, rect))


def _one_pixel(g: int, alpha: int, opacity: float = 1.0, mode=BlendMode.NORMAL) -> Layer:
    pixels = np.array([[[0, g, 0, alpha]]], dtype=np.uint8)
    return Layer(pixels=pixels, name=f"g{g}", opacity=opacity, blend_mode=mode)


def test_a_residue_below_half_a_step_counts_as_the_edge_for_dodge_and_burn():
    """Burn to black over a 0.999-opacity backdrop leaves G at 5/255 * 0.001,
    invisible, yet exactly nonzero: white Dodge over it must stay black, not
    jump to white. Burn over the mirror residue near 1 must stay white."""
    size = Size(1, 1)
    near_black = [
        _one_pixel(150, 255, opacity=0.999),
        _one_pixel(5, 255, mode=BlendMode.COLOR_BURN),
        _one_pixel(255, 255, mode=BlendMode.COLOR_DODGE),
    ]
    near_white = [
        _one_pixel(105, 255, opacity=0.999),
        _one_pixel(250, 255, mode=BlendMode.COLOR_DODGE),
        _one_pixel(0, 255, mode=BlendMode.COLOR_BURN),
    ]
    assert flatten_rgba(near_black[:2], size)[0, 0, 1] == 0
    assert flatten_rgba(near_black, size)[0, 0, 1] == 0
    assert flatten_rgba(near_white[:2], size)[0, 0, 1] == 255
    assert flatten_rgba(near_white, size)[0, 0, 1] == 255
    for layers in (near_black, near_white):
        assert np.array_equal(
            flatten_rgba(layers, size), oracle_flatten_rgba(layers, size, Rect.from_size(size))
        )


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda m: m.value)
def test_a_blend_mode_over_an_empty_backdrop_equals_normal(mode):
    """`Cb = Pb / ab` is 0/0 over the whole rect for the first non-Normal layer
    in a stack, which is every stack's first layer, and every transparent
    region of every sprite.

    **`np.errstate(all="raise")` is the load-bearing line here**, not the
    equality below it. Without the guarded divisor in `flatten_rgba`, `Pb / ab`
    at `ab == 0` is `0/0`: numpy would raise here, and in normal use would
    quietly produce nan, which survives `np.clip` and lands in the output as
    garbage rather than collapsing to the Normal answer.

    Compared against the **oracle**, not against a Normal-mode flatten of the
    same layer: the oracle has no plain-layer short-circuit, so it is both the
    independent reference and the one that actually exercises the arithmetic. A
    Normal flatten of a single opaque layer returns its pixels verbatim via the
    short-circuit and would agree for the wrong reason, and only for seeds
    with no zero-alpha pixels, since those differ between the two paths.
    """
    size = Size(6, 6)
    rect = Rect.from_size(size)
    blended = _rgba_layer(6, 6, seed=63, blend_mode=mode)

    with np.errstate(all="raise"):
        got = flatten_rgba([blended], size, rect)

    assert np.array_equal(got, oracle_flatten_rgba([blended], size, rect))


def test_the_blend_table_covers_every_mode_the_enum_declares():
    """A mode added to the enum and forgotten in the table would surface as a
    ValueError from inside a Qt paint(), where the traceback goes to stderr."""
    cb = np.array([[0.25]])
    cs = np.array([[0.75]])
    for mode in BlendMode:
        result = blend_separable(mode, cb, cs)
        assert result.shape == cb.shape
        assert np.isfinite(result).all()


def test_an_unknown_blend_mode_is_refused_by_name():
    with pytest.raises(ValueError, match="not a separable blend mode"):
        blend_separable("multiply", np.array([[0.5]]), np.array([[0.5]]))


def test_normal_returns_a_copy_rather_than_aliasing_its_input():
    """Eleven modes return fresh arrays; if the twelfth handed back `cs`
    itself, a caller writing into the result would corrupt the layer it came
    from, and only for that one mode."""
    cs = np.array([[0.5]])
    result = blend_separable(BlendMode.NORMAL, np.array([[0.25]]), cs)
    assert np.array_equal(result, cs)
    assert result is not cs


def test_overlay_and_hard_light_differ_when_the_layers_differ():
    """They are the same function with the arguments swapped, so they agree
    exactly wherever Cb == Cs, which is precisely what duplicating a layer
    produces. Any test built on a duplicate would let the swap through."""
    cb = np.array([[0.2, 0.8, 0.3]])
    cs = np.array([[0.7, 0.1, 0.9]])
    overlay = blend_separable(BlendMode.OVERLAY, cb, cs)
    hard_light = blend_separable(BlendMode.HARD_LIGHT, cb, cs)
    assert not np.allclose(overlay, hard_light)

    # And where the two are equal, they collapse to the same function.
    same = np.array([[0.2, 0.8, 0.3]])
    assert np.allclose(
        blend_separable(BlendMode.OVERLAY, same, same),
        blend_separable(BlendMode.HARD_LIGHT, same, same),
    )


def test_the_oracle_catches_an_overlay_hard_light_argument_swap(monkeypatch):
    """**The negative control, and the point of writing the oracle first.**

    Without it, "the oracle agrees with the implementation" is equally
    consistent with both being right and with both sharing a mistake. Here the
    classic defect in exactly this code is injected, and the oracle must reject
    it, over a randomised stack, because Cb == Cs hides the swap entirely.
    """
    from daubed.core import blend as blend_module

    size = Size(8, 8)
    rect = Rect.from_size(size)
    for mode in (BlendMode.OVERLAY, BlendMode.HARD_LIGHT):
        layers = [
            _rgba_layer(8, 8, seed=64),
            _rgba_layer(8, 8, seed=65, blend_mode=mode),
        ]
        expected = oracle_flatten_rgba(layers, size, rect)
        assert np.array_equal(flatten_rgba(layers, size, rect), expected)

        swapped = dict(blend_module._SEPARABLE)
        swapped[BlendMode.OVERLAY] = blend_module._hard_light
        swapped[BlendMode.HARD_LIGHT] = blend_module._overlay
        monkeypatch.setattr(blend_module, "_SEPARABLE", swapped)
        assert not np.array_equal(flatten_rgba(layers, size, rect), expected)
        monkeypatch.undo()


@pytest.mark.parametrize(
    "mode, cb, cs, expected",
    [
        # Colour dodge: Cb = 0 wins over Cs = 1, so both together give 0.
        (BlendMode.COLOR_DODGE, 0.0, 0.5, 0.0),
        (BlendMode.COLOR_DODGE, 0.5, 1.0, 1.0),
        (BlendMode.COLOR_DODGE, 0.0, 1.0, 0.0),
        (BlendMode.COLOR_DODGE, 0.25, 0.5, 0.5),
        # Colour burn mirrors it: Cb = 1 wins over Cs = 0.
        (BlendMode.COLOR_BURN, 1.0, 0.5, 1.0),
        (BlendMode.COLOR_BURN, 0.5, 0.0, 0.0),
        (BlendMode.COLOR_BURN, 1.0, 0.0, 1.0),
        (BlendMode.COLOR_BURN, 0.5, 0.5, 0.0),
        # Either side of half a uint8 step from the edge: below it Cb counts as
        # 0 (dodge) or 1 (burn), at it the formula applies.
        (BlendMode.COLOR_DODGE, 0.4 / 255.0, 1.0, 0.0),
        (BlendMode.COLOR_DODGE, 0.5 / 255.0, 1.0, 1.0),
        (BlendMode.COLOR_DODGE, 0.4 / 255.0, 0.5, 0.0),
        (BlendMode.COLOR_BURN, 1.0 - 0.4 / 255.0, 0.0, 1.0),
        (BlendMode.COLOR_BURN, 1.0 - 0.5 / 255.0, 0.0, 0.0),
        # Hard light exactly at the Cs = 0.5 branch: the multiply side.
        (BlendMode.HARD_LIGHT, 0.4, 0.5, 0.4),
        # Soft light's inner branch, exactly at Cb = 0.25. Both sides of D
        # give 0.5 there: the polynomial evaluates to 0.5 and so does
        # sqrt(0.25), which is what makes it a boundary rather than a
        # discontinuity, and why picking the wrong side of `<=` is invisible.
        # At Cs = 1 the result is D(Cb) exactly.
        (BlendMode.SOFT_LIGHT, 0.25, 1.0, 0.5),
        # Cs = 0.5 is the outer branch's own boundary, where the correction
        # term is zeroed and the backdrop passes through untouched.
        (BlendMode.SOFT_LIGHT, 0.25, 0.5, 0.25),
        (BlendMode.SOFT_LIGHT, 0.5, 0.5, 0.5),
    ],
)
def test_the_piecewise_boundaries_land_on_the_documented_side(mode, cb, cs, expected):
    """Driven straight into `blend_separable`, because these boundaries are
    **unreachable through a layer stack**: 0.5 is 127.5/255 and 0.25 is
    63.75/255, and neither is a uint8 value. A test that only composited
    images would never evaluate the branch it claims to cover.
    """
    got = blend_separable(mode, np.array([[cb]]), np.array([[cs]]))
    assert got == pytest.approx(expected)
    assert got == pytest.approx(oracle_blend(mode, cb, cs))


def test_soft_lights_inner_branch_is_continuous_across_its_boundary():
    """D(Cb) is piecewise at 0.25 and the two pieces meet there, so `<` versus
    `<=` cannot be caught by evaluating the boundary alone, only by
    approaching it from both sides."""
    below = blend_separable(
        BlendMode.SOFT_LIGHT, np.array([[0.25 - 1e-9]]), np.array([[1.0]])
    )
    at = blend_separable(BlendMode.SOFT_LIGHT, np.array([[0.25]]), np.array([[1.0]]))
    above = blend_separable(
        BlendMode.SOFT_LIGHT, np.array([[0.25 + 1e-9]]), np.array([[1.0]])
    )
    assert below == pytest.approx(at, abs=1e-8)
    assert above == pytest.approx(at, abs=1e-8)
    assert at == pytest.approx(0.5)


@pytest.mark.parametrize("mode", list(BlendMode), ids=lambda m: m.value)
def test_no_blend_mode_evaluates_an_invalid_operation(mode):
    """The guarded divisions are guarded with `where=`, not masked afterwards.
    Masking still evaluates the division first, and numpy warns, from inside
    a Qt paint(), to a stderr nobody reads."""
    values = np.linspace(0.0, 1.0, 21)
    cb, cs = np.meshgrid(values, values)
    with np.errstate(all="raise"):
        got = blend_separable(mode, cb, cs)
    assert np.isfinite(got).all()
    assert (got >= -1e-12).all() and (got <= 1.0 + 1e-12).all()


def test_a_blend_mode_composites_a_rect_the_same_as_the_whole_canvas():
    """All eleven are per-pixel, which is what lets the compositor repaint a
    dirty rect rather than the document. Asserted rather than assumed."""
    size = Size(10, 10)
    layers = [
        _rgba_layer(10, 10, seed=66),
        _rgba_layer(10, 10, seed=67, blend_mode=BlendMode.OVERLAY),
        _rgba_layer(10, 10, seed=68, blend_mode=BlendMode.SOFT_LIGHT, opacity=0.4),
    ]
    rect = Rect(2, 3, 5, 4)
    full = flatten_rgba(layers, size, None)
    assert np.array_equal(flatten_rgba(layers, size, rect), full[rect.slices()])


def test_opacity_scales_coverage_and_never_the_blend_inputs():
    """A half-opaque Multiply must fade towards the backdrop, not towards
    black. Feeding opacity into Cs is the natural mistake: the accumulator is
    premultiplied, so a premultiplied Cs is right there to reach for, and it
    darkens the picture in a way that reads as 'blending is a bit strong'.
    """
    size = Size(1, 1)
    rect = Rect.from_size(size)
    backdrop = Layer(pixels=np.full((1, 1, 4), 255, dtype=np.uint8))
    top = Layer(
        pixels=np.full((1, 1, 4), 255, dtype=np.uint8),
        blend_mode=BlendMode.MULTIPLY,
        opacity=0.5,
    )
    # White over white, multiplied, is white at any opacity. Premultiplying Cs
    # by 0.5 would make B(1, 0.5) = 0.5 and the result mid-grey.
    got = flatten_rgba([backdrop, top], size, rect)
    assert np.array_equal(got, np.full((1, 1, 4), 255, dtype=np.uint8))


def test_a_hidden_non_normal_layer_contributes_nothing():
    """Its predecessor was named for a guard it never reached: its stack held
    exactly one visible plain layer, so it returned at the short-circuit before
    any blend-mode check ran, and would have passed against an implementation
    that ignored `visible` entirely.

    Two visible layers, so the short-circuit does not apply and the hidden
    layer is skipped by the compositing loop itself.
    """
    size = Size(4, 4)
    rect = Rect.from_size(size)
    bottom = _rgba_layer(4, 4, seed=26)
    top = _rgba_layer(4, 4, seed=28, opacity=0.5)
    hidden = _rgba_layer(4, 4, seed=27, blend_mode=BlendMode.SCREEN, visible=False)

    without = flatten_rgba([bottom, top], size, rect)
    with_hidden = flatten_rgba([bottom, hidden, top], size, rect)
    assert np.array_equal(without, with_hidden)

    # And it genuinely would have changed the result had it been shown.
    hidden.set_visible(True)
    assert not np.array_equal(
        without, flatten_rgba([bottom, hidden, top], size, rect)
    )


def _integer_premultiplied_over(premul_layers):
    """The cross-check's oracle: plain "over" of premultiplied RGBA8 layers,
    bottom first, in integer arithmetic with truncating division.

    Deliberately not `core/flatten.py`'s convention (float, straight alpha,
    round to nearest), so agreement within a small delta means the two agree
    structurally rather than by sharing a formula.
    """
    out = premul_layers[0].astype(np.uint16)
    for layer in premul_layers[1:]:
        src = layer.astype(np.uint16)
        out = src + (out * (255 - src[:, :, 3:4])) // 255
    return out.astype(np.uint8)


def test_rgba_cross_checks_against_an_integer_premultiplied_compositor():
    """Cross-check against `_integer_premultiplied_over`, which composites in
    *integer premultiplied* space with truncating division while this module
    works in float straight-alpha space with round-to-nearest.

    The two conventions cannot agree bit-for-bit; the point is that they agree
    to within a small, measured rounding delta rather than structurally. The
    tolerance below is the delta measured at this seed, not an aspiration.
    """
    rng = np.random.default_rng(99)
    h, w = 16, 16
    straight = []
    for i in range(3):
        px = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        if i == 0:
            px[:, :, 3] = 255  # an opaque background
        straight.append(px)

    # The oracle takes premultiplied layers; ours are straight. Convert at the boundary.
    premul = []
    for px in straight:
        a = px[:, :, 3].astype(np.uint16)
        rgb = ((px[:, :, :3].astype(np.uint16) * a[:, :, None]) // 255).astype(np.uint8)
        premul.append(np.dstack([rgb, px[:, :, 3]]))

    theirs = _integer_premultiplied_over(premul)

    layers = [Layer(pixels=px) for px in straight]
    ours_straight = flatten_rgba(layers, Size(w, h), Rect(0, 0, w, h))
    a = ours_straight[:, :, 3].astype(np.uint16)
    ours_premul = np.dstack(
        [
            ((ours_straight[:, :, :3].astype(np.uint16) * a[:, :, None]) // 255).astype(
                np.uint8
            ),
            ours_straight[:, :, 3],
        ]
    )

    delta = np.abs(ours_premul.astype(np.int16) - theirs.astype(np.int16))
    assert delta.max() <= 3, f"max channel delta {delta.max()} exceeds the measured 3"
    # Alpha is exact on both sides because the bottom layer is opaque.
    assert np.array_equal(ours_premul[:, :, 3], theirs[:, :, 3])


# ----------------------------------------------------------------------
# rect and out
# ----------------------------------------------------------------------


def test_rect_limited_flatten_equals_the_slice_of_a_full_flatten_indexed():
    palette = _palette(n=8, transparent=(0,))
    size = Size(10, 10)
    layers = [_indexed_layer(10, 10, seed=i) for i in range(3)]
    rect = Rect(2, 3, 5, 4)
    full = flatten_indices(layers, size, palette, None)
    got = flatten_indices(layers, size, palette, rect)
    assert np.array_equal(got, full[rect.slices()])


def test_rect_limited_flatten_equals_the_slice_of_a_full_flatten_rgba():
    size = Size(10, 10)
    layers = [_rgba_layer(10, 10, seed=i) for i in range(30, 33)]
    rect = Rect(1, 4, 6, 3)
    full = flatten_rgba(layers, size, None)
    assert np.array_equal(flatten_rgba(layers, size, rect), full[rect.slices()])


def test_out_is_rect_shaped_written_in_place_and_returned():
    palette = _palette(n=8, transparent=(0,))
    size = Size(10, 10)
    layers = [_indexed_layer(10, 10, seed=i) for i in range(2)]
    rect = Rect(3, 3, 4, 2)

    out = np.zeros((rect.h, rect.w), dtype=np.uint8)
    returned = flatten_indices(layers, size, palette, rect, out)
    assert returned is out
    assert np.array_equal(out, flatten_indices(layers, size, palette, rect))

    out_rgba = np.zeros((rect.h, rect.w, 4), dtype=np.uint8)
    rgba_layers = [_rgba_layer(10, 10, seed=i) for i in range(40, 42)]
    returned_rgba = flatten_rgba(rgba_layers, size, rect, out_rgba)
    assert returned_rgba is out_rgba


def test_out_is_also_written_in_place_on_the_short_circuit_path():
    palette = _palette(n=8, transparent=(0,))
    size = Size(6, 6)
    layer = _indexed_layer(6, 6, seed=50)
    rect = Rect(1, 1, 3, 3)
    out = np.zeros((3, 3), dtype=np.uint8)
    returned = flatten_indices([layer], size, palette, rect, out)
    assert returned is out
    assert np.array_equal(out, layer.pixels[rect.slices()])


def test_canvas_shaped_out_is_rejected_with_a_message_that_says_why():
    palette = _palette(n=8, transparent=(0,))
    size = Size(10, 10)
    layers = [_indexed_layer(10, 10, seed=1)]
    with pytest.raises(ValueError, match="rect-shaped"):
        flatten_indices(
            layers, size, palette, Rect(0, 0, 4, 4), np.zeros((10, 10), dtype=np.uint8)
        )


def test_a_rect_outside_the_canvas_is_rejected():
    palette = _palette(n=8, transparent=(0,))
    size = Size(8, 8)
    layers = [_indexed_layer(8, 8, seed=1)]
    with pytest.raises(ValueError, match="not contained"):
        flatten_indices(layers, size, palette, Rect(6, 6, 8, 8))


def test_a_layer_whose_size_disagrees_with_the_canvas_is_rejected():
    palette = _palette(n=8, transparent=(0,))
    layers = [_indexed_layer(4, 4, seed=1)]
    with pytest.raises(ValueError, match="canvas is"):
        flatten_indices(layers, Size(8, 8), palette, None)


@given(
    x=st.integers(min_value=0, max_value=7),
    y=st.integers(min_value=0, max_value=7),
    w=st.integers(min_value=0, max_value=8),
    h=st.integers(min_value=0, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=30, deadline=None)
def test_property_flatten_of_a_rect_equals_the_rect_of_a_full_flatten(x, y, w, h, seed):
    size = Size(8, 8)
    rect = Rect(x, y, w, h).intersect(Rect.from_size(size))
    palette = _palette(n=8, transparent=(0,))
    rng = np.random.default_rng(seed)
    layers = [
        Layer(pixels=rng.integers(0, 8, size=(8, 8), dtype=np.uint8)) for _ in range(3)
    ]
    full = flatten_indices(layers, size, palette, None)
    got = flatten_indices(layers, size, palette, rect)
    assert np.array_equal(got, full[rect.slices()])
