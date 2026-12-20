"""Architecture + behaviour guard for the Puzzle Renderer Module.

Locks the contracts documented in CONTEXT.md "Puzzle Renderer":

- ``puxle.core.puzzle_base`` consumes ``attach_state_renderer`` from
  ``puxle.render``, not the removed ``add_img_parser`` alias from
  ``puxle.utils.util``.
- Migrated puzzle modules render directly with cv2 and no longer depend on
  the deleted ``Cv2Backend`` wrapper.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_MIGRATED_PUZZLES = (
    "slidepuzzle",
    "lightsout",
    "maze",
    "dotknot",
    "hanoi",
    "pancake",
    "topspin",
    "tsp",
    "rubikscube",
)


def _puzzle_base_source() -> str:
    base = Path(__file__).resolve().parents[1] / "puxle" / "core" / "puzzle_base.py"
    return base.read_text()


def _puzzle_module_source(name: str) -> str:
    path = Path(__file__).resolve().parents[1] / "puxle" / "puzzles" / f"{name}.py"
    return path.read_text()


def test_puzzle_base_imports_canonical_seam():
    source = _puzzle_base_source()
    assert "from puxle.render import attach_state_renderer" in source, (
        "puzzle_base.py must import from puxle.render, not puxle.utils.util."
    )


def test_puzzle_base_does_not_import_legacy_alias():
    source = _puzzle_base_source()
    assert "from puxle.utils.util import add_img_parser" not in source, (
        "puzzle_base.py must not import the legacy add_img_parser alias."
    )
    assert "add_img_parser(" not in source, (
        "puzzle_base.py must not call add_img_parser; use attach_state_renderer."
    )


def test_legacy_add_img_parser_alias_is_removed():
    util = importlib.import_module("puxle.utils.util")
    utils = importlib.import_module("puxle.utils")
    render = importlib.import_module("puxle.render")
    assert not hasattr(util, "add_img_parser")
    assert not hasattr(utils, "add_img_parser")
    assert hasattr(render, "attach_state_renderer")


def test_render_module_attach_state_renderer_attaches_img_method():
    render = importlib.import_module("puxle.render")

    def fake_imgfunc(state, **kwargs):
        return np.zeros((1, 1, 3), dtype=np.uint8)

    class _StubCls:
        pass

    out = render.attach_state_renderer(_StubCls, fake_imgfunc)
    assert out is _StubCls, (
        "attach_state_renderer should return the class for chaining."
    )
    assert hasattr(_StubCls, "img")


def test_render_module_exposes_only_canonical_helpers():
    """Author: tinker495.

    Why: Locks the generalized ``puxle.render`` public surface
    (``attach_state_renderer``, ``normalize_rgb_image``, ``img_to_colored_str``)
    while continuing to prevent reintroduction of the deleted ``Cv2Backend``.
    """
    render = importlib.import_module("puxle.render")
    assert render.__all__ == [
        "attach_state_renderer",
        "normalize_rgb_image",
        "img_to_colored_str",
    ]
    assert not hasattr(render, "Cv2Backend")


def test_normalize_rgb_image_enforces_host_uint8_and_optional_resize():
    """Author: tinker495.

    Why: Ensures ``normalize_rgb_image`` always produces a host NumPy ``uint8``
    ``(H, W, 3)`` RGB frame (converting float ``[0, 1]`` and JAX arrays),
    supports ``size=(width, height)`` resizing, and rejects invalid shapes or
    non-positive target dimensions loudly.
    """
    from puxle.render import normalize_rgb_image

    float_frame = jnp.array([[[0.0, 0.5, 1.0], [1.0, 0.0, 0.25]]], dtype=jnp.float32)
    out = normalize_rgb_image(float_frame)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.uint8
    assert out.shape == (1, 2, 3)
    assert out[0, 0].tolist() == [0, 128, 255]
    assert out[0, 1].tolist() == [255, 0, 64]

    resized = normalize_rgb_image(out, size=(6, 4))
    assert resized.shape == (4, 6, 3)
    assert resized.dtype == np.uint8

    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        normalize_rgb_image(np.zeros((2, 2, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="positive"):
        normalize_rgb_image(out, size=(0, 4))


def test_img_to_colored_str_renders_24bit_ansi_rows():
    """Author: tinker495.

    Why: Verifies the shared terminal RGB preview helper promoted into
    ``puxle.render`` formats 24-bit ANSI ``██`` rows consistently for both
    world models and adapters.
    """
    from puxle.render import img_to_colored_str

    img = np.array([[[255, 0, 10], [0, 128, 64]]], dtype=np.uint8)
    rendered = img_to_colored_str(img)
    assert rendered == ("\x1b[38;2;255;0;10m██\x1b[0m\x1b[38;2;0;128;64m██\x1b[0m")


def test_attach_state_renderer_centralizes_str_and_img_on_single_and_batch():
    """Author: tinker495.

    Why: Verifies that ``Puzzle.__init__`` binds both ``str``/``__str__`` and
    ``img(size=...)`` centrally through ``attach_state_renderer`` for both
    single and batched states without per-puzzle ``__str__`` boilerplate.
    """
    from puxle.puzzles.slidepuzzle import SlidePuzzle

    puzzle = SlidePuzzle(size=3)
    sc, state = puzzle.get_inits(jax.random.PRNGKey(0))
    neighbours, _ = puzzle.get_neighbours(sc, state)

    assert str(state) == state.str()
    assert isinstance(neighbours.str(solve_config=sc), str)
    assert "Batched" in neighbours.str(solve_config=sc)

    single_img = state.img(size=(32, 24))
    assert isinstance(single_img, np.ndarray)
    assert single_img.shape == (24, 32, 3)
    assert single_img.dtype == np.uint8

    batched_img = neighbours.img(size=(16, 16))
    assert isinstance(batched_img, np.ndarray)
    assert batched_img.shape == (puzzle.action_size, 16, 16, 3)
    assert batched_img.dtype == np.uint8


def test_migrated_puzzle_modules_do_not_import_cv2_backend():
    """Migrated puzzles must not depend on the deleted Cv2Backend wrapper."""
    for name in _MIGRATED_PUZZLES:
        source = _puzzle_module_source(name)
        assert "Cv2Backend" not in source
        assert "puxle.render.backends" not in source


def test_migrated_puzzle_imgfuncs_produce_valid_images(
    small_native_puzzles, rubikscube3_qtm
):
    """Author: tinker495.

    Why: Reuses session-scoped small native puzzles to verify every migrated
    puzzle's cv2 img_parser renders a valid uint8 RGB image.
    """
    key = jax.random.PRNGKey(0)
    needs_solve_config = {"Maze", "TSP"}
    puzzles = [
        ("SlidePuzzle", small_native_puzzles["SlidePuzzle"]),
        ("LightsOut", small_native_puzzles["LightsOut"]),
        ("Maze", small_native_puzzles["Maze"]),
        ("DotKnot", small_native_puzzles["DotKnot"]),
        ("TowerOfHanoi", small_native_puzzles["TowerOfHanoi"]),
        ("PancakeSorting", small_native_puzzles["PancakeSorting"]),
        ("TopSpin", small_native_puzzles["TopSpin"]),
        ("TSP", small_native_puzzles["TSP"]),
        ("RubiksCube", rubikscube3_qtm),
    ]
    for name, puzzle in puzzles:
        sc, state = puzzle.get_inits(key)
        kwargs = {"solve_config": sc} if name in needs_solve_config else {}
        img = puzzle.get_img_parser()(state, **kwargs)
        assert img.ndim == 3 and img.shape[-1] == 3 and img.dtype == np.uint8, name


def test_dotknot_solve_config_img_raises_not_implemented(dotknot_small):
    """Author: tinker495.

    Why: Regression test ensuring ``DotKnot.SolveConfig.img()`` inherits
    ``Puzzle.get_solve_config_img_parser`` and raises ``NotImplementedError``
    instead of returning ``None``.
    """
    sc, _ = dotknot_small.get_inits(jax.random.PRNGKey(0))
    with pytest.raises(NotImplementedError):
        sc.img()


def test_sokoban_hindsight_transform_and_unexpected_cell_render(sokoban_small):
    """Author: tinker495.

    Why: Regression test verifying ``Sokoban.hindsight_transform`` accepts the
    base ``states=`` keyword parameter and ``Sokoban.get_img_parser()`` handles
    wall/unexpected cell values overlapping a player-goal slot without ``UnboundLocalError``.
    """
    from puxle.puzzles.sokoban import Sokoban

    puzzle = sokoban_small
    sc, state = puzzle.get_inits(jax.random.PRNGKey(0))
    updated_sc = puzzle.hindsight_transform(solve_config=sc, states=state)
    assert bool(puzzle.is_solved(updated_sc, state))
    assert not jnp.any(
        updated_sc.GoalSpec.board_unpacked == Sokoban.Object.PLAYER.value
    )

    # Construct a synthetic state containing a WALL tile at a player goal slot
    # so the ``case _: pass`` fallback executes without UnboundLocalError.
    player_val = Sokoban.Object.PLAYER.value
    goal_board = jnp.full(
        (puzzle.size * puzzle.size,), Sokoban.Object.EMPTY.value, dtype=jnp.uint8
    )
    goal_board = goal_board.at[0].set(player_val)
    synth_board = jnp.full(
        (puzzle.size * puzzle.size,), Sokoban.Object.EMPTY.value, dtype=jnp.uint8
    )
    synth_board = synth_board.at[0].set(Sokoban.Object.WALL.value)
    synth_sc = sc.replace(GoalSpec=puzzle.State.from_unpacked(board=goal_board))
    synth_state = puzzle.State.from_unpacked(board=synth_board)

    rendered = synth_state.img(solve_config=synth_sc)
    assert rendered.ndim == 3 and rendered.shape[2] == 3
