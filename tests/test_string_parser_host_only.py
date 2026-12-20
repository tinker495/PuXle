# Author: tinker495.
# Why: String and image parsers must render on the host without implicit
# device-to-host synchronization. Uses session-scoped small fixtures (including
# a torch-free CayleyPuzzle stub) so every exported puzzle family is tested with
# zero skips and minimal JIT overhead.

from __future__ import annotations

import jax
import pytest

import puxle.puzzles
from puxle.core.puzzle_base import Puzzle

_SMALL_VARIANT_KWARGS: dict[str, dict[str, object]] = {
    "LightsOutRandom": {"size": 3, "initial_shuffle": 4},
    "RubiksCubeRandom": {"size": 2, "initial_shuffle": 4},
    "SlidePuzzleHard": {"size": 3},
    "SlidePuzzleRandom": {"size": 3},
    "SokobanHard": {},
}


def _puzzle_classes():
    # The package exports lazily, so walk `__all__` rather than its module dict.
    exported = (getattr(puxle.puzzles, name) for name in sorted(puxle.puzzles.__all__))
    return [
        attr
        for attr in exported
        if isinstance(attr, type) and issubclass(attr, Puzzle) and attr is not Puzzle
    ]


@pytest.fixture(scope="module")
def host_parser_puzzles(
    small_default_ctor_puzzles, cayley_perm_small, pddl_small, world_model_small
):
    """Author: tinker495.

    Why: Caches one small instance per exported Puzzle class so string and
    image parser tests share instances without re-JITting or skipping CayleyPuzzle.
    """
    cache: dict[type[Puzzle], Puzzle] = {}
    for cls in _puzzle_classes():
        name = cls.__name__
        if name in small_default_ctor_puzzles:
            cache[cls] = small_default_ctor_puzzles[name]
        elif cls is puxle.puzzles.CayleyPuzzle:
            cache[cls] = cayley_perm_small
        elif cls is puxle.puzzles.PDDL:
            cache[cls] = pddl_small
        elif cls is puxle.puzzles.WorldModelPuzzle:
            cache[cls] = world_model_small
        else:
            cache[cls] = cls(**_SMALL_VARIANT_KWARGS.get(name, {}))
    return cache


@pytest.mark.parametrize(
    "puzzle_class", _puzzle_classes(), ids=lambda cls: cls.__name__
)
def test_string_parser_does_not_touch_the_device(host_parser_puzzles, puzzle_class):
    """Author: tinker495. Why: Guard state.str against implicit device transfers."""
    puzzle = host_parser_puzzles[puzzle_class]
    solve_config, state = puzzle.get_inits(jax.random.PRNGKey(42))

    with jax.transfer_guard("disallow"):
        rendered = state.str(solve_config=solve_config)

    assert isinstance(rendered, str)


@pytest.mark.parametrize(
    "puzzle_class",
    [cls for cls in _puzzle_classes() if cls is not puxle.puzzles.WorldModelPuzzle],
    ids=lambda cls: cls.__name__,
)
def test_img_parser_does_not_touch_the_device(host_parser_puzzles, puzzle_class):
    """Author: tinker495.

    Why: Verifies that ``attach_state_renderer`` copies inputs to host before
    invoking ``get_img_parser()`` so ``state.img(solve_config=...)`` triggers
    zero implicit host/device transfers across all host-rendered puzzles.
    """
    puzzle = host_parser_puzzles[puzzle_class]
    solve_config, state = puzzle.get_inits(jax.random.PRNGKey(42))

    with jax.transfer_guard("disallow"):
        rendered = state.img(solve_config=solve_config)

    assert rendered.ndim == 3 and rendered.shape[2] == 3
