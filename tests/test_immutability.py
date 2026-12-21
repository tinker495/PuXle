# Author: tinker495.
# Why: Verify core Puzzle operations never mutate inputs in place across all 16
# default-constructible native puzzles (including *Random/*Hard variants such as
# LightsOutRandom and SlidePuzzleRandom that override get_initial_state) plus
# all 4 external adapter configurations, eliminating duplicate Maze discovery
# and 23 adapter/capability skips while reusing session-cached small fixtures.

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ALL_PUZZLE_KEYS = [
    "SlidePuzzle",
    "SlidePuzzleHard",
    "SlidePuzzleRandom",
    "LightsOut",
    "LightsOutRandom",
    "Maze",
    "PancakeSorting",
    "TSP",
    "RubiksCube",
    "RubiksCubeRandom",
    "TowerOfHanoi",
    "DotKnot",
    "TopSpin",
    "Sokoban",
    "SokobanHard",
    "Room",
    "PDDL",
    "CayleyPuzzlePerm",
    "CayleyPuzzleMatrix",
    "WorldModelPuzzle",
]

TARGET_PUZZLE_KEYS = [
    "SlidePuzzle",
    "SlidePuzzleHard",
    "SlidePuzzleRandom",
    "LightsOut",
    "LightsOutRandom",
    "Maze",
    "PancakeSorting",
    "RubiksCube",
    "RubiksCubeRandom",
    "TowerOfHanoi",
    "TopSpin",
    "Sokoban",
    "SokobanHard",
    "Room",
    "CayleyPuzzlePerm",
    "CayleyPuzzleMatrix",
    "WorldModelPuzzle",
]

INVERSE_PUZZLE_KEYS = [
    "SlidePuzzle",
    "SlidePuzzleHard",
    "SlidePuzzleRandom",
    "LightsOut",
    "LightsOutRandom",
    "Maze",
    "PancakeSorting",
    "RubiksCube",
    "RubiksCubeRandom",
    "TopSpin",
    "Sokoban",
    "SokobanHard",
    "Room",
    "CayleyPuzzlePerm",
    "CayleyPuzzleMatrix",
]


def _snapshot_leaves(tree):
    return [
        np.array(x, copy=True) if hasattr(x, "shape") else x
        for x in jax.tree_util.tree_leaves(tree)
    ]


def _assert_leaves_unchanged(before, tree, label: str) -> None:
    after = jax.tree_util.tree_leaves(tree)
    assert len(before) == len(after), f"{label}: leaf count changed"
    for old, new in zip(before, after):
        if hasattr(old, "shape") and hasattr(new, "shape"):
            assert np.array_equal(old, np.asarray(new)), (
                f"{label} was mutated in place!"
            )
        else:
            assert old == new, f"{label} was mutated in place!"


@pytest.fixture(scope="module")
def puzzle_inits(small_all_puzzle_init_audit):
    """Author: tinker495.

    Why: Reuse the session-cached (solve_config, state) pairs and pre-init
    solve_config snapshot without repeating un-jitted scramble while_loops.
    """
    return {
        name: (pairs[0][0], pairs[0][1], before_config)
        for name, (pairs, before_config) in small_all_puzzle_init_audit.items()
    }


@pytest.mark.parametrize("puzzle_key", TARGET_PUZZLE_KEYS)
def test_hindsight_transform_immutability(
    small_all_puzzles, puzzle_inits, puzzle_key: str
):
    """Author: tinker495.

    Why: Ensures hindsight_transform returns a new SolveConfig without mutating
    the input solve_config in place on every puzzle with a target state.
    """
    puzzle = small_all_puzzles[puzzle_key]
    assert puzzle.has_target
    solve_config, state, _ = puzzle_inits[puzzle_key]
    original_target = _snapshot_leaves(solve_config.GoalSpec)
    original_id = id(solve_config)

    output_config = puzzle.hindsight_transform(solve_config, state)

    assert id(output_config) != original_id, (
        "hindsight_transform returned the exact same object instance. "
        "Use .replace() to return a new object."
    )
    _assert_leaves_unchanged(
        original_target, solve_config.GoalSpec, "solve_config.GoalSpec"
    )


@pytest.mark.parametrize("puzzle_key", ALL_PUZZLE_KEYS)
def test_get_actions_immutability(small_all_puzzles, puzzle_inits, puzzle_key: str):
    """Author: tinker495. Why: Verifies get_actions does not mutate input state."""
    puzzle = small_all_puzzles[puzzle_key]
    solve_config, state, _ = puzzle_inits[puzzle_key]
    original_state = _snapshot_leaves(state)

    puzzle.get_actions(
        solve_config, state, jnp.asarray(0, dtype=jnp.int32), filled=True
    )
    _assert_leaves_unchanged(original_state, state, "state after get_actions")


@pytest.mark.parametrize("puzzle_key", ALL_PUZZLE_KEYS)
def test_get_neighbours_immutability(small_all_puzzles, puzzle_inits, puzzle_key: str):
    """Author: tinker495. Why: Verifies get_neighbours does not mutate inputs."""
    puzzle = small_all_puzzles[puzzle_key]
    solve_config, state, _ = puzzle_inits[puzzle_key]
    original_state = _snapshot_leaves(state)
    original_config = _snapshot_leaves(solve_config)

    puzzle.get_neighbours(solve_config, state, filled=True)
    _assert_leaves_unchanged(original_state, state, "state after get_neighbours")
    _assert_leaves_unchanged(
        original_config, solve_config, "solve_config after get_neighbours"
    )


@pytest.mark.parametrize("puzzle_key", INVERSE_PUZZLE_KEYS)
def test_get_inverse_neighbours_immutability(
    small_all_puzzles, puzzle_inits, puzzle_key: str
):
    """Author: tinker495.

    Why: Verifies get_inverse_neighbours does not mutate inputs on all
    reversible puzzles plus custom-inverse Sokoban (zero skips).
    """
    puzzle = small_all_puzzles[puzzle_key]
    solve_config, state, _ = puzzle_inits[puzzle_key]
    original_state = _snapshot_leaves(state)
    original_config = _snapshot_leaves(solve_config)

    puzzle.get_inverse_neighbours(solve_config, state, filled=True)
    _assert_leaves_unchanged(
        original_state, state, "state after get_inverse_neighbours"
    )
    _assert_leaves_unchanged(
        original_config, solve_config, "solve_config after get_inverse_neighbours"
    )


@pytest.mark.parametrize("puzzle_key", ALL_PUZZLE_KEYS)
def test_is_solved_immutability(small_all_puzzles, puzzle_inits, puzzle_key: str):
    """Author: tinker495. Why: Verifies is_solved does not mutate inputs."""
    puzzle = small_all_puzzles[puzzle_key]
    solve_config, state, _ = puzzle_inits[puzzle_key]
    original_state = _snapshot_leaves(state)
    original_config = _snapshot_leaves(solve_config)

    puzzle.is_solved(solve_config, state)
    _assert_leaves_unchanged(original_state, state, "state after is_solved")
    _assert_leaves_unchanged(
        original_config, solve_config, "solve_config after is_solved"
    )


@pytest.mark.parametrize("puzzle_key", ALL_PUZZLE_KEYS)
def test_initialization_immutability(puzzle_inits, puzzle_key: str):
    """Author: tinker495. Why: Verifies get_initial_state does not mutate solve_config."""
    solve_config, _, original_config = puzzle_inits[puzzle_key]
    _assert_leaves_unchanged(
        original_config, solve_config, "solve_config after get_initial_state"
    )
