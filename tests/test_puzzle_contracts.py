# Author: tinker495.
# Why: Run the shared Puzzle behavioral contract suite across all 11 native
# puzzles and all adapter implementations (PDDL, Cayley PERMUTATION/MATRIX,
# WorldModelPuzzle) on session-scoped small fixtures, plus explicit 16-wide
# replay_actions early-inf block-boundary tests.

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tests._contracts import assert_trees_equal, check_puzzle_contract

PUZZLE_KEYS = [
    "SlidePuzzle",
    "LightsOut",
    "Maze",
    "PancakeSorting",
    "TSP",
    "RubiksCube",
    "TowerOfHanoi",
    "DotKnot",
    "TopSpin",
    "Sokoban",
    "Room",
    "PDDL",
    "CayleyPuzzlePerm",
    "CayleyPuzzleMatrix",
    "WorldModelPuzzle",
]


# Representative puzzles across every replay_actions codepath (base-seam
# reversible/irreversible 16-wide scan + custom scalar get_actions adapters).
_REPLAY_CONTRACT_KEYS: frozenset[str] = frozenset(
    {
        "SlidePuzzle",
        "RubiksCube",
        "Sokoban",
        "PDDL",
        "CayleyPuzzlePerm",
        "WorldModelPuzzle",
    }
)


@pytest.mark.parametrize("puzzle_key", PUZZLE_KEYS)
def test_puzzle_behavioral_contract(
    small_all_puzzles, small_all_puzzle_batches, puzzle_key: str
) -> None:
    """Author: tinker495.

    Why: Guarantees every native puzzle and external adapter satisfies the core
    Puzzle transition, batching, reversibility, target/hindsight, and replay
    contracts on fast small fixtures.
    """
    check_puzzle_contract(
        small_all_puzzles[puzzle_key],
        seed=0,
        precomputed_inits=small_all_puzzle_batches[puzzle_key],
        check_replay=puzzle_key in _REPLAY_CONTRACT_KEYS,
    )


@pytest.mark.parametrize("length", [0, 1, 15, 16, 17, 35])
def test_replay_actions_multi_block_lengths_match_scalar(
    slide_puzzle_small, length: int
) -> None:
    """Author: tinker495.

    Why: Exhaustively verifies Puzzle.replay_actions 16-wide scan parity
    against scalar get_actions across 0, 1, 15, 16, 17, and 35 steps (covering
    scalar path, partial block, exact block, 1-past-block, and multi-block tail).
    """
    puzzle = slide_puzzle_small
    solve_config = puzzle.get_solve_config(jax.random.PRNGKey(0))
    start = solve_config.GoalSpec
    actions = [1 if step % 2 == 0 else 0 for step in range(length)]

    got = list(puzzle.replay_actions(solve_config, start, actions))
    assert len(got) == length

    cur = start
    for idx, (got_state, got_cost) in enumerate(got):
        exp_state, exp_cost = puzzle.get_actions(
            solve_config, cur, jnp.asarray(actions[idx], dtype=jnp.int32), filled=True
        )
        assert_trees_equal(got_state, exp_state, f"length={length} step={idx}")
        assert got_cost == float(exp_cost)
        cur = exp_state


@pytest.mark.parametrize("stop_pos", [0, 1, 15, 16, 17])
def test_replay_actions_early_inf_stop_at_block_boundaries(
    slide_puzzle_small, stop_pos: int
) -> None:
    """Author: tinker495.

    Why: Exercises Puzzle.replay_actions 16-wide scan early-termination when an
    invalid (inf-cost) move lands right before, on, or after the 16-step block
    boundary so no post-inf steps leak out of the padded block.
    """
    puzzle = slide_puzzle_small
    solve_config = puzzle.get_solve_config(jax.random.PRNGKey(0))
    start = solve_config.GoalSpec

    # Deterministic border oscillation on row 2: blank starts at (2, 2).
    # In SlidePuzzle, moves are [0:(0,+1), 1:(0,-1), 2:(+1,0), 3:(-1,0)].
    # On row 2, action 2 (+1, 0) is ALWAYS out of bounds (inf cost).
    # Alternating 1 (left -> (2,1)) and 0 (right -> (2,2)) stays on row 2 forever.
    actions = [1 if step % 2 == 0 else 0 for step in range(stop_pos)]
    actions.append(2)  # guaranteed inf-cost move at exact index `stop_pos`
    actions.extend([3, 3, 3])  # trailing valid-looking moves that must NOT be yielded

    got = list(puzzle.replay_actions(solve_config, start, actions))
    assert len(got) == stop_pos, (
        f"Expected replay_actions to stop at index {stop_pos}, got {len(got)} steps"
    )

    # Cross-check against independent scalar step-by-step execution.
    cur = start
    for idx, (got_state, got_cost) in enumerate(got):
        exp_state, exp_cost = puzzle.get_actions(
            solve_config, cur, jnp.asarray(actions[idx], dtype=jnp.int32), filled=True
        )
        assert_trees_equal(got_state, exp_state, f"stop_pos={stop_pos} step={idx}")
        assert got_cost == float(exp_cost)
        cur = exp_state
