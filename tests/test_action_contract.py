# Author: tinker495.
# Why: Base-class contract test for the filled/inf-cost action invariant across
# every default-constructible puzzle routed through Puzzle.get_actions, reusing
# session-scoped small fixtures to avoid redundant JIT compilation.

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtructure import FieldDescriptor, Xtructurable

import puxle.puzzles as puzzles_module
from puxle.core.puzzle_base import Puzzle, PuzzleMetadata
from tests._contracts import assert_trees_equal

_SMALL_VARIANT_KWARGS: dict[str, dict[str, object]] = {
    "LightsOutRandom": {"size": 3, "initial_shuffle": 4},
    "RubiksCubeRandom": {"size": 2, "initial_shuffle": 4},
    "SlidePuzzleHard": {"size": 3},
    "SlidePuzzleRandom": {"size": 3},
    "SokobanHard": {},
}


def _seam_puzzles():
    """Default-constructible puzzles that route through the base get_actions seam."""
    out = []
    for name in sorted(dir(puzzles_module)):
        if name in {"CayleyPuzzle", "WorldModelPuzzle"}:  # require constructor args
            continue
        cls = getattr(puzzles_module, name)
        if (
            inspect.isclass(cls)
            and issubclass(cls, Puzzle)
            and cls is not Puzzle
            and cls.get_actions is Puzzle.get_actions  # routed through the base seam
        ):
            out.append(cls)
    return out


@pytest.mark.parametrize("puzzle_class", _seam_puzzles(), ids=lambda c: c.__name__)
def test_action_contract(
    small_default_ctor_puzzles, small_all_puzzle_batches, puzzle_class
):
    """Author: tinker495.

    Why: Verifies filled=False restores unchanged states with +inf cost and
    filled=True get_actions agrees with get_neighbours for every seam puzzle.
    """
    key = jax.random.PRNGKey(0)
    name = puzzle_class.__name__
    if name in small_default_ctor_puzzles:
        puzzle = small_default_ctor_puzzles[name]
    else:
        puzzle = puzzle_class(**_SMALL_VARIANT_KWARGS.get(name, {}))
    if name in small_all_puzzle_batches:
        solve_config, state = small_all_puzzle_batches[name][0]
    else:
        solve_config, state = puzzle.get_inits(key)

    # filled=False blocks every action: inf cost and the original state, unchanged.
    blocked_states, blocked_costs = puzzle.get_neighbours(
        solve_config, state, filled=False
    )
    assert np.all(np.isinf(np.asarray(blocked_costs))), (
        f"{name}: filled=False must be all inf"
    )
    for i in range(puzzle.action_size):
        blocked_i = jax.tree_util.tree_map(
            lambda x, idx=i: np.asarray(x)[idx], blocked_states
        )
        assert_trees_equal(
            blocked_i, state, f"{name}: filled=False must preserve state (action {i})"
        )

    # filled=True: get_actions must agree with get_neighbours, and some move must exist.
    n_states, n_costs = puzzle.get_neighbours(solve_config, state, filled=True)
    n_costs_np = np.asarray(n_costs)
    assert np.any(np.isfinite(n_costs_np)), (
        f"{name}: at least one move must be possible"
    )
    for i in range(puzzle.action_size):
        s_i, c_i = puzzle.get_actions(
            solve_config, state, jnp.asarray(i, dtype=jnp.int32), filled=True
        )
        expected = jax.tree_util.tree_map(lambda x, idx=i: np.asarray(x)[idx], n_states)
        assert_trees_equal(
            s_i, expected, f"{name}: get_actions state mismatch at action {i}"
        )
        assert np.array_equal(np.asarray(c_i), n_costs_np[i]), (
            f"{name}: get_actions cost mismatch at action {i}"
        )


class _NoOpPuzzle(Puzzle):
    """Smallest concrete puzzle whose action count is set by the caller."""

    def __init__(self, action_size: int):
        self.action_size = action_size
        super().__init__()

    def define_state_class(self):
        class State(Xtructurable):
            pos: FieldDescriptor.scalar(dtype=jnp.int32)

        return State

    def export_metadata(self) -> PuzzleMetadata:
        return PuzzleMetadata("NoOp", self.action_size, {})

    def get_solve_config(self, key=None, data=None):
        return self.SolveConfig(
            InstanceContext=self.InstanceContext(),
            GoalSpec=self.State(pos=jnp.array(0, dtype=jnp.int32)),
        )

    def get_initial_state(self, solve_config, key=None, data=None):
        return solve_config.GoalSpec

    def _apply(self, solve_config, state, action):
        return state, 1.0

    def get_string_parser(self):
        return lambda state, **kwargs: str(state.pos)

    def get_img_parser(self):
        return lambda state, **kwargs: np.zeros((1, 1, 3), dtype=np.uint8)


def test_action_size_leaves_an_id_for_no_action():
    """Author: tinker495.

    Why: Consumers store action ids as Puzzle.ACTION_DTYPE and reserve its largest
    value for "no action". 65,535 actions use ids 0..65,534 and leave 65,535 free;
    one more action collides with the reserved id and corrupted solution paths in
    tinker495/JAxtar#329. PuXle owns this limit, so it is tested only here.
    """
    assert _NoOpPuzzle(65_535).action_size == 65_535
    with pytest.raises(ValueError, match="action_size=65536"):
        _NoOpPuzzle(65_536)
