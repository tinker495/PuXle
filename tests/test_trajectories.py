# Author: tinker495.
# Why: Reuse session-scoped small puzzles (RubiksCube(2), SlidePuzzle(3),
# Sokoban) and align trajectory scan shapes across fast/inverse/delegate tests
# so XLA compiles each trajectory scan once per codepath instead of compiling
# duplicate shapes across 7 separate scans.

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from puxle.core.trajectory import (
    create_hindsight_target_shuffled_path,
    create_hindsight_target_triangular_shuffled_path,
    create_target_shuffled_path,
)

scramble = importlib.import_module("puxle.core.scramble")


@pytest.fixture(scope="module")
def _sokoban_hindsight_wrapped(sokoban_small):
    return create_hindsight_target_shuffled_path(
        sokoban_small,
        k_max=5,
        shuffle_parallel=2,
        include_solved_states=True,
        key=jax.random.PRNGKey(42),
        non_backtracking_steps=1,
    )


def _assert_tree_equal(left, right):
    left_leaves = jax.tree_util.tree_leaves(left)
    right_leaves = jax.tree_util.tree_leaves(right)
    assert len(left_leaves) == len(right_leaves)
    for left_leaf, right_leaf in zip(left_leaves, right_leaves):
        assert np.array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


def test_random_trajectory_fast_path(rubikscube_small):
    rc = rubikscube_small
    key = jax.random.PRNGKey(42)

    # Fast path: reversible + non_backtracking_steps=1
    traj = rc.batched_get_random_trajectory(
        k_max=4, shuffle_parallel=2, key=key, non_backtracking_steps=1
    )

    assert traj.states.faces.shape == (5, 2, 9), "State shape mismatch"
    assert traj.actions.shape == (4, 2), "Action shape mismatch"
    assert traj.move_costs.shape == (5, 2), "Move costs shape mismatch"
    assert traj.move_costs_tm1.shape == (5, 2), "Move costs tm1 shape mismatch"
    assert traj.action_costs.shape == (4, 2), "Action costs shape mismatch"


def test_random_trajectory_legacy_path(slide_puzzle_small):
    sp = slide_puzzle_small
    key = jax.random.PRNGKey(42)

    # Legacy path: non_backtracking_steps=3
    traj = sp.batched_get_random_trajectory(
        k_max=5, shuffle_parallel=2, key=key, non_backtracking_steps=3
    )

    assert traj.states.board_unpacked.shape == (6, 2, 9), "State shape mismatch"
    assert traj.actions.shape == (5, 2), "Action shape mismatch"
    assert traj.move_costs.shape == (6, 2), "Move costs shape mismatch"


def test_random_trajectory_transitions_are_finite_and_aligned(slide_puzzle_small):
    sp = slide_puzzle_small
    traj = sp.batched_get_random_trajectory(
        k_max=10,
        shuffle_parallel=2,
        key=jax.random.PRNGKey(0),
        non_backtracking_steps=3,
    )

    filleds = jnp.ones(2, dtype=jnp.bool_)
    replayed_list = []
    costs_list = []
    for t in range(10):
        st_t = jax.tree_util.tree_map(lambda x: x[t], traj.states)
        rs, rc = sp.batched_get_actions(
            traj.solve_configs,
            st_t,
            traj.actions[t],
            filleds=filleds,
            multi_solve_config=True,
        )
        replayed_list.append(rs)
        costs_list.append(rc)
    replayed_states = jax.tree_util.tree_map(
        lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *replayed_list
    )
    selected_costs = np.stack([np.asarray(c) for c in costs_list], axis=0)
    action_costs_np = np.asarray(traj.action_costs)
    move_costs_np = np.asarray(traj.move_costs)
    boards_np = np.asarray(traj.states.board_unpacked)

    assert np.all(np.isfinite(selected_costs))
    assert np.array_equal(selected_costs, action_costs_np)
    assert np.array_equal(move_costs_np[1:] - move_costs_np[:-1], action_costs_np)
    _assert_tree_equal(replayed_states, traj.states[1:])
    for lag in range(1, 5):
        assert not np.any(np.all(boards_np[lag:] == boards_np[:-lag], axis=-1))


def test_random_inverse_trajectory_fast_path(rubikscube_small):
    rc = rubikscube_small
    key = jax.random.PRNGKey(42)

    traj = rc.batched_get_random_inverse_trajectory(
        k_max=4, shuffle_parallel=2, key=key, non_backtracking_steps=1
    )

    assert traj.states.faces.shape == (5, 2, 9), "State shape mismatch"
    assert traj.actions.shape == (4, 2), "Action shape mismatch"


def test_random_inverse_trajectory_legacy_path(slide_puzzle_small):
    sp = slide_puzzle_small
    key = jax.random.PRNGKey(42)

    traj = sp.batched_get_random_inverse_trajectory(
        k_max=4, shuffle_parallel=3, key=key, non_backtracking_steps=2
    )

    assert traj.states.board_unpacked.shape == (5, 3, 9), "State shape mismatch"
    assert traj.actions.shape == (4, 3), "Action shape mismatch"


def test_scramble_module_imports_without_puzzle_base_cycle():
    assert scramble._get_shuffled_state
    assert scramble._batched_get_random_trajectory
    assert scramble._batched_get_random_inverse_trajectory


def test_puzzle_scramble_methods_delegate_to_module(rubikscube_small, monkeypatch):
    rc = rubikscube_small
    key = jax.random.PRNGKey(42)
    solve_config, initial_state = rc.get_inits(key)
    calls = []
    sentinel = object()

    def fake_get_shuffled_state(puzzle, *args):
        calls.append(("shuffled", puzzle, args))
        return sentinel

    def fake_random_trajectory(puzzle, *args):
        calls.append(("trajectory", puzzle, args))
        return sentinel

    def fake_random_inverse_trajectory(puzzle, *args):
        calls.append(("inverse", puzzle, args))
        return sentinel

    monkeypatch.setattr(scramble, "_get_shuffled_state", fake_get_shuffled_state)
    monkeypatch.setattr(
        scramble, "_batched_get_random_trajectory", fake_random_trajectory
    )
    monkeypatch.setattr(
        scramble,
        "_batched_get_random_inverse_trajectory",
        fake_random_inverse_trajectory,
    )

    assert rc._get_shuffled_state(solve_config, initial_state, key, 2) is sentinel
    assert rc.batched_get_random_trajectory(2, 1, key, 1) is sentinel
    assert rc.batched_get_random_inverse_trajectory(2, 1, key, 1) is sentinel
    assert [call[0] for call in calls] == ["shuffled", "trajectory", "inverse"]
    assert all(call[1] is rc for call in calls)


def test_scramble_free_functions_match_puzzle_delegates(cayley_perm_small):
    p = cayley_perm_small
    key = jax.random.PRNGKey(42)
    solve_config, initial_state = p.get_inits(key)

    _assert_tree_equal(
        p._get_shuffled_state(solve_config, initial_state, key, 2),
        scramble._get_shuffled_state(p, solve_config, initial_state, key, 2),
    )
    _assert_tree_equal(
        p.batched_get_random_trajectory(2, 1, key, non_backtracking_steps=1),
        scramble._batched_get_random_trajectory(p, 2, 1, key, non_backtracking_steps=1),
    )
    _assert_tree_equal(
        p.batched_get_random_inverse_trajectory(2, 1, key, non_backtracking_steps=1),
        scramble._batched_get_random_inverse_trajectory(
            p, 2, 1, key, non_backtracking_steps=1
        ),
    )


# Author: tinker495.
# Why: Parameterize by fixture key rather than instantiating puzzles at
# collection time so pytest --collect-only avoids constructing/JITting 4 puzzles.
@pytest.mark.parametrize(
    "puzzle_key",
    ["RubiksCube", "LightsOut", "CayleyPuzzlePerm", "TopSpin"],
)
def test_get_shuffled_state_call_sites_smoke(small_all_puzzles, puzzle_key):
    puzzle = small_all_puzzles[puzzle_key]
    key = jax.random.PRNGKey(42)
    solve_config = puzzle.get_solve_config(key)
    state = puzzle._get_shuffled_state(
        solve_config, solve_config.GoalSpec, key, num_shuffle=2
    )
    assert state is not None


def test_create_target_shuffled_path(rubikscube_small):
    rc = rubikscube_small
    key = jax.random.PRNGKey(42)

    wrapped = create_target_shuffled_path(
        rc,
        k_max=5,
        shuffle_parallel=2,
        include_solved_states=True,
        key=key,
        non_backtracking_steps=1,
    )

    assert wrapped.states.faces.shape == (10, 9), "Wrapped state shape mismatch"
    assert wrapped.actions.shape == (10,), "Wrapped actions shape mismatch"
    assert wrapped.parent_indices.shape == (10,), (
        "Wrapped parent indices shape mismatch"
    )
    assert wrapped.trajectory_indices.shape == (10,), (
        "Wrapped trajectory indices shape mismatch"
    )
    assert wrapped.step_indices.shape == (10,), "Wrapped step indices shape mismatch"


def test_create_hindsight_target_shuffled_path(_sokoban_hindsight_wrapped):
    wrapped = _sokoban_hindsight_wrapped

    assert wrapped.states.board_unpacked.shape == (10, 100), (
        "Wrapper output shape mismatch"
    )


def test_create_hindsight_target_triangular_shuffled_path(sokoban_small):
    sk = sokoban_small
    key = jax.random.PRNGKey(42)

    wrapped = create_hindsight_target_triangular_shuffled_path(
        sk,
        k_max=5,
        shuffle_parallel=2,
        include_solved_states=False,
        key=key,
        non_backtracking_steps=1,
    )

    assert wrapped.states.board_unpacked.shape == (
        10,
        100,
    ), "Triangular Wrapper output shape mismatch"


def test_chain_trajectory_indices_are_canonical(_sokoban_hindsight_wrapped):
    wrapped = _sokoban_hindsight_wrapped

    assert jnp.array_equal(
        wrapped.parent_indices,
        jnp.array([-1, 0, 1, 2, 3, -1, 5, 6, 7, 8], dtype=jnp.int32),
    )
    assert jnp.array_equal(
        wrapped.trajectory_indices,
        jnp.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=jnp.int32),
    )
    assert jnp.array_equal(
        wrapped.step_indices,
        jnp.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=jnp.int32),
    )


def test_triangular_trajectory_indices_are_independent_samples(sokoban_small):
    sk = sokoban_small
    key = jax.random.PRNGKey(42)

    wrapped = create_hindsight_target_triangular_shuffled_path(
        sk,
        k_max=5,
        shuffle_parallel=2,
        include_solved_states=True,
        key=key,
        non_backtracking_steps=1,
    )

    assert jnp.array_equal(wrapped.parent_indices, jnp.full((10,), -1, dtype=jnp.int32))
    assert jnp.array_equal(
        wrapped.trajectory_indices,
        jnp.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=jnp.int32),
    )
    assert jnp.array_equal(
        wrapped.step_indices.reshape(2, 5),
        jnp.sort(wrapped.step_indices.reshape(2, 5), axis=1),
    )


def test_puzzle_does_not_expose_trajectory_methods():
    """Lock the **Puzzle Trajectory Module** seam: target-shuffled-path
    generation must live in ``puxle.core.trajectory``, not as methods on the
    ``Puzzle`` base. Any new puzzle inheriting from ``Puzzle`` must access the
    three creators through the Module, never through ``self.create_*``.
    """
    from puxle.core.puzzle_base import Puzzle

    for method_name in (
        "create_target_shuffled_path",
        "create_hindsight_target_shuffled_path",
        "create_hindsight_target_triangular_shuffled_path",
    ):
        assert not hasattr(Puzzle, method_name), (
            f"`Puzzle.{method_name}` must NOT exist — it lives in "
            "`puxle.core.trajectory` per CONTEXT.md 'Puzzle Trajectory Module'."
        )


def test_hindsight_assertion_on_fixed_target(rubikscube_small):
    rc = rubikscube_small
    key = jax.random.PRNGKey(42)
    with pytest.raises(
        AssertionError, match="Fixed target is not supported for hindsight target"
    ):
        create_hindsight_target_shuffled_path(
            rc,
            k_max=5,
            shuffle_parallel=2,
            include_solved_states=True,
            key=key,
            non_backtracking_steps=1,
        )


def _assert_chain_trajectory_replay_oracle(
    puzzle, wrapped, *, include_solved_states: bool
) -> None:
    """Independent step-by-step replay oracle for flattened chain trajectories."""
    n = int(wrapped.actions.shape[0])
    parents = np.asarray(wrapped.parent_indices)
    actions = np.asarray(wrapped.actions)
    action_costs = np.asarray(wrapped.action_costs)
    move_costs = np.asarray(wrapped.move_costs)
    move_costs_tm1 = np.asarray(wrapped.move_costs_tm1)

    assert np.all(np.isfinite(move_costs)) and np.all(move_costs >= 0.0)
    assert np.all(np.isfinite(move_costs_tm1)) and np.all(move_costs_tm1 >= 0.0)
    assert np.all(np.isfinite(action_costs)) and np.all(action_costs >= 0.0)
    np.testing.assert_allclose(move_costs - move_costs_tm1, action_costs, atol=1e-5)

    for row in range(n):
        sc_t = jax.tree_util.tree_map(lambda x, idx=row: x[idx], wrapped.solve_configs)
        st_t = jax.tree_util.tree_map(lambda x, idx=row: x[idx], wrapped.states)
        parent = int(parents[row])
        if parent >= 0:
            next_s, step_c = puzzle.get_actions(
                sc_t, st_t, jnp.asarray(int(actions[row]), dtype=jnp.int32), filled=True
            )
            parent_st = jax.tree_util.tree_map(
                lambda x, idx=parent: x[idx], wrapped.states
            )
            _assert_tree_equal(next_s, parent_st)
            assert np.isfinite(float(step_c))
            assert np.isclose(float(step_c), float(action_costs[row]), atol=1e-5)
            assert np.isclose(
                float(move_costs[row]),
                float(move_costs[parent]) + float(action_costs[row]),
                atol=1e-5,
            )
            assert np.isclose(
                float(move_costs_tm1[row]), float(move_costs[parent]), atol=1e-5
            )
        else:
            assert float(move_costs_tm1[row]) == 0.0
            if include_solved_states:
                assert bool(puzzle.is_solved(sc_t, st_t))
                assert float(move_costs[row]) == 0.0
                assert float(action_costs[row]) == 0.0
            else:
                next_s, step_c = puzzle.get_actions(
                    sc_t,
                    st_t,
                    jnp.asarray(int(actions[row]), dtype=jnp.int32),
                    filled=True,
                )
                assert bool(puzzle.is_solved(sc_t, next_s))
                assert np.isclose(float(step_c), float(action_costs[row]), atol=1e-5)
                assert np.isclose(
                    float(move_costs[row]), float(action_costs[row]), atol=1e-5
                )


@pytest.mark.parametrize("puzzle_key", ["SlidePuzzle", "Maze"])
@pytest.mark.parametrize("include_solved_states", [False, True])
def test_target_shuffled_path_step_replay_oracle(
    small_native_puzzles, puzzle_key: str, include_solved_states: bool
) -> None:
    """Author: tinker495.

    Why: Independent replay regression test for EC4 verifying
    create_target_shuffled_path aligns actions, action_costs, move_costs, and
    move_costs_tm1 1-to-1 with states and parent_indices under both
    include_solved_states=False and include_solved_states=True.
    """
    puzzle = small_native_puzzles[puzzle_key]
    wrapped = create_target_shuffled_path(
        puzzle,
        k_max=4,
        shuffle_parallel=2,
        include_solved_states=include_solved_states,
        key=jax.random.PRNGKey(17),
        non_backtracking_steps=1,
    )
    _assert_chain_trajectory_replay_oracle(
        puzzle, wrapped, include_solved_states=include_solved_states
    )


@pytest.mark.parametrize("puzzle_key", ["SlidePuzzleRandom", "Maze"])
@pytest.mark.parametrize("include_solved_states", [False, True])
def test_hindsight_target_shuffled_path_step_replay_oracle(
    small_default_ctor_puzzles, puzzle_key: str, include_solved_states: bool
) -> None:
    """Author: tinker495.

    Why: Independent replay regression test for EC4 catching the
    create_hindsight_target_shuffled_path move_costs variable-aliasing and
    move_costs_tm1 reversal bugs so move_costs_tm1[t] == move_costs[parent] >= 0
    and every non-terminal action replays exactly to states[parent].
    """
    puzzle = small_default_ctor_puzzles[puzzle_key]
    wrapped = create_hindsight_target_shuffled_path(
        puzzle,
        k_max=4,
        shuffle_parallel=2,
        include_solved_states=include_solved_states,
        key=jax.random.PRNGKey(23),
        non_backtracking_steps=1,
    )
    _assert_chain_trajectory_replay_oracle(
        puzzle, wrapped, include_solved_states=include_solved_states
    )


@pytest.mark.parametrize("include_solved_states", [False, True])
def test_hindsight_triangular_shuffled_path_step_replay_oracle(
    maze_small, include_solved_states: bool
) -> None:
    """Author: tinker495.

    Why: Independent replay regression test for EC4 verifying
    create_hindsight_target_triangular_shuffled_path produces non-negative
    move_costs_tm1 == move_costs - action_costs and valid finite first-step
    actions that solve 1-step pairs under the hindsight goal.
    """
    puzzle = maze_small
    wrapped = create_hindsight_target_triangular_shuffled_path(
        puzzle,
        k_max=4,
        shuffle_parallel=2,
        include_solved_states=include_solved_states,
        key=jax.random.PRNGKey(31),
        non_backtracking_steps=1,
    )
    steps = np.asarray(wrapped.step_indices)
    actions = np.asarray(wrapped.actions)
    action_costs = np.asarray(wrapped.action_costs)
    move_costs = np.asarray(wrapped.move_costs)
    move_costs_tm1 = np.asarray(wrapped.move_costs_tm1)

    assert np.all(np.isfinite(move_costs)) and np.all(move_costs >= 0.0)
    assert np.all(np.isfinite(move_costs_tm1)) and np.all(move_costs_tm1 >= 0.0)
    assert np.all(np.isfinite(action_costs)) and np.all(action_costs >= 0.0)
    np.testing.assert_allclose(move_costs - move_costs_tm1, action_costs, atol=1e-5)

    for row in range(len(steps)):
        sc_t = jax.tree_util.tree_map(lambda x, idx=row: x[idx], wrapped.solve_configs)
        st_t = jax.tree_util.tree_map(lambda x, idx=row: x[idx], wrapped.states)
        if int(steps[row]) == 0:
            assert include_solved_states
            assert bool(puzzle.is_solved(sc_t, st_t))
            assert float(move_costs[row]) == 0.0
            assert float(move_costs_tm1[row]) == 0.0
            assert float(action_costs[row]) == 0.0
        else:
            next_s, step_c = puzzle.get_actions(
                sc_t, st_t, jnp.asarray(int(actions[row]), dtype=jnp.int32), filled=True
            )
            assert np.isfinite(float(step_c))
            assert np.isclose(float(step_c), float(action_costs[row]), atol=1e-5)
            if int(steps[row]) == 1:
                assert bool(puzzle.is_solved(sc_t, next_s))


def test_weighted_chain_trajectory_cost_alignment_non_unit_edges() -> None:
    """Author: tinker495.

    Why: Uses distinct non-unit edge costs (2.0, 5.0, 11.0) on a minimal
    directed chain so off-by-one shifts in action_costs, move_costs, or
    move_costs_tm1 cannot be masked by uniform 1.0 step costs.
    """
    from xtructure import FieldDescriptor, Xtructurable

    from puxle.core.puzzle_base import Puzzle, PuzzleMetadata

    edge_costs = jnp.array([2.0, 5.0, 11.0, 17.0], dtype=jnp.float32)

    class _WeightedChainPuzzle(Puzzle):
        action_size = 2

        @property
        def fixed_target(self) -> bool:
            return False

        def export_metadata(self) -> PuzzleMetadata:
            return PuzzleMetadata("WeightedChain", self.action_size, {})

        def define_state_class(self):
            class State(Xtructurable):
                pos: FieldDescriptor.scalar(dtype=jnp.int32)

            return State

        def get_solve_config(self, key=None, data=None):
            return self.SolveConfig(
                InstanceContext=self.InstanceContext(),
                GoalSpec=self.State(pos=jnp.int32(3)),
            )

        def get_initial_state(self, solve_config, key=None, data=None):
            return self.State(pos=jnp.int32(0))

        def _apply(self, solve_config, state, action):
            # Action 0 advances pos -> pos+1 with unique weight edge_costs[pos];
            # Action 1 is always invalid (+inf).
            can_step = (action == 0) & (state.pos < 3)
            next_pos = jnp.where(can_step, state.pos + 1, state.pos)
            cost = jnp.where(
                can_step, edge_costs[jnp.clip(state.pos, 0, 3)], jnp.float32(jnp.inf)
            )
            return self.State(pos=next_pos), cost

        def get_string_parser(self):
            return lambda state, **kwargs: str(int(state.pos))

        def get_img_parser(self):
            return lambda state, **kwargs: np.zeros((2, 2, 3), dtype=np.uint8)

    puzzle = _WeightedChainPuzzle()
    for include_solved in (False, True):
        wrapped = create_hindsight_target_shuffled_path(
            puzzle,
            k_max=3,
            shuffle_parallel=1,
            include_solved_states=include_solved,
            key=jax.random.PRNGKey(0),
            non_backtracking_steps=1,
        )
        _assert_chain_trajectory_replay_oracle(
            puzzle, wrapped, include_solved_states=include_solved
        )
        if include_solved:
            np.testing.assert_allclose(
                np.asarray(wrapped.move_costs), [0.0, 11.0, 16.0], atol=1e-5
            )
            np.testing.assert_allclose(
                np.asarray(wrapped.move_costs_tm1), [0.0, 0.0, 11.0], atol=1e-5
            )
            np.testing.assert_allclose(
                np.asarray(wrapped.action_costs), [0.0, 11.0, 5.0], atol=1e-5
            )
        else:
            np.testing.assert_allclose(
                np.asarray(wrapped.move_costs), [11.0, 16.0, 18.0], atol=1e-5
            )
            np.testing.assert_allclose(
                np.asarray(wrapped.move_costs_tm1), [0.0, 11.0, 16.0], atol=1e-5
            )
            np.testing.assert_allclose(
                np.asarray(wrapped.action_costs), [11.0, 5.0, 2.0], atol=1e-5
            )


def test_get_shuffled_state_filters_inf_cost_dummy_moves() -> None:
    """Author: tinker495.

    Why: Regression test for EC15 verifying _get_shuffled_state filters
    jnp.isfinite(costs) in both irreversible and reversible branches (and on
    isolated states with zero finite moves) so invalid inf-cost moves never
    enter corrupted dummy states or mask valid backtracking escapes.
    """
    from xtructure import FieldDescriptor, Xtructurable

    from puxle.core.puzzle_base import Puzzle, PuzzleMetadata

    class _DummyInfIrreversiblePuzzle(Puzzle):
        action_size = 4

        def export_metadata(self) -> PuzzleMetadata:
            return PuzzleMetadata("DummyInfIrrev", self.action_size, {})

        def define_state_class(self):
            class State(Xtructurable):
                pos: FieldDescriptor.scalar(dtype=jnp.int32)

            return State

        def get_solve_config(self, key=None, data=None):
            return self.SolveConfig(
                InstanceContext=self.InstanceContext(),
                GoalSpec=self.State(pos=jnp.int32(0)),
            )

        def get_initial_state(self, solve_config, key=None, data=None):
            return self.State(pos=jnp.int32(0))

        # Custom get_actions override (like PDDL) that returns a corrupted dummy
        # state (pos=99) whenever cost is +inf.
        def get_actions(self, solve_config, state, action, filled=True):
            is_valid = filled & (action == 0)
            next_pos = jnp.where(is_valid, 1 - state.pos, jnp.int32(99))
            cost = jnp.where(is_valid, jnp.float32(1.0), jnp.float32(jnp.inf))
            return self.State(pos=next_pos), cost

        def get_string_parser(self):
            return lambda state, **kwargs: str(int(state.pos))

        def get_img_parser(self):
            return lambda state, **kwargs: np.zeros((2, 2, 3), dtype=np.uint8)

    class _DummyInfReversiblePuzzle(Puzzle):
        action_size = 3

        @property
        def inverse_action_map(self):
            return jnp.array([1, 0, 2], dtype=jnp.int32)

        def export_metadata(self) -> PuzzleMetadata:
            return PuzzleMetadata("DummyInfRev", self.action_size, {})

        def define_state_class(self):
            class State(Xtructurable):
                pos: FieldDescriptor.scalar(dtype=jnp.int32)

            return State

        def get_solve_config(self, key=None, data=None):
            return self.SolveConfig(
                InstanceContext=self.InstanceContext(),
                GoalSpec=self.State(pos=jnp.int32(0)),
            )

        def get_initial_state(self, solve_config, key=None, data=None):
            return self.State(pos=jnp.int32(0))

        # Dead-end pair: action 0 moves 0->1 (inf from 1), action 1 moves 1->0
        # (inf from 0), action 2 is always inf returning corrupted dummy state 99.
        def get_actions(self, solve_config, state, action, filled=True):
            valid_0 = filled & (action == 0) & (state.pos == 0)
            valid_1 = filled & (action == 1) & (state.pos == 1)
            is_valid = valid_0 | valid_1
            next_pos = jnp.where(
                valid_0,
                jnp.int32(1),
                jnp.where(valid_1, jnp.int32(0), jnp.int32(99)),
            )
            cost = jnp.where(is_valid, jnp.float32(1.0), jnp.float32(jnp.inf))
            return self.State(pos=next_pos), cost

        def get_string_parser(self):
            return lambda state, **kwargs: str(int(state.pos))

        def get_img_parser(self):
            return lambda state, **kwargs: np.zeros((2, 2, 3), dtype=np.uint8)

    class _AllInfIsolatedPuzzle(_DummyInfIrreversiblePuzzle):
        def get_actions(self, solve_config, state, action, filled=True):
            return self.State(pos=jnp.int32(99)), jnp.float32(jnp.inf)

    irrev = _DummyInfIrreversiblePuzzle()
    rev = _DummyInfReversiblePuzzle()
    isolated = _AllInfIsolatedPuzzle()

    irrev_run = jax.jit(
        jax.vmap(
            lambda k: irrev._get_shuffled_state(
                irrev.get_solve_config(k), irrev.State(pos=jnp.int32(0)), k, 8
            )
        )
    )
    rev_run = jax.jit(
        jax.vmap(
            lambda k: rev._get_shuffled_state(
                rev.get_solve_config(k), rev.State(pos=jnp.int32(0)), k, 8
            )
        )
    )
    seed_keys = jax.random.split(jax.random.PRNGKey(0), 6)
    irrev_positions = np.asarray(irrev_run(seed_keys).pos)
    rev_positions = np.asarray(rev_run(seed_keys).pos)
    assert np.all(np.isin(irrev_positions, [0, 1])), (
        f"Irreversible scramble accepted inf-cost dummy state: {irrev_positions}"
    )
    assert np.all(np.isin(rev_positions, [0, 1])), (
        f"Reversible scramble accepted inf-cost dummy state: {rev_positions}"
    )

    iso_sc = isolated.get_solve_config(jax.random.PRNGKey(0))
    iso_out = isolated._get_shuffled_state(
        iso_sc, isolated.State(pos=jnp.int32(0)), jax.random.PRNGKey(0), num_shuffle=4
    )
    assert int(iso_out.pos) == 0, (
        f"Isolated state must stay unchanged when all moves are inf, got {int(iso_out.pos)}"
    )
