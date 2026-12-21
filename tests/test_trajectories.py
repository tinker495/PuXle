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
