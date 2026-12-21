# Author: tinker495.
# Why: Verify all discovered native Puzzle subclasses using cached small
# fixtures (avoiding repeated default-size JIT recompilation), enforce real
# batched_* == vmap(*) parity without swallowing exceptions, and lazy-import
# cayleypy inside CayleyPuzzle tests to avoid 1.8s collection overhead and
# prevent skipping the entire module when optional torch is absent.

from __future__ import annotations

import inspect
from typing import List, Type

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtructure.core.layout import get_type_layout

from puxle.core.puzzle_base import Puzzle
from tests._contracts import assert_trees_equal

_NO_DEFAULT_CTOR: frozenset[str] = frozenset(
    {"CayleyPuzzle", "PDDL", "WorldModelPuzzle"}
)

# Small constructor kwargs for fast Tier 1 JIT compilation of discovered puzzles.
_SMALL_KWARGS: dict[str, dict[str, object]] = {
    "DotKnot": {"size": 4, "color_num": 1},
    "LightsOut": {"size": 3, "initial_shuffle": 4},
    "LightsOutRandom": {"size": 3, "initial_shuffle": 4},
    "Maze": {"size": 7},
    "PancakeSorting": {"size": 6},
    "Room": {"size": 5},
    "RubiksCube": {"size": 2, "initial_shuffle": 4},
    "RubiksCubeRandom": {"size": 2, "initial_shuffle": 4},
    "SlidePuzzle": {"size": 3},
    "SlidePuzzleHard": {"size": 3},
    "SlidePuzzleRandom": {"size": 3},
    "Sokoban": {},
    "SokobanHard": {},
    "TSP": {"size": 5},
    "TopSpin": {"size": 6, "turnstile_size": 4},
    "TowerOfHanoi": {"size": 3},
}


def discover_puzzle_classes() -> List[Type[Puzzle]]:
    """Dynamically discover all default-constructible puzzle classes from puxle.puzzles."""
    import puxle.puzzles as puzzles_module

    puzzle_classes = []
    for attr_name in sorted(dir(puzzles_module)):
        if attr_name in _NO_DEFAULT_CTOR:
            continue
        attr = getattr(puzzles_module, attr_name)
        if inspect.isclass(attr) and issubclass(attr, Puzzle) and attr != Puzzle:
            puzzle_classes.append(attr)
    return puzzle_classes


@pytest.fixture(scope="module")
def puzzle_instances(small_default_ctor_puzzles):
    """Author: tinker495.

    Why: Reuses session-scoped small native and variant puzzles so JIT
    compilation happens once across the entire test session.
    """
    instances: dict[str, Puzzle] = {}
    for cls in discover_puzzle_classes():
        name = cls.__name__
        if name in small_default_ctor_puzzles:
            instances[name] = small_default_ctor_puzzles[name]
        else:
            instances[name] = cls(**_SMALL_KWARGS.get(name, {}))
    return instances


@pytest.fixture(scope="module")
def puzzle_inits(puzzle_instances, small_all_puzzle_batches):
    """Author: tinker495.

    Why: Reuse session-cached initial (solve_config, state) pairs for base
    puzzles and compute once for *Random/*Hard variants so validation tests do
    not re-run scramble while_loops or maze generation on every test method.
    """
    key = jax.random.PRNGKey(42)
    return {
        name: (
            small_all_puzzle_batches[name][0]
            if name in small_all_puzzle_batches
            else puzzle.get_inits(key)
        )
        for name, puzzle in puzzle_instances.items()
    }


class TestPuzzleValidation:
    """Comprehensive test suite for all default-constructible puzzles in puxle.puzzles."""

    @pytest.fixture
    def rng_key(self):
        return jax.random.PRNGKey(42)

    def test_puzzle_instantiation(self, puzzle_instances):
        """Author: tinker495. Why: Verify State/SolveConfig layout and positive action_size."""
        for name, puzzle in puzzle_instances.items():
            assert isinstance(puzzle, Puzzle), f"{name} should inherit from Puzzle"
            assert hasattr(puzzle, "State"), f"{name} should define State class"
            assert hasattr(puzzle, "SolveConfig"), (
                f"{name} should define SolveConfig class"
            )
            assert get_type_layout(puzzle.SolveConfig).field_names == (
                "InstanceContext",
                "GoalSpec",
            )
            assert puzzle.action_size is not None and puzzle.action_size > 0, (
                f"{name} should have positive action_size"
            )

    def test_state_generation(
        self, puzzle_instances, puzzle_inits, slide_puzzle_small, rng_key
    ):
        """Author: tinker495. Why: Verify solve_config, initial_state, and get_inits types."""
        for name, puzzle in puzzle_instances.items():
            solve_config2, initial_state2 = puzzle_inits[name]
            assert isinstance(solve_config2, puzzle.SolveConfig), name
            assert isinstance(initial_state2, puzzle.State), name

        solve_config = slide_puzzle_small.get_solve_config(key=rng_key)
        assert isinstance(solve_config, slide_puzzle_small.SolveConfig)
        initial_state = slide_puzzle_small.get_initial_state(solve_config, key=rng_key)
        assert isinstance(initial_state, slide_puzzle_small.State)

    def test_neighbor_generation(self, puzzle_instances, puzzle_inits):
        """Author: tinker495. Why: Verify finite/inf cost validity and filled=False blocking."""
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]

            neighbor_states, costs = puzzle.get_neighbours(
                solve_config, initial_state, filled=True
            )
            costs_np = np.asarray(costs)
            assert (
                neighbor_states is not None and len(costs_np) == puzzle.action_size
            ), name

            finite_costs = np.isfinite(costs_np)
            assert np.all(np.logical_or(finite_costs, np.isinf(costs_np))), name
            assert np.any(finite_costs), f"{name}: at least some moves must be finite"

            _, costs_unfilled = puzzle.get_neighbours(
                solve_config, initial_state, filled=False
            )
            assert np.all(np.isinf(np.asarray(costs_unfilled))), name

    def test_action_transitions(self, puzzle_instances, puzzle_inits):
        """Author: tinker495. Why: Ensure get_actions agrees with get_neighbours."""
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]

            neighbours_filled, costs_filled = puzzle.get_neighbours(
                solve_config, initial_state, filled=True
            )
            neighbours_blocked, costs_blocked = puzzle.get_neighbours(
                solve_config, initial_state, filled=False
            )
            costs_filled_np = np.asarray(costs_filled)
            costs_blocked_np = np.asarray(costs_blocked)

            for action_idx in range(min(puzzle.action_size, 3)):
                action = jnp.asarray(action_idx, dtype=jnp.int32)
                next_state, action_cost = puzzle.get_actions(
                    solve_config, initial_state, action, filled=True
                )
                expected_state = jax.tree_util.tree_map(
                    lambda x, idx=action_idx: np.asarray(x)[idx], neighbours_filled
                )
                assert_trees_equal(
                    next_state, expected_state, f"{name} action={action_idx}"
                )
                assert np.array_equal(
                    np.asarray(action_cost), costs_filled_np[action_idx]
                ), name

                blocked_state, blocked_cost = puzzle.get_actions(
                    solve_config, initial_state, action, filled=False
                )
                expected_blocked = jax.tree_util.tree_map(
                    lambda x, idx=action_idx: np.asarray(x)[idx], neighbours_blocked
                )
                assert_trees_equal(
                    blocked_state, expected_blocked, f"{name} action={action_idx}"
                )
                assert np.array_equal(
                    np.asarray(blocked_cost), costs_blocked_np[action_idx]
                ), name
                assert np.isinf(costs_blocked_np[action_idx]), name

    def test_get_neighbours_matches_get_actions(self, puzzle_instances, puzzle_inits):
        """Author: tinker495.

        Why: Exhaustively cross-checks get_neighbours against per-action
        get_actions for every action of every discovered puzzle in Tier 1 PR CI
        using session-cached small fixtures and initial states.
        """
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]

            neighbours_filled, costs_filled = puzzle.get_neighbours(
                solve_config, initial_state, filled=True
            )
            neighbours_blocked, costs_blocked = puzzle.get_neighbours(
                solve_config, initial_state, filled=False
            )

            manual_states, manual_costs = [], []
            manual_states_blocked, manual_costs_blocked = [], []
            for action_idx in range(puzzle.action_size):
                action = jnp.asarray(action_idx, dtype=jnp.int32)
                ns, nc = puzzle.get_actions(
                    solve_config, initial_state, action, filled=True
                )
                bs, bc = puzzle.get_actions(
                    solve_config, initial_state, action, filled=False
                )
                manual_states.append(ns)
                manual_costs.append(nc)
                manual_states_blocked.append(bs)
                manual_costs_blocked.append(bc)

            stacked_states = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs, axis=0), *manual_states
            )
            stacked_blocked = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs, axis=0), *manual_states_blocked
            )
            assert_trees_equal(neighbours_filled, stacked_states, f"{name} filled=True")
            assert jnp.array_equal(costs_filled, jnp.stack(manual_costs)), name
            assert_trees_equal(
                neighbours_blocked, stacked_blocked, f"{name} filled=False"
            )
            assert jnp.array_equal(costs_blocked, jnp.stack(manual_costs_blocked)), name

    def test_solution_checking(self, puzzle_instances, puzzle_inits):
        """Author: tinker495. Why: Verify is_solved returns bool and accepts fixed targets."""
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]

            is_solved_initial = puzzle.is_solved(solve_config, initial_state)
            assert isinstance(is_solved_initial, (bool, jnp.bool_, np.bool_)) or (
                hasattr(is_solved_initial, "dtype")
                and is_solved_initial.dtype == jnp.bool_
            ), name

            if puzzle.fixed_target and puzzle.has_target:
                assert bool(puzzle.is_solved(solve_config, solve_config.GoalSpec)), name

    def test_action_strings(self, puzzle_instances):
        """Author: tinker495. Why: Verify action_to_string returns non-empty strings."""
        for name, puzzle in puzzle_instances.items():
            for action in range(puzzle.action_size):
                action_str = puzzle.action_to_string(action)
                assert isinstance(action_str, str) and len(action_str) > 0, name

    def test_string_parsing(self, puzzle_instances, puzzle_inits):
        """Author: tinker495. Why: Verify str(state) and str(solve_config) succeed."""
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]
            state_str = str(initial_state)
            assert isinstance(state_str, str) and len(state_str) > 0, name
            assert isinstance(str(solve_config), str), name

    def test_batched_operations(self, small_native_puzzles, small_all_puzzle_batches):
        """Author: tinker495.

        Why: Verifies batched_is_solved, batched_get_neighbours, and
        batched_get_actions match scalar per-element outputs on genuinely
        batched states with 1-D filleds masks across all 11 native puzzle
        families (no swallowed exceptions; *Random/*Hard inherit batched_*
        unchanged from their base classes).
        """
        batch_size = 2
        filleds_np = np.array([True, False], dtype=np.bool_)
        filleds = jnp.asarray(filleds_np, dtype=jnp.bool_)

        for name, puzzle in small_native_puzzles.items():
            inits = small_all_puzzle_batches[name]
            scs = [sc for sc, _ in inits]
            sts = [st for _, st in inits]
            solve_configs = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs, axis=0), *scs
            )
            states = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *sts)
            single_sc = scs[0]
            actions_np = np.arange(batch_size, dtype=np.int32) % puzzle.action_size
            actions = jnp.asarray(actions_np, dtype=jnp.int32)

            # Single solve_config mode
            got_solved = puzzle.batched_is_solved(
                single_sc, states, multi_solve_config=False
            )
            exp_solved = np.asarray(
                [bool(puzzle.is_solved(single_sc, st)) for st in sts], dtype=np.bool_
            )
            assert np.array_equal(np.asarray(got_solved), exp_solved), (
                f"{name}: batched_is_solved (single) mismatch"
            )

            got_nbrs, got_costs = puzzle.batched_get_neighbours(
                single_sc, states, filleds=filleds, multi_solve_config=False
            )
            got_costs_np = np.asarray(got_costs)
            for b in range(batch_size):
                exp_n, exp_c = puzzle.get_neighbours(
                    single_sc, sts[b], filled=bool(filleds_np[b])
                )
                got_n_b = jax.tree_util.tree_map(
                    lambda x, idx=b: np.asarray(x)[:, idx], got_nbrs
                )
                assert_trees_equal(
                    got_n_b, exp_n, f"{name} batched_get_neighbours b={b}"
                )
                assert np.array_equal(got_costs_np[:, b], np.asarray(exp_c)), (
                    f"{name}: batched_get_neighbours costs (single) mismatch b={b}"
                )

            got_act_s, got_act_c = puzzle.batched_get_actions(
                single_sc, states, actions, filleds=filleds, multi_solve_config=False
            )
            got_act_c_np = np.asarray(got_act_c)
            for b in range(batch_size):
                exp_s, exp_c = puzzle.get_actions(
                    single_sc,
                    sts[b],
                    jnp.asarray(int(actions_np[b]), dtype=jnp.int32),
                    filled=bool(filleds_np[b]),
                )
                got_s_b = jax.tree_util.tree_map(
                    lambda x, idx=b: np.asarray(x)[idx], got_act_s
                )
                assert_trees_equal(got_s_b, exp_s, f"{name} batched_get_actions b={b}")
                assert np.array_equal(got_act_c_np[b], np.asarray(exp_c)), (
                    f"{name}: batched_get_actions costs (single) mismatch b={b}"
                )

            # Multi solve_config mode
            got_solved_m = puzzle.batched_is_solved(
                solve_configs, states, multi_solve_config=True
            )
            exp_solved_m = np.asarray(
                [bool(puzzle.is_solved(sc, st)) for sc, st in zip(scs, sts)],
                dtype=np.bool_,
            )
            assert np.array_equal(np.asarray(got_solved_m), exp_solved_m), (
                f"{name}: batched_is_solved (multi) mismatch"
            )

            got_nbrs_m, got_costs_m = puzzle.batched_get_neighbours(
                solve_configs, states, filleds=filleds, multi_solve_config=True
            )
            got_costs_m_np = np.asarray(got_costs_m)
            for b in range(batch_size):
                exp_n, exp_c = puzzle.get_neighbours(
                    scs[b], sts[b], filled=bool(filleds_np[b])
                )
                got_n_b = jax.tree_util.tree_map(
                    lambda x, idx=b: np.asarray(x)[:, idx], got_nbrs_m
                )
                assert_trees_equal(
                    got_n_b, exp_n, f"{name} batched_get_neighbours (multi) b={b}"
                )
                assert np.array_equal(got_costs_m_np[:, b], np.asarray(exp_c)), (
                    f"{name}: batched_get_neighbours costs (multi) mismatch b={b}"
                )

    def test_puzzle_properties(self, puzzle_instances):
        """Author: tinker495. Why: Verify puzzle capability property flags are booleans."""
        for name, puzzle in puzzle_instances.items():
            assert isinstance(puzzle.has_target, bool), name
            assert isinstance(puzzle.fixed_target, bool), name
            assert isinstance(puzzle.is_reversible, bool), name

    def test_inverse_actions(self, puzzle_instances, puzzle_inits):
        """Author: tinker495.

        Why: Verifies full inverse-neighbour round-trips, custom inverse
        implementations, and NotImplementedError contracts across all discovered
        puzzles in Tier 1 PR CI using session-cached small fixtures.
        """
        for name, puzzle in puzzle_instances.items():
            solve_config, initial_state = puzzle_inits[name]

            if puzzle.is_reversible:
                neighbors, costs = puzzle.get_neighbours(
                    solve_config, initial_state, filled=True
                )
                for i in range(puzzle.action_size):
                    if jnp.isfinite(costs[i]):
                        next_state = jax.tree_util.tree_map(lambda x: x[i], neighbors)
                        inv_neighbors, _ = puzzle.get_inverse_neighbours(
                            solve_config, next_state, filled=True
                        )
                        state_after_inverse = jax.tree_util.tree_map(
                            lambda x: x[i], inv_neighbors
                        )
                        assert state_after_inverse == initial_state, (
                            f"{name}: inverse action mismatch for action {i}"
                        )
            else:
                is_custom_inverse = (
                    puzzle.get_inverse_neighbours.__qualname__
                    != Puzzle.get_inverse_neighbours.__qualname__
                )
                if is_custom_inverse:
                    puzzle.get_inverse_neighbours(
                        solve_config, initial_state, filled=True
                    )
                else:
                    with pytest.raises(NotImplementedError):
                        puzzle.get_inverse_neighbours(
                            solve_config, initial_state, filled=True
                        )

    def test_state_equality(
        self, puzzle_instances, puzzle_inits, small_all_puzzle_batches
    ):
        """Author: tinker495. Why: Verify state reflexive equality and boolean comparison."""
        key2 = jax.random.PRNGKey(99)
        for name, puzzle in puzzle_instances.items():
            _, state1 = puzzle_inits[name]
            _, state2 = (
                small_all_puzzle_batches[name][1]
                if name in small_all_puzzle_batches
                else puzzle.get_inits(key2)
            )
            assert state1 == state1, name
            equality_result = state1 == state2
            assert isinstance(equality_result, (bool, jnp.bool_, np.bool_)) or (
                hasattr(equality_result, "dtype") and equality_result.dtype == jnp.bool_
            ), name


# ---------------------------------------------------------------------------
# CayleyPuzzle integration tests — uses session-scoped stubbed CayleyPuzzle so
# all 7 adapter tests run deterministically with zero skips even when optional
# torch (required by cayleypy==0.1.0) is absent in standalone CI. Live cayleypy
# parity is verified in tests/test_cayley_puzzle.py::test_cayleypy_parity.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cayley_puzzle(cayley_perm_small):
    return cayley_perm_small


@pytest.fixture(scope="module")
def cayley_rng():
    return jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def cayley_solve_config(cayley_puzzle, cayley_rng):
    return cayley_puzzle.get_solve_config(key=cayley_rng)


@pytest.fixture(scope="module")
def cayley_state(cayley_puzzle, cayley_solve_config, cayley_rng):
    return cayley_puzzle.get_initial_state(cayley_solve_config, key=cayley_rng)


class TestCayleyPuzzle:
    """Author: tinker495. Why: Live cayleypy graph integration smoke checks."""

    def test_get_neighbours_returns_correct_count(
        self, cayley_puzzle, cayley_solve_config, cayley_state
    ):
        _, costs = cayley_puzzle.get_neighbours(
            cayley_solve_config, cayley_state, filled=True
        )
        assert len(costs) == cayley_puzzle.action_size

    def test_get_neighbours_all_finite_costs(
        self, cayley_puzzle, cayley_solve_config, cayley_state
    ):
        _, costs = cayley_puzzle.get_neighbours(
            cayley_solve_config, cayley_state, filled=True
        )
        assert jnp.all(jnp.isfinite(costs))

    def test_get_neighbours_unfilled_all_inf(
        self, cayley_puzzle, cayley_solve_config, cayley_state
    ):
        _, costs = cayley_puzzle.get_neighbours(
            cayley_solve_config, cayley_state, filled=False
        )
        assert jnp.all(jnp.isinf(costs))

    def test_is_solved_target_state(self, cayley_puzzle, cayley_solve_config):
        assert cayley_puzzle.is_solved(
            cayley_solve_config, cayley_solve_config.GoalSpec
        )

    def test_is_solved_initial_state_bool(
        self, cayley_puzzle, cayley_solve_config, cayley_state
    ):
        result = cayley_puzzle.is_solved(cayley_solve_config, cayley_state)
        assert isinstance(result, (bool, jnp.bool_, np.bool_)) or hasattr(
            result, "dtype"
        )

    def test_inverse_action_map_not_none(self, cayley_puzzle):
        assert cayley_puzzle.inverse_action_map is not None

    def test_inverse_action_map_roundtrip(
        self, cayley_puzzle, cayley_solve_config, cayley_state
    ):
        inv_map = cayley_puzzle.inverse_action_map
        neighbours, _ = cayley_puzzle.get_neighbours(
            cayley_solve_config, cayley_state, filled=True
        )
        for i in range(cayley_puzzle.action_size):
            next_state = jax.tree_util.tree_map(lambda x: x[i], neighbours)
            inv_i = int(inv_map[i])
            inv_neighbours, _ = cayley_puzzle.get_neighbours(
                cayley_solve_config, next_state, filled=True
            )
            recovered = jax.tree_util.tree_map(lambda x: x[inv_i], inv_neighbours)
            assert recovered == cayley_state
