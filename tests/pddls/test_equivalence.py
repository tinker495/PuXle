# Author: tinker495.
# Why: Cross-validate PDDL grounding, applicability, successor transitions,
# goal satisfaction, plan execution, static predicate preservation, and action
# strings against the independent ReferenceSTRIPS oracle (never reusing SUT
# action definitions as the oracle and never swallowing mismatches).

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tests.pddls.data_specs import DATA_SPECS

_SPECS_WITH_STATIC_PREDICATES = [s for s in DATA_SPECS if s.name != "toggle"]


class TestPDDLEquivalence:
    """STRIPS semantics cross-validation tests against independent ReferenceSTRIPS."""

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_grounding_equivalence(self, pddl_spec_pairs, spec):
        """Author: tinker495. Why: Verify grounded atom and action sets match oracle."""
        puzzle, reference = pddl_spec_pairs[spec.name]

        assert len(reference.grounded_atoms) == puzzle.num_atoms
        assert len(reference.grounded_actions) == puzzle.num_actions
        assert set(puzzle.grounded_atoms) == reference.grounded_atoms

        our_action_keys = {
            (a["name"], tuple(a["parameters"])) for a in puzzle.grounded_actions
        }
        ref_action_keys = set(reference.action_by_key().keys())
        assert our_action_keys == ref_action_keys

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_applicability_equivalence(self, pddl_spec_pairs, spec):
        """Author: tinker495.

        Why: Verifies action applicability matches reference.grounded_actions
        (NOT SUT's own action metadata) at initial and reachable successor states.
        """
        puzzle, reference = pddl_spec_pairs[spec.name]
        solve_config, initial_state = puzzle.get_inits(jax.random.PRNGKey(42))

        _assert_applicability_matches_oracle(
            puzzle, reference, solve_config, initial_state, "initial"
        )

        current_state = initial_state
        for step in range(3):
            neighbors, costs = puzzle.get_neighbours(
                solve_config, current_state, filled=True
            )
            applicable = jnp.isfinite(costs)
            if not jnp.any(applicable):
                break
            action_idx = int(jnp.where(applicable)[0][0])
            current_state = jax.tree_util.tree_map(lambda x: x[action_idx], neighbors)
            _assert_applicability_matches_oracle(
                puzzle, reference, solve_config, current_state, f"step_{step + 1}"
            )

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_successor_equivalence(self, pddl_spec_pairs, spec):
        """Author: tinker495.

        Why: Verifies decoded successor atom sets exactly equal
        reference.apply_action(...) for every applicable action using
        reference.grounded_actions as the independent oracle.
        """
        puzzle, reference = pddl_spec_pairs[spec.name]
        solve_config, initial_state = puzzle.get_inits(jax.random.PRNGKey(42))

        _assert_successors_match_oracle(
            puzzle, reference, solve_config, initial_state, "initial"
        )

        current_state = initial_state
        for step in range(2):
            neighbors, costs = puzzle.get_neighbours(
                solve_config, current_state, filled=True
            )
            applicable = jnp.isfinite(costs)
            if not jnp.any(applicable):
                break
            action_idx = int(jnp.where(applicable)[0][0])
            current_state = jax.tree_util.tree_map(lambda x: x[action_idx], neighbors)
            _assert_successors_match_oracle(
                puzzle, reference, solve_config, current_state, f"step_{step + 1}"
            )

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_goal_equivalence(self, pddl_spec_pairs, spec):
        """Author: tinker495.

        Why: Tracks the reference state atom set alongside JAX transitions and
        asserts puzzle.is_solved equals reference.is_goal_satisfied at every step.
        """
        puzzle, reference = pddl_spec_pairs[spec.name]
        ref_by_key = reference.action_by_key()
        solve_config, initial_state = puzzle.get_inits(jax.random.PRNGKey(42))

        ref_atoms = set(reference.initial_atoms)
        assert puzzle.state_to_atom_set(initial_state) == ref_atoms
        assert bool(puzzle.is_solved(solve_config, initial_state)) == (
            reference.is_goal_satisfied(ref_atoms)
        )

        current_state = initial_state
        for step in range(3):
            neighbors, costs = puzzle.get_neighbours(
                solve_config, current_state, filled=True
            )
            applicable = jnp.isfinite(costs)
            if not jnp.any(applicable):
                break
            action_idx = int(jnp.where(applicable)[0][0])
            our_action = puzzle.grounded_actions[action_idx]
            ref_action = ref_by_key[
                (our_action["name"], tuple(our_action["parameters"]))
            ]
            ref_atoms = reference.apply_action(ref_action, ref_atoms)
            current_state = jax.tree_util.tree_map(lambda x: x[action_idx], neighbors)

            assert puzzle.state_to_atom_set(current_state) == ref_atoms, (
                f"State drift at step {step + 1}"
            )
            assert bool(puzzle.is_solved(solve_config, current_state)) == (
                reference.is_goal_satisfied(ref_atoms)
            ), f"Goal satisfaction mismatch at step {step + 1}"

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_plan_equivalence(self, pddl_spec_pairs, spec):
        """Author: tinker495.

        Why: Executes the independent BFS oracle's plan through PDDL and fails
        immediately (never skips) if any oracle action is missing or blocked.
        """
        puzzle, reference = pddl_spec_pairs[spec.name]
        solve_config, initial_state = puzzle.get_inits(jax.random.PRNGKey(42))

        ref_plan = reference.bfs_search(max_depth=6)

        if ref_plan is not None:
            current_state = initial_state
            ref_atoms = set(reference.initial_atoms)
            for action in ref_plan:
                action_idx = _find_action_index(puzzle, action)
                if action_idx is None:
                    pytest.fail(
                        f"Could not find oracle action {action['name']} "
                        f"{action['parameters']} in PDDL grounded_actions"
                    )

                neighbors, costs = puzzle.get_neighbours(
                    solve_config, current_state, filled=True
                )
                if not bool(jnp.isfinite(costs[action_idx])):
                    pytest.fail(
                        f"Oracle action {action['name']} {action['parameters']} "
                        "not applicable in PDDL"
                    )

                current_state = jax.tree_util.tree_map(
                    lambda x: x[action_idx], neighbors
                )
                ref_atoms = reference.apply_action(action, ref_atoms)
                assert puzzle.state_to_atom_set(current_state) == ref_atoms

            assert bool(puzzle.is_solved(solve_config, current_state)), (
                "Plan execution should reach goal in PDDL"
            )
        else:
            current_state = initial_state
            for _ in range(6):
                if bool(puzzle.is_solved(solve_config, current_state)):
                    pytest.fail("PDDL found a solution when reference found none")
                neighbors, costs = puzzle.get_neighbours(
                    solve_config, current_state, filled=True
                )
                applicable = jnp.isfinite(costs)
                if not jnp.any(applicable):
                    break
                action_idx = int(jnp.where(applicable)[0][0])
                current_state = jax.tree_util.tree_map(
                    lambda x: x[action_idx], neighbors
                )

    @pytest.mark.parametrize(
        "spec", _SPECS_WITH_STATIC_PREDICATES, ids=lambda s: s.name
    )
    def test_static_predicate_preservation(self, pddl_spec_pairs, spec):
        """Author: tinker495.

        Why: Verifies static predicates stay invariant across transitions on
        all domains that declare static predicates (zero skips).
        """
        puzzle, reference = pddl_spec_pairs[spec.name]
        solve_config, initial_state = puzzle.get_inits(jax.random.PRNGKey(42))

        dynamic_predicates = set()
        for action in reference.grounded_actions:
            for atom in action["add_effects"] | action["delete_effects"]:
                pred_name = atom.strip("()").split(" ")[0]
                dynamic_predicates.add(pred_name)

        all_predicates = {
            atom.strip("()").split(" ")[0] for atom in reference.grounded_atoms
        }
        static_predicates = all_predicates - dynamic_predicates
        assert static_predicates, f"Expected static predicates in {spec.name}"

        current_state = initial_state
        initial_static_values = _get_static_predicate_values(
            puzzle, current_state, static_predicates
        )

        for _ in range(3):
            neighbors, costs = puzzle.get_neighbours(
                solve_config, current_state, filled=True
            )
            applicable = jnp.isfinite(costs)
            if not jnp.any(applicable):
                break
            action_idx = int(jnp.where(applicable)[0][0])
            current_state = jax.tree_util.tree_map(lambda x: x[action_idx], neighbors)
            current_static_values = _get_static_predicate_values(
                puzzle, current_state, static_predicates
            )
            for pred, value in current_static_values.items():
                assert value == initial_static_values[pred], (
                    f"Static predicate {pred} changed from {initial_static_values[pred]} to {value}"
                )

    @pytest.mark.parametrize("spec", DATA_SPECS, ids=lambda s: s.name)
    def test_action_string_normalization(self, pddl_spec_pairs, spec):
        """Author: tinker495. Why: Verify action_to_string set matches reference oracle."""
        puzzle, reference = pddl_spec_pairs[spec.name]

        assert len(puzzle.grounded_actions) == len(reference.grounded_actions)
        our_strings = {
            puzzle.action_to_string(i, colored=False).replace(" ", "")
            for i in range(puzzle.action_size)
        }
        ref_strings = {
            (
                f"({a['name']} {' '.join(a['parameters'])})"
                if a["parameters"]
                else f"({a['name']})"
            ).replace(" ", "")
            for a in reference.grounded_actions
        }
        assert our_strings == ref_strings


def _assert_applicability_matches_oracle(
    puzzle, reference, solve_config, state, state_name: str
) -> None:
    _, costs = puzzle.get_neighbours(solve_config, state, filled=True)
    state_atoms = puzzle.state_to_atom_set(state)
    ref_by_key = reference.action_by_key()

    for i, (our_action, cost) in enumerate(zip(puzzle.grounded_actions, costs)):
        key = (our_action["name"], tuple(our_action["parameters"]))
        assert key in ref_by_key, f"SUT action {key} missing from ReferenceSTRIPS"
        ref_action = ref_by_key[key]

        our_applicable = bool(jnp.isfinite(cost))
        ref_applicable = reference.is_applicable(ref_action, state_atoms)
        assert our_applicable == ref_applicable, (
            f"Applicability mismatch for action {i} ({key}) in {state_name}: "
            f"ours={our_applicable}, reference={ref_applicable}"
        )


def _assert_successors_match_oracle(
    puzzle, reference, solve_config, state, state_name: str
) -> None:
    neighbors, costs = puzzle.get_neighbours(solve_config, state, filled=True)
    state_atoms = puzzle.state_to_atom_set(state)
    ref_by_key = reference.action_by_key()

    for i, (our_action, cost) in enumerate(zip(puzzle.grounded_actions, costs)):
        if not bool(jnp.isfinite(cost)):
            continue
        key = (our_action["name"], tuple(our_action["parameters"]))
        assert key in ref_by_key, f"SUT action {key} missing from ReferenceSTRIPS"
        ref_action = ref_by_key[key]

        our_successor = jax.tree_util.tree_map(lambda x: x[i], neighbors)
        our_successor_atoms = puzzle.state_to_atom_set(our_successor)
        ref_successor_atoms = reference.apply_action(ref_action, state_atoms)

        assert our_successor_atoms == ref_successor_atoms, (
            f"Successor atom mismatch for action {i} ({key}) in {state_name}: "
            f"ours={our_successor_atoms}, reference={ref_successor_atoms}"
        )


def _find_action_index(puzzle, action):
    target_params = list(action["parameters"])
    for i, our_action in enumerate(puzzle.grounded_actions):
        if (
            our_action["name"] == action["name"]
            and our_action["parameters"] == target_params
        ):
            return i
    return None


def _get_static_predicate_values(puzzle, state, static_predicates):
    return {
        pred: puzzle.static_predicate_profile(state, pred) for pred in static_predicates
    }
