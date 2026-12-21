from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from puxle.puzzles.adapters.pddl import PDDL

BASE_DIR = Path(__file__).resolve().parents[1] / "pddl_data"


class TestPDDLFeatures:
    def test_constants(self):
        domain_file = str(BASE_DIR / "constants" / "domain.pddl")
        problem_file = str(BASE_DIR / "constants" / "problem.pddl")

        # This should succeed if constants are handled, or fail if not
        puzzle = PDDL(domain_file, problem_file)

        # Verify constants are in objects map or grounded atoms
        # c1 is a constant, o1 is an object
        # Atoms should include (has c1) and (has o1)

        atoms = set(puzzle.grounded_atoms)
        assert "(has c1)" in atoms
        assert "(has o1)" in atoms

    def test_negative_preconditions(self):
        """Author: tinker495.

        Why: Verifies negative precondition `(not (on s1))` both permits
        `toggle-on` in the empty state AND blocks `toggle-on` once `(on s1)`
        holds (so deleting `pre_neg_mask` fails immediately).
        """
        domain_file = str(BASE_DIR / "negative" / "domain.pddl")
        problem_file = str(BASE_DIR / "negative" / "problem.pddl")

        puzzle = PDDL(domain_file, problem_file)
        solve_config, init_state = puzzle.get_inits(jax.random.PRNGKey(0))

        toggle_on_idx = -1
        toggle_off_idx = -1
        for i, action in enumerate(puzzle.grounded_actions):
            if action["name"] == "toggle-on":
                toggle_on_idx = i
            elif action["name"] == "toggle-off":
                toggle_off_idx = i

        assert toggle_on_idx >= 0
        assert toggle_off_idx >= 0

        # Empty initial state: (on s1) is False -> toggle-on applicable, toggle-off blocked.
        neighbors, costs = puzzle.get_neighbours(solve_config, init_state, filled=True)
        assert bool(jnp.isfinite(costs[toggle_on_idx])), (
            "toggle-on must be applicable when (on s1) is false"
        )
        assert bool(jnp.isinf(costs[toggle_off_idx])), (
            "toggle-off must be blocked when (on s1) is false"
        )

        # Apply toggle-on -> state where (on s1) is True.
        on_state = jax.tree_util.tree_map(lambda x: x[toggle_on_idx], neighbors)
        assert puzzle.state_to_atom_set(on_state) == {"(on s1)"}
        assert bool(puzzle.is_solved(solve_config, on_state))

        # With (on s1) True, negative precondition (not (on s1)) MUST block toggle-on
        # while positive precondition (on s1) enables toggle-off.
        on_neighbors, on_costs = puzzle.get_neighbours(
            solve_config, on_state, filled=True
        )
        assert bool(jnp.isinf(on_costs[toggle_on_idx])), (
            "toggle-on must be blocked by negative precondition when (on s1) is true"
        )
        assert bool(jnp.isfinite(on_costs[toggle_off_idx])), (
            "toggle-off must be applicable when (on s1) is true"
        )

        off_state = jax.tree_util.tree_map(lambda x: x[toggle_off_idx], on_neighbors)
        assert puzzle.state_to_atom_set(off_state) == set()

    def test_equality(self):
        domain_file = str(BASE_DIR / "equality" / "domain.pddl")
        problem_file = str(BASE_DIR / "equality" / "problem.pddl")

        puzzle = PDDL(domain_file, problem_file)

        # Grounded actions should NOT include move l1 l1
        # Because (not (= ?from ?to))

        found_self_loop = False
        for action in puzzle.grounded_actions:
            if action["name"] == "move":
                params = action["parameters"]
                if params[0] == params[1]:
                    found_self_loop = True
                    break

        assert not found_self_loop, (
            "Equality constraint 'not =' should prevent self-loop action"
        )

    def test_zero_arity_formatting(self):
        domain_file = str(BASE_DIR / "zero_arity" / "domain.pddl")
        problem_file = str(BASE_DIR / "zero_arity" / "problem.pddl")

        puzzle = PDDL(domain_file, problem_file)

        # Atom should be "(light-on)", NOT "(light-on )"
        assert "(light-on)" in puzzle.grounded_atoms
        assert "(light-on )" not in puzzle.grounded_atoms

    def test_either_type_grounding(self):
        domain_file = str(BASE_DIR / "either_move" / "domain.pddl")
        problem_file = str(BASE_DIR / "either_move" / "problem.pddl")

        puzzle = PDDL(domain_file, problem_file)

        # Union type `(either room hall)` should cover both object sets.
        assert "(at r1)" in set(puzzle.grounded_atoms)
        assert "(at h1)" in set(puzzle.grounded_atoms)

        grounded_action_strs = {
            f"({a['name']} {' '.join(a['parameters'])})"
            for a in puzzle.grounded_actions
        }
        assert "(mark r1)" in grounded_action_strs
        assert "(mark h1)" in grounded_action_strs

    def test_disjunctive_precondition_is_rejected(self):
        domain_file = str(BASE_DIR / "disjunctive" / "domain.pddl")
        problem_file = str(BASE_DIR / "disjunctive" / "problem.pddl")

        with pytest.raises(ValueError, match="Disjunctive preconditions"):
            PDDL(domain_file, problem_file)

    def test_negative_goal_is_rejected(self):
        domain_file = str(BASE_DIR / "negative_goal" / "domain.pddl")
        problem_file = str(BASE_DIR / "negative_goal" / "problem.pddl")

        with pytest.raises(ValueError, match="Negative goals"):
            PDDL(domain_file, problem_file)
