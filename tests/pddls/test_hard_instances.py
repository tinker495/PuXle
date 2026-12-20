# Author: tinker495.
# Why: Replace the 1.5s-per-instance `assert True` BFS spin with deterministic
# 1-step grounding, applicability, state-encoding, and transition invariants on
# all 5 hard PDDL preset instances.

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from puxle.puzzles.adapters.pddl import PDDL


@pytest.mark.parametrize(
    "domain, problem",
    [
        ("blocksworld", "bw-H-01"),
        ("gripper", "gr-H-01"),
        pytest.param("logistics", "lg-H-01", marks=pytest.mark.slow),
        pytest.param("rovers", "rv-H-01", marks=pytest.mark.slow),
        pytest.param("satellite", "st-H-01", marks=pytest.mark.slow),
    ],
)
def test_hard_instances_grounding_and_transition_invariants(domain: str, problem: str):
    """Author: tinker495.

    Why: Verifies hard PDDL benchmarks ground cleanly with non-empty atoms and
    actions, encode valid unsolved initial states, respect filled=False cost
    blocking, and satisfy exact STRIPS add/delete semantics on applicable 1-step
    transitions with get_actions == get_neighbours parity.
    """
    env = PDDL(domain, problem)
    assert env.num_atoms > 0
    assert env.num_actions > 0
    assert env.action_size == env.num_actions

    solve_config, initial_state = env.get_inits(jax.random.PRNGKey(0))
    assert not bool(env.is_solved(solve_config, initial_state)), (
        f"Hard instance {domain}/{problem} must not start solved"
    )
    init_atoms = env.state_to_atom_set(initial_state)
    assert len(init_atoms) > 0, f"{domain}/{problem} initial state has no true atoms"
    assert init_atoms.issubset(set(env.grounded_atoms))

    # filled=False must block every action with +inf cost.
    _, blocked_costs = env.get_neighbours(solve_config, initial_state, filled=False)
    assert blocked_costs.shape == (env.action_size,)
    assert bool(jnp.all(jnp.isposinf(blocked_costs)))

    # filled=True must find at least one applicable action matching STRIPS preconditions/effects.
    neighbors, costs = env.get_neighbours(solve_config, initial_state, filled=True)
    applicable_indices = jnp.where(jnp.isfinite(costs))[0]
    assert len(applicable_indices) > 0, (
        f"Hard instance {domain}/{problem} has no applicable actions from initial state"
    )

    first_idx = int(applicable_indices[0])
    action_def = env.grounded_actions[first_idx]
    assert set(action_def["preconditions"]).issubset(init_atoms)
    assert set(action_def.get("neg_preconditions", ())).isdisjoint(init_atoms)

    next_from_nbr = jax.tree_util.tree_map(lambda x: x[first_idx], neighbors)
    next_from_act, act_cost = env.get_actions(
        solve_config,
        initial_state,
        jnp.asarray(first_idx, dtype=jnp.int32),
        filled=True,
    )
    assert next_from_act == next_from_nbr
    assert jnp.array_equal(act_cost, costs[first_idx])

    expected_next_atoms = (init_atoms - set(action_def["effects"]["delete"])) | set(
        action_def["effects"]["add"]
    )
    assert env.state_to_atom_set(next_from_nbr) == expected_next_atoms
