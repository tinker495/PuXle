# Author: tinker495.
# Why: Shared behavioral contract oracle for all Puzzle implementations (native
# puzzles and adapters) covering cost positivity/dtype, _apply vs _get_neighbours
# parity, batched_* vs vmap parity, inverse-neighbour round-trips/involution,
# target/hindsight transforms, and replay_actions scalar vs 16-wide scan parity.

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from puxle.core.puzzle_base import Puzzle


def assert_trees_equal(left, right, context: str = "") -> None:
    left_leaves, left_def = jax.tree_util.tree_flatten(left)
    right_leaves, right_def = jax.tree_util.tree_flatten(right)
    assert left_def == right_def, f"{context}: pytree structure mismatch"
    for idx, (lhs, rhs) in enumerate(zip(left_leaves, right_leaves)):
        assert np.array_equal(np.asarray(lhs), np.asarray(rhs)), (
            f"{context}: leaf {idx} mismatch: {lhs!r} != {rhs!r}"
        )


def _slice_tree(tree, idx: int):
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def _slice_tree_np(tree, idx: int):
    return jax.tree_util.tree_map(lambda x: np.asarray(x)[idx], tree)


def _slice_tree_axis1_np(tree, idx: int):
    return jax.tree_util.tree_map(lambda x: np.asarray(x)[:, idx], tree)


def _stack_trees(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *trees)


def _scalar_replay_oracle(puzzle: Puzzle, solve_config, state, actions: list[int]):
    """Independent scalar step-by-step replay oracle stopping at the first inf cost."""
    current = state
    expected = []
    for action in actions:
        next_state, cost = puzzle.get_actions(
            solve_config, current, jnp.asarray(action, dtype=jnp.int32), filled=True
        )
        step_cost = float(cost)
        if not math.isfinite(step_cost):
            break
        expected.append((next_state, step_cost))
        current = next_state
    return expected


def check_puzzle_contract(
    puzzle: Puzzle,
    *,
    seed: int = 0,
    precomputed_inits: list[tuple[object, object]] | None = None,
    check_replay: bool = True,
) -> None:
    """Verify core Puzzle behavioral contracts on a single puzzle instance."""
    name = type(puzzle).__name__
    key = jax.random.PRNGKey(seed)
    if precomputed_inits is not None and len(precomputed_inits) >= 2:
        inits_list = list(precomputed_inits[:2])
        solve_config, state = inits_list[0]
    else:
        solve_config, state = puzzle.get_inits(key)
        keys = jax.random.split(key, 2)
        inits_list = [puzzle.get_inits(k) for k in keys]

    # 1. Cost positivity, float32 dtype, filled=False blocking, and _apply == _get_neighbours.
    nbr_filled, costs_filled = puzzle.get_neighbours(solve_config, state, filled=True)
    nbr_blocked, costs_blocked = puzzle.get_neighbours(
        solve_config, state, filled=False
    )

    assert costs_filled.shape == (puzzle.action_size,), f"{name}: cost shape mismatch"
    assert costs_filled.dtype == jnp.float32, (
        f"{name}: expected float32 costs, got {costs_filled.dtype}"
    )
    assert costs_blocked.dtype == jnp.float32, (
        f"{name}: expected float32 blocked costs, got {costs_blocked.dtype}"
    )

    costs_filled_np = np.asarray(costs_filled)
    costs_blocked_np = np.asarray(costs_blocked)
    finite_mask = np.isfinite(costs_filled_np)
    assert np.all(np.logical_or(finite_mask, np.isinf(costs_filled_np))), (
        f"{name}: costs must be finite or +inf (no NaNs)"
    )
    assert np.any(finite_mask), f"{name}: at least one action must be finite"
    assert np.all(np.where(finite_mask, costs_filled_np > 0.0, True)), (
        f"{name}: all finite costs must be strictly positive"
    )
    assert np.all(np.isposinf(costs_blocked_np)), (
        f"{name}: filled=False must produce +inf costs"
    )

    for action in range(puzzle.action_size):
        action_arr = jnp.asarray(action, dtype=jnp.int32)
        s_act, c_act = puzzle.get_actions(solve_config, state, action_arr, filled=True)
        assert c_act.dtype == jnp.float32, (
            f"{name}: get_actions cost dtype must be float32"
        )
        assert_trees_equal(
            s_act,
            _slice_tree_np(nbr_filled, action),
            f"{name} action={action} filled=True",
        )
        assert np.array_equal(np.asarray(c_act), costs_filled_np[action]), (
            f"{name}: get_actions vs get_neighbours cost mismatch at action {action}"
        )

        s_blk, c_blk = puzzle.get_actions(solve_config, state, action_arr, filled=False)
        assert_trees_equal(
            s_blk,
            _slice_tree_np(nbr_blocked, action),
            f"{name} action={action} filled=False parity",
        )
        if type(puzzle).get_actions is Puzzle.get_actions:
            assert_trees_equal(
                s_blk, state, f"{name} action={action} filled=False state"
            )
        assert np.isposinf(np.asarray(c_blk)), (
            f"{name}: filled=False action cost must be +inf"
        )

    # 2. batched_* == vmap(*) parity for multi_solve_config in (False, True)
    #    with uniform-True, mixed, and uniform-False 1-D filleds masks.
    batch_size = len(inits_list)
    solve_configs_list = [sc for sc, _ in inits_list]
    states_list = [st for _, st in inits_list]
    batched_configs = _stack_trees(solve_configs_list)
    batched_states = _stack_trees(states_list)
    actions_np = np.arange(batch_size, dtype=np.int32) % puzzle.action_size
    actions_batch = jnp.asarray(actions_np, dtype=jnp.int32)

    mixed_mask = np.zeros(batch_size, dtype=np.bool_)
    mixed_mask[0::2] = True
    filleds_cases = (
        jnp.ones(batch_size, dtype=jnp.bool_),
        jnp.asarray(mixed_mask, dtype=jnp.bool_),
        jnp.zeros(batch_size, dtype=jnp.bool_),
    )

    for multi_sc in (False, True):
        sc_arg = batched_configs if multi_sc else solve_configs_list[0]
        sc_for_item = (
            solve_configs_list if multi_sc else [solve_configs_list[0]] * batch_size
        )

        # batched_is_solved parity
        got_solved = puzzle.batched_is_solved(
            sc_arg, batched_states, multi_solve_config=multi_sc
        )
        exp_solved = np.asarray(
            [
                bool(puzzle.is_solved(sc, st))
                for sc, st in zip(sc_for_item, states_list)
            ],
            dtype=np.bool_,
        )
        assert np.array_equal(np.asarray(got_solved), exp_solved), (
            f"{name}: batched_is_solved mismatch (multi_solve_config={multi_sc})"
        )

        # Precompute scalar oracle outputs once for both filled=True and filled=False.
        exp_nbrs_by_filled = {
            filled_flag: [
                puzzle.get_neighbours(
                    sc_for_item[b], states_list[b], filled=filled_flag
                )
                for b in range(batch_size)
            ]
            for filled_flag in (True, False)
        }
        exp_acts_by_filled = {
            filled_flag: [
                puzzle.get_actions(
                    sc_for_item[b],
                    states_list[b],
                    jnp.asarray(int(actions_np[b]), dtype=jnp.int32),
                    filled=filled_flag,
                )
                for b in range(batch_size)
            ]
            for filled_flag in (True, False)
        }

        for filleds_vec in filleds_cases:
            filleds_bool = [bool(v) for v in np.asarray(filleds_vec)]

            # batched_get_neighbours parity (output shape: (A, B, ...))
            got_nbrs, got_costs = puzzle.batched_get_neighbours(
                sc_arg,
                batched_states,
                filleds=filleds_vec,
                multi_solve_config=multi_sc,
            )
            assert got_costs.shape == (puzzle.action_size, batch_size), (
                f"{name}: batched_get_neighbours costs shape mismatch"
            )
            assert got_costs.dtype == jnp.float32
            got_costs_np = np.asarray(got_costs)
            for b in range(batch_size):
                exp_n, exp_c = exp_nbrs_by_filled[filleds_bool[b]][b]
                assert_trees_equal(
                    _slice_tree_axis1_np(got_nbrs, b),
                    exp_n,
                    f"{name} batched_get_neighbours b={b} multi={multi_sc}",
                )
                assert np.array_equal(got_costs_np[:, b], np.asarray(exp_c)), (
                    f"{name}: batched_get_neighbours cost mismatch b={b} multi={multi_sc}"
                )

            # batched_get_actions parity
            got_act_s, got_act_c = puzzle.batched_get_actions(
                sc_arg,
                batched_states,
                actions_batch,
                filleds=filleds_vec,
                multi_solve_config=multi_sc,
            )
            assert got_act_c.shape == (batch_size,)
            assert got_act_c.dtype == jnp.float32
            got_act_c_np = np.asarray(got_act_c)
            for b in range(batch_size):
                exp_s, exp_c = exp_acts_by_filled[filleds_bool[b]][b]
                assert_trees_equal(
                    _slice_tree_np(got_act_s, b),
                    exp_s,
                    f"{name} batched_get_actions b={b} multi={multi_sc}",
                )
                assert np.array_equal(got_act_c_np[b], np.asarray(exp_c)), (
                    f"{name}: batched_get_actions cost mismatch b={b} multi={multi_sc}"
                )

    # 3. Bi-directional inverse-neighbour round-trip & involution.
    if puzzle.is_reversible:
        inv_map = puzzle.inverse_action_map
        assert inv_map is not None
        inv_map_np = np.asarray(inv_map, dtype=np.int32)
        assert inv_map_np.shape == (puzzle.action_size,)
        # Involution: inv_map[inv_map[i]] == i for every action i.
        assert np.array_equal(inv_map_np[inv_map_np], np.arange(puzzle.action_size)), (
            f"{name}: inverse_action_map is not an involution"
        )
        for action in range(puzzle.action_size):
            if not bool(finite_mask[action]):
                continue
            next_state = _slice_tree(nbr_filled, action)
            inv_nbrs, inv_costs = puzzle.get_inverse_neighbours(
                solve_config, next_state, filled=True
            )
            assert np.isfinite(np.asarray(inv_costs)[action]), (
                f"{name}: inverse neighbour for valid action {action} must be finite"
            )
            assert_trees_equal(
                _slice_tree_np(inv_nbrs, action),
                state,
                f"{name} inverse round-trip for action={action}",
            )
            # Also check inverse_action_map direct forward round-trip.
            rev_state, rev_cost = puzzle.get_actions(
                solve_config,
                next_state,
                jnp.asarray(int(inv_map_np[action]), dtype=jnp.int32),
                filled=True,
            )
            assert np.isfinite(np.asarray(rev_cost))
            assert_trees_equal(
                rev_state,
                state,
                f"{name} inverse_action_map round-trip for action={action}",
            )

    # 4. Target-state transform and hindsight_transform contracts.
    if puzzle.has_target:
        target_state = puzzle.solve_config_to_state_transform(
            solve_config, key=jax.random.PRNGKey(seed + 1)
        )
        assert bool(puzzle.is_solved(solve_config, target_state)), (
            f"{name}: solve_config_to_state_transform output must satisfy is_solved"
        )
        hindsight_sc = puzzle.hindsight_transform(solve_config, state)
        assert bool(puzzle.is_solved(hindsight_sc, state)), (
            f"{name}: state must be solved under its own hindsight_transform config"
        )

    # 5. replay_actions scalar vs 16-wide scan parity across block boundary
    #    (lengths 0, 1, 17 for base-seam puzzles; 0, 1, 3 for custom scalar
    #    get_actions adapters) plus early inf stop when an invalid move exists.
    if not check_replay:
        return
    uses_block_scan = type(puzzle).get_actions is Puzzle.get_actions
    max_trace = 18 if uses_block_scan else 4
    valid_trace: list[int] = []
    early_stop_prefix: list[int] | None = None
    cur = state
    for step_idx in range(max_trace):
        step_nbrs, step_costs = puzzle.get_neighbours(solve_config, cur, filled=True)
        step_costs_np = np.asarray(step_costs)
        finite_actions = np.flatnonzero(np.isfinite(step_costs_np))
        invalid_actions = np.flatnonzero(np.isinf(step_costs_np))
        if (
            early_stop_prefix is None
            and len(invalid_actions) > 0
            and len(valid_trace) >= 2
        ):
            early_stop_prefix = [*valid_trace, int(invalid_actions[0]), 0, 0]
        if len(finite_actions) == 0:
            break
        chosen = int(finite_actions[step_idx % len(finite_actions)])
        valid_trace.append(chosen)
        cur = _slice_tree(step_nbrs, chosen)

    candidate_lengths = (0, 1, 17) if uses_block_scan else (0, 1, 3)
    test_lengths = [
        length for length in candidate_lengths if length <= len(valid_trace)
    ]
    for length in test_lengths:
        seq = valid_trace[:length]
        got = list(puzzle.replay_actions(solve_config, state, seq))
        exp = _scalar_replay_oracle(puzzle, solve_config, state, seq)
        assert len(got) == len(exp), (
            f"{name}: replay_actions length mismatch for n={length}: {len(got)} != {len(exp)}"
        )
        for step_i, ((gs, gc), (es, ec)) in enumerate(zip(got, exp)):
            assert_trees_equal(gs, es, f"{name} replay n={length} step={step_i}")
            assert math.isclose(gc, ec, rel_tol=1e-6, abs_tol=1e-6), (
                f"{name}: replay cost mismatch n={length} step={step_i}: {gc} != {ec}"
            )

    if early_stop_prefix is not None:
        got_stop = list(puzzle.replay_actions(solve_config, state, early_stop_prefix))
        exp_stop = _scalar_replay_oracle(puzzle, solve_config, state, early_stop_prefix)
        assert len(got_stop) == len(exp_stop), (
            f"{name}: replay_actions early-inf stop length mismatch"
        )
        for step_i, ((gs, gc), (es, ec)) in enumerate(zip(got_stop, exp_stop)):
            assert_trees_equal(gs, es, f"{name} replay early-stop step={step_i}")
            assert math.isclose(gc, ec, rel_tol=1e-6, abs_tol=1e-6)
