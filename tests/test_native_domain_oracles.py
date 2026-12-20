# Author: tinker495.
# Why: Independent domain-specific mathematical and algorithmic oracles for
# native PuXle puzzles (SlidePuzzle multi-bitwidth packing & solvability parity,
# RubiksCube subgroup orders, LightsOut cross-XOR & GF(2) solvability,
# Sokoban push/block/pull rules, Maze/Room BFS connectivity, TowerOfHanoi
# optimal 7-move solve, and TSP bitpack byte-boundary transitions).

from __future__ import annotations

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from puxle.puzzles import TSP, LightsOut, SlidePuzzle, Sokoban
from tests._contracts import assert_trees_equal


def _independent_slide_solvable(board: list[int], size: int) -> bool:
    """Pure-Python inversion + blank-row parity oracle for N×N sliding puzzle."""
    tiles = [v for v in board if v != 0]
    inversions = sum(
        1
        for i in range(len(tiles))
        for j in range(i + 1, len(tiles))
        if tiles[i] > tiles[j]
    )
    if size % 2 == 1:
        return inversions % 2 == 0
    blank_row = board.index(0) // size
    # For target [1..N^2-1, 0], blank is on bottom row (row = size - 1, odd for even size).
    # Standard even-grid invariant: (blank_row_from_bottom_1_indexed + inversions) is odd,
    # equivalently (blank_row % 2 == 0) XOR (inversions % 2 == 0).
    return (blank_row % 2 == 0) ^ (inversions % 2 == 0)


@pytest.mark.parametrize("size", [2, 3, 4, 5, 6])
def test_slidepuzzle_multi_bitwidth_apply_neighbors_and_solvable_parity(
    slide_puzzle_small, small_all_puzzle_batches, size: int
) -> None:
    """Author: tinker495.

    Why: Exercises every SlidePuzzle bitpacking code path (2-bit byte swap for
    size=2, 4-bit for 3/4, 5-bit for 5, 6-bit for 6) checking _apply ==
    _get_neighbours and cross-validating _solvable against an independent
    inversion/blank-row parity oracle on both solvable and swapped-unsolvable boards.
    """
    if size == 3:
        puzzle = slide_puzzle_small
        solve_config, state = small_all_puzzle_batches["SlidePuzzle"][0]
    else:
        puzzle = SlidePuzzle(size=size)
        solve_config, state = puzzle.get_inits(jax.random.PRNGKey(size))

    nbrs, costs = puzzle.get_neighbours(solve_config, state, filled=True)
    costs_np = np.asarray(costs)
    for action in range(puzzle.action_size):
        s_act, c_act = puzzle.get_actions(
            solve_config, state, jnp.asarray(action, dtype=jnp.int32), filled=True
        )
        assert_trees_equal(
            s_act,
            jax.tree_util.tree_map(lambda x, idx=action: np.asarray(x)[idx], nbrs),
            f"SlidePuzzle({size}) action={action}",
        )
        assert np.array_equal(np.asarray(c_act), costs_np[action])

    # Verify independent solvability oracle agrees on solved, initial, and swapped states.
    solved_board = list(range(1, size * size)) + [0]
    init_board = [int(v) for v in np.asarray(state.board_unpacked)]
    swapped_board = solved_board.copy()
    swapped_board[0], swapped_board[1] = swapped_board[1], swapped_board[0]

    for board in (solved_board, init_board, swapped_board):
        expected = _independent_slide_solvable(board, size)
        board_state = puzzle.State.from_unpacked(
            board=jnp.asarray(board, dtype=jnp.uint8)
        )
        actual = bool(puzzle._solvable(board_state))
        assert actual is expected, (
            f"SlidePuzzle({size}) _solvable mismatch for {board}: {actual} != {expected}"
        )
    assert _independent_slide_solvable(solved_board, size) is True
    assert _independent_slide_solvable(init_board, size) is True
    assert _independent_slide_solvable(swapped_board, size) is False


def test_rubikscube_group_orders(rubikscube3_qtm) -> None:
    """Author: tinker495.

    Why: Verifies 3x3 RubiksCube QTM move semantics against independent group
    theory orders: ord(R) = 4, ord(R U') = 63, ord(R U) = 105, and
    ord(R U R' U') = 6 (both exact closure at order and non-identity on proper
    divisors).
    """
    cube = rubikscube3_qtm
    sc = cube.get_solve_config()
    solved = sc.GoalSpec
    action_by_name = {cube.action_to_string(i): i for i in range(cube.action_size)}

    @jax.jit
    def apply_padded_word(start_state, word_ids, word_len, repeats):
        def rep_body(_, st):
            def inner_body(i, cur):
                nxt, _ = cube.get_actions(sc, cur, word_ids[i], filled=True)
                return nxt

            return jax.lax.fori_loop(0, word_len, inner_body, st)

        return jax.lax.fori_loop(0, repeats, rep_body, start_state)

    def apply_word_times(word: list[str], repeats: int):
        padded = [action_by_name[m] for m in word] + [0] * (4 - len(word))
        return apply_padded_word(
            solved,
            jnp.asarray(padded, dtype=jnp.int32),
            jnp.int32(len(word)),
            jnp.int32(repeats),
        )

    # Exact orders and proper divisors to verify minimal order (not trivial identity).
    cases = [
        (["R"], 4, (1, 2)),
        (["R", "U", "R'", "U'"], 6, (1, 2, 3)),
        (["R", "U'"], 63, (1, 7, 9, 21)),
        (["R", "U"], 105, (1, 15, 21, 35)),
    ]
    for word, exact_order, proper_divisors in cases:
        end_state = apply_word_times(word, exact_order)
        assert bool(cube.is_solved(sc, end_state)), (
            f"Expected {word}^{exact_order} == I"
        )
        for div in proper_divisors:
            mid_state = apply_word_times(word, div)
            assert not bool(cube.is_solved(sc, mid_state)), (
                f"Expected {word}^{div} != I (minimal order is {exact_order})"
            )


def test_lightsout_cross_xor_and_gf2_solvability(lightsout_small) -> None:
    """Author: tinker495.

    Why: Cross-validates LightsOut transitions against an independent 2D
    cross-XOR neighborhood oracle and verifies GF(2) board_is_solvable accepts
    reachable boards while rejecting an explicit unsolvable 4x4 board.
    """
    puzzle = lightsout_small  # size=3
    size = puzzle.size
    sc = puzzle.get_solve_config()
    zero_state = sc.GoalSpec

    for action in range(puzzle.action_size):
        r, c = divmod(action, size)
        expected = np.zeros((size, size), dtype=np.uint8)
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                expected[nr, nc] ^= 1

        next_state, cost = puzzle.get_actions(
            sc, zero_state, jnp.asarray(action, dtype=jnp.int32), filled=True
        )
        assert float(cost) == 1.0
        np.testing.assert_array_equal(
            np.asarray(next_state.board_unpacked, dtype=np.uint8),
            expected.reshape(-1),
        )
        assert puzzle.is_state_solvable(next_state)

    # On 4x4 LightsOut, the GF(2) toggle matrix is rank 12 < 16; specifically
    # the quiet pattern v = [0,1,1,0, 1,0,1,0, 1,1,0,0, 0,0,0,0]? Let's construct
    # an independent nullspace vector of the 4x4 toggle matrix directly over GF(2)
    # and pick a single-bit board e_k with v[k] == 1, which is provably unsolvable.
    n4 = 4
    A = np.zeros((n4 * n4, n4 * n4), dtype=np.uint8)
    for idx in range(n4 * n4):
        r, c = divmod(idx, n4)
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n4 and 0 <= nc < n4:
                A[idx, nr * n4 + nc] = 1

    # Known 4x4 quiet pattern: rows (0,1,1,1), (1,0,1,0), (1,1,0,0), (1,0,0,0)?
    # Verify any non-zero quiet pattern directly by checking (A @ v) % 2 == 0.
    # For 4x4 LightsOut: row0=[1,0,1,0], row1=[1,0,1,0], row2=[0,0,0,0], row3=[1,0,1,0]?
    # Better: compute a guaranteed non-zero vector in ker(A) via GF(2) elimination.
    M = A.copy()
    pivots: list[int] = []
    row = 0
    for col in range(n4 * n4):
        piv = next((r for r in range(row, n4 * n4) if M[r, col]), None)
        if piv is None:
            continue
        M[[row, piv]] = M[[piv, row]]
        for r in range(n4 * n4):
            if r != row and M[r, col]:
                M[r] ^= M[row]
        pivots.append(col)
        row += 1
    free_cols = [c for c in range(n4 * n4) if c not in pivots]
    assert free_cols, "4x4 LightsOut toggle matrix must have non-trivial kernel"
    free_col = free_cols[0]
    null_vec = np.zeros(n4 * n4, dtype=np.uint8)
    null_vec[free_col] = 1
    for r, pcol in enumerate(pivots):
        null_vec[pcol] = M[r, free_col]
    assert np.all((A @ null_vec) % 2 == 0) and int(null_vec.sum()) > 0

    # Any board b with dot(null_vec, b) == 1 (mod 2) has NO solution A x = b over GF(2)
    # because A is symmetric: v^T A x = (A v)^T x = 0 != 1.
    unsolvable = np.zeros(n4 * n4, dtype=np.uint8)
    unsolvable[int(np.argmax(null_vec))] = 1
    assert int((null_vec @ unsolvable) % 2) == 1
    assert LightsOut.board_is_solvable(unsolvable, n4) is False

    # Any reachable linear combination of columns of A IS solvable.
    reachable = (A[:, 0] ^ A[:, 5] ^ A[:, 11]).astype(np.uint8)
    assert LightsOut.board_is_solvable(reachable, n4) is True


def test_sokoban_push_block_and_pull_oracle(sokoban_small) -> None:
    """Author: tinker495.

    Why: Independently verifies Sokoban box pushing into empty space, blocking
    against walls and double boxes, and inverse pull moves on controlled 10x10 boards.
    """
    sk = sokoban_small
    EMPTY = Sokoban.Object.EMPTY.value
    WALL = Sokoban.Object.WALL.value
    PLAYER = Sokoban.Object.PLAYER.value
    BOX = Sokoban.Object.BOX.value

    # Actions: 0=left (0,-1), 1=right (0,+1), 2=up (-1,0), 3=down (+1,0)
    board = np.full((10, 10), WALL, dtype=np.uint8)
    board[1:9, 1:9] = EMPTY
    # Place player at (4, 4), single box to right at (4, 5) with empty (4, 6),
    # double box above at (3, 4) & (2, 4), and wall directly to left at (4, 3).
    board[4, 3] = WALL
    board[4, 4] = PLAYER
    board[4, 5] = BOX
    board[3, 4] = BOX
    board[2, 4] = BOX

    state = sk.State.from_unpacked(
        board=jnp.asarray(board.reshape(-1), dtype=jnp.uint8)
    )
    sc = sk.SolveConfig(InstanceContext=sk.InstanceContext(), GoalSpec=state)

    nbrs, costs = sk.get_neighbours(sc, state, filled=True)
    # Left (0): blocked by wall -> inf
    assert bool(jnp.isinf(costs[0]))
    # Right (1): valid push of box from (4,5) -> (4,6), player (4,4) -> (4,5)
    assert float(costs[1]) == 1.0
    pushed_state = jax.tree_util.tree_map(lambda x: x[1], nbrs)
    pushed_grid = np.asarray(pushed_state.board_unpacked).reshape(10, 10)
    assert pushed_grid[4, 4] == EMPTY
    assert pushed_grid[4, 5] == PLAYER
    assert pushed_grid[4, 6] == BOX
    # Up (2): blocked by double box -> inf
    assert bool(jnp.isinf(costs[2]))
    # Down (3): valid walk into empty (5,4)
    assert float(costs[3]) == 1.0

    # Pull test: from `pushed_state` (player at (4,5), box in front-right at (4,6),
    # empty behind-left at (4,4)), inverse action 1 (right-push inverse = pull left)
    # must pull player back to (4,4) and box back to (4,5), restoring `state`!
    inv_nbrs, inv_costs = sk.get_inverse_neighbours(sc, pushed_state, filled=True)
    assert float(inv_costs[1]) == 1.0
    pulled_state = jax.tree_util.tree_map(lambda x: x[1], inv_nbrs)
    assert_trees_equal(pulled_state, state, "Sokoban pull restores pre-push state")


@pytest.mark.parametrize("puzzle_key", ["Maze", "Room"])
def test_maze_and_room_bfs_connectivity_oracle(
    small_all_puzzles, small_all_puzzle_batches, puzzle_key: str
) -> None:
    """Author: tinker495.

    Why: Independently runs pure-Python BFS over the unpacked boolean wall grid
    of Maze and Room and verifies the generated start and target positions are
    connected and every step along the shortest path executes with finite cost.
    """
    puzzle = small_all_puzzles[puzzle_key]
    for seed, (sc, state) in enumerate(small_all_puzzle_batches[puzzle_key]):
        grid = np.asarray(sc.InstanceContext.Maze_unpacked, dtype=bool).reshape(
            puzzle.size, puzzle.size
        )
        start = (int(state.pos[0]), int(state.pos[1]))
        goal = (int(sc.GoalSpec.pos[0]), int(sc.GoalSpec.pos[1]))

        assert not grid[start], f"{puzzle_key} seed={seed}: start is on a wall"
        assert not grid[goal], f"{puzzle_key} seed={seed}: goal is on a wall"

        queue = deque([start])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while queue:
            r, c = queue.popleft()
            if (r, c) == goal:
                break
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < puzzle.size
                    and 0 <= nc < puzzle.size
                    and not grid[nr, nc]
                    and (nr, nc) not in parent
                ):
                    parent[(nr, nc)] = (r, c)
                    queue.append((nr, nc))

        assert goal in parent, (
            f"{puzzle_key} seed={seed}: goal {goal} unreachable from start {start}"
        )

        # Reconstruct coordinate path and verify every single step is a valid finite puzzle transition.
        path: list[tuple[int, int]] = []
        cur_pos: tuple[int, int] | None = goal
        while cur_pos is not None:
            path.append(cur_pos)
            cur_pos = parent[cur_pos]
        path.reverse()

        cur_state = state
        for next_pos in path[1:]:
            nbrs, costs = puzzle.get_neighbours(sc, cur_state, filled=True)
            costs_np = np.asarray(costs)
            pos_np = np.asarray(nbrs.pos)
            matched = False
            for a in range(puzzle.action_size):
                if np.isfinite(costs_np[a]):
                    cand = (int(pos_np[a, 0]), int(pos_np[a, 1]))
                    if cand == next_pos:
                        assert float(costs_np[a]) == 1.0
                        cur_state = jax.tree_util.tree_map(
                            lambda x, idx=a: x[idx], nbrs
                        )
                        matched = True
                        break
            assert matched, (
                f"{puzzle_key}: BFS step to {next_pos} missing from get_neighbours"
            )
        assert bool(puzzle.is_solved(sc, cur_state))


def test_tower_of_hanoi_3_disk_optimal_7_move_solve(
    hanoi_small, small_all_puzzle_batches
) -> None:
    """Author: tinker495.

    Why: Verifies 3-disk TowerOfHanoi solves in exactly the theoretical optimal
    2^3 - 1 = 7 moves (0->2, 0->1, 2->1, 0->2, 1->0, 1->2, 0->2) and rejects
    placing a larger disk onto a smaller disk with +inf cost.
    """
    hanoi = hanoi_small  # size=3
    sc, state = small_all_puzzle_batches["TowerOfHanoi"][0]
    assert not bool(hanoi.is_solved(sc, state))

    move_to_action = {
        (int(pair[0]), int(pair[1])): idx
        for idx, pair in enumerate(np.asarray(hanoi._possible_moves))
    }

    # Optimal 7-move sequence moving 3 disks from peg 0 to peg 2.
    optimal_moves = [
        (0, 2),
        (0, 1),
        (2, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (0, 2),
    ]
    cur = state
    for step_idx, (src, dst) in enumerate(optimal_moves):
        act = jnp.asarray(move_to_action[(src, dst)], dtype=jnp.int32)
        cur, cost = hanoi.get_actions(sc, cur, act, filled=True)
        assert float(cost) == 1.0, f"Optimal move {step_idx} ({src}->{dst}) failed"
        if step_idx == 0:
            # After moving disk 1 from peg 0 -> peg 2, peg 0 top is disk 2 and
            # peg 2 top is disk 1, so moving 0 -> 2 MUST be illegal (+inf cost).
            illegal_state, illegal_cost = hanoi.get_actions(
                sc,
                cur,
                jnp.asarray(move_to_action[(0, 2)], dtype=jnp.int32),
                filled=True,
            )
            assert bool(jnp.isposinf(illegal_cost))
            assert_trees_equal(illegal_state, cur, "illegal Hanoi move preserves state")
        if step_idx < len(optimal_moves) - 1:
            assert not bool(hanoi.is_solved(sc, cur))

    assert bool(hanoi.is_solved(sc, cur))


@pytest.mark.parametrize("size", [8, 9])
def test_tsp_bitpack_byte_boundaries(size: int) -> None:
    """Author: tinker495.

    Why: Tests TSP bit-packed visited mask at exact 1-byte (size=8) and
    2-byte crossing (size=9) boundaries, checking visited-city rejection (+inf),
    exact Euclidean step costs, closing return leg on the last unvisited city,
    and is_solved trigger.
    """
    tsp = TSP(size=size)
    sc, state = tsp.get_inits(jax.random.PRNGKey(size))
    dist = np.asarray(sc.InstanceContext.distance_matrix, dtype=np.float32)
    start_city = int(sc.InstanceContext.start)

    expected_bytes = (size + 7) // 8
    assert state.mask.shape == (expected_bytes,)

    # Re-visiting start city immediately must be blocked with +inf cost.
    blocked_state, blocked_cost = tsp.get_actions(
        sc, state, jnp.asarray(start_city, dtype=jnp.int32), filled=True
    )
    assert bool(jnp.isposinf(blocked_cost))
    assert_trees_equal(blocked_state, state, f"TSP({size}) revisit start blocked")

    # Visit all remaining cities in cyclic order (crossing bit 7 -> bit 8 when size=9).
    cur = state
    cur_city = start_city
    visited = {start_city}
    visit_order = [(start_city + offset) % size for offset in range(1, size)]

    for step_idx, next_city in enumerate(visit_order):
        assert not bool(tsp.is_solved(sc, cur))
        cur, cost = tsp.get_actions(
            sc, cur, jnp.asarray(next_city, dtype=jnp.int32), filled=True
        )
        visited.add(next_city)

        expected_cost = float(dist[cur_city, next_city])
        if step_idx == len(visit_order) - 1:
            # Final visit closes the tour back to start_city.
            expected_cost += float(dist[next_city, start_city])

        assert np.isclose(float(cost), expected_cost, rtol=1e-5, atol=1e-5), (
            f"TSP({size}) step {step_idx} ({cur_city}->{next_city}): "
            f"got {float(cost)}, expected {expected_cost}"
        )
        mask_bits = np.asarray(cur.mask_unpacked, dtype=bool)
        expected_bits = np.array([c in visited for c in range(size)], dtype=bool)
        np.testing.assert_array_equal(mask_bits, expected_bits)
        cur_city = next_city

    assert bool(tsp.is_solved(sc, cur))
