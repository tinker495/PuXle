"""Unit tests for CayleyPuzzle adapter (12 tests).

Tests #1-#11 use hand-rolled stubs — no cayleypy import required.
Test #12 is gated on pytest.importorskip("cayleypy").
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Stub helpers — mirror exactly the fields _read_graph_def reads.
# ---------------------------------------------------------------------------


def _perm_graph_def(
    permutations: list[list[int]],
    central_state: list[int],
    name: str = "test_perm",
) -> SimpleNamespace:
    """Minimal stub that looks like a PERMUTATION CayleyGraphDef."""
    gt = SimpleNamespace(name="PERMUTATION")
    return SimpleNamespace(
        generators_type=gt,
        generators_permutations=np.array(permutations, dtype=np.int32),
        generators_matrices=None,
        central_state=central_state,
        name=name,
    )


def _mat_gen(matrix: list[list[int]], modulo: int) -> SimpleNamespace:
    return SimpleNamespace(matrix=np.array(matrix, dtype=np.int32), modulo=modulo)


def _mat_graph_def(
    matrices: list[list[list[int]]],
    modulo: int,
    central_state: list[int],
    name: str = "test_mat",
) -> SimpleNamespace:
    """Minimal stub that looks like a MATRIX CayleyGraphDef."""
    gt = SimpleNamespace(name="MATRIX")
    gens = [_mat_gen(m, modulo) for m in matrices]
    return SimpleNamespace(
        generators_type=gt,
        generators_permutations=None,
        generators_matrices=gens,
        central_state=central_state,
        name=name,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def perm_puzzle():
    """Small cyclic-8 style permutation puzzle (closed under inversion)."""
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    # Two generators: rotate left by 1, rotate right by 1.
    n = 8
    rot_left = list(range(1, n)) + [0]
    rot_right = [n - 1] + list(range(n - 1))
    gd = _perm_graph_def([rot_left, rot_right], list(range(n)), name="cyclic8")
    return CayleyPuzzle(gd, ensure_inverse_closed=True, num_shuffle=4)


@pytest.fixture(scope="module")
def mat_puzzle():
    """Small MATRIX puzzle over Z/5 with two 2x2 generators (closed under inversion)."""
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    # Generator A = [[1,1],[0,1]] mod 5  (det=1, invertible)
    # Generator B = [[1,0],[1,1]] mod 5  (det=1, invertible)
    A = [[1, 1], [0, 1]]
    B = [[1, 0], [1, 1]]
    # central_state is the flat identity-like vector: [1, 0, 0, 1]
    gd = _mat_graph_def([A, B], modulo=5, central_state=[1, 0, 0, 1], name="mat2x2z5")
    return CayleyPuzzle(gd, ensure_inverse_closed=True, num_shuffle=2)


# ---------------------------------------------------------------------------
# Test 1: permutation forward step matches numpy
# ---------------------------------------------------------------------------


def test_permutation_forward_step_matches_numpy(perm_puzzle):
    puzzle = perm_puzzle
    cfg = puzzle.get_solve_config()
    rng = np.random.default_rng(42)
    n = puzzle._state_length
    perms_np = np.asarray(puzzle._perms_np)

    for _ in range(16):
        state_np = rng.permutation(n).astype(np.int32)
        action_idx = rng.integers(0, puzzle.action_size)
        state = puzzle.State(permutation=jnp.array(state_np, dtype=puzzle._state_dtype))
        next_state, cost = puzzle.get_actions(
            cfg, state, jnp.array(action_idx), filled=True
        )

        expected = np.take(state_np, perms_np[action_idx])
        assert jnp.array_equal(
            next_state.permutation, jnp.array(expected, dtype=jnp.int32)
        ), (
            f"Mismatch at action {action_idx}: {np.asarray(next_state.permutation)} != {expected}"
        )
        assert float(cost) == 1.0


# ---------------------------------------------------------------------------
# Test 2: matrix forward step matches hand-computed
# ---------------------------------------------------------------------------


def test_matrix_forward_step_matches_handcomputed():
    """Author: tinker495.

    Why: Verifies MATRIX forward step matches `(M @ state.reshape(m, n)) % modulo`
    using the true `(m, n)` shape (not transposed `(n, m)`) on both square
    `2x2` and non-square `2x3` states.
    """
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    # A=[[1,1],[0,1]] det=1; B=[[1,0],[1,1]] det=1 — both invertible mod 5.
    A = [[1, 1], [0, 1]]
    B = [[1, 0], [1, 1]]

    # 1. Square 2x2 state (m=2, n=2)
    gd_sq = _mat_graph_def([A, B], modulo=5, central_state=[1, 0, 0, 1], name="hand2x2")
    puzzle_sq = CayleyPuzzle(gd_sq, ensure_inverse_closed=True, num_shuffle=2)
    cfg_sq = puzzle_sq.get_solve_config()

    for state_flat, action_idx in [
        ([1, 0, 0, 1], 0),
        ([3, 2, 1, 4], 0),
        ([1, 0, 0, 1], 1),
        ([2, 3, 4, 0], 1),
    ]:
        state_np = np.array(state_flat, dtype=np.int32)
        state = puzzle_sq.State(
            vector=jnp.array(state_np, dtype=puzzle_sq._state_dtype)
        )
        next_state, cost = puzzle_sq.get_actions(
            cfg_sq, state, jnp.array(action_idx), filled=True
        )
        M = np.asarray(puzzle_sq._mats_np[action_idx], dtype=np.int64)
        v2d = state_np.reshape(puzzle_sq._m, puzzle_sq._n).astype(np.int64)
        expected = ((M @ v2d) % 5).reshape(-1).astype(np.int32)
        assert jnp.array_equal(next_state.vector, jnp.array(expected, dtype=jnp.int32))
        assert float(cost) == 1.0

    # 2. Non-square 2x3 state (m=2, n=3, m != n): catches any (n, m) transpose bug.
    gd_rect = _mat_graph_def(
        [A, B], modulo=5, central_state=[1, 0, 2, 0, 1, 3], name="hand2x3"
    )
    puzzle_rect = CayleyPuzzle(gd_rect, ensure_inverse_closed=True, num_shuffle=2)
    assert puzzle_rect._m == 2 and puzzle_rect._n == 3
    cfg_rect = puzzle_rect.get_solve_config()

    # For state [[1, 2, 3], [4, 0, 2]]:
    # A @ state mod 5 = [[(1+4)%5, (2+0)%5, (3+2)%5], [4, 0, 2]] = [[0, 2, 0], [4, 0, 2]]
    # B @ state mod 5 = [[1, 2, 3], [(1+4)%5, (2+0)%5, (3+2)%5]] = [[1, 2, 3], [0, 2, 0]]
    rect_state_np = np.array([1, 2, 3, 4, 0, 2], dtype=np.int32)
    rect_state = puzzle_rect.State(
        vector=jnp.array(rect_state_np, dtype=puzzle_rect._state_dtype)
    )
    expected_by_action = {
        0: np.array([0, 2, 0, 4, 0, 2], dtype=np.int32),
        1: np.array([1, 2, 3, 0, 2, 0], dtype=np.int32),
    }
    nbrs, nbr_costs = puzzle_rect.get_neighbours(cfg_rect, rect_state, filled=True)
    for action_idx, expected in expected_by_action.items():
        next_state, cost = puzzle_rect.get_actions(
            cfg_rect, rect_state, jnp.array(action_idx), filled=True
        )
        assert np.array_equal(np.asarray(next_state.vector), expected)
        assert np.array_equal(np.asarray(nbrs.vector[action_idx]), expected)
        assert float(cost) == 1.0
        assert float(nbr_costs[action_idx]) == 1.0


# ---------------------------------------------------------------------------
# Test 3: inverse closure round-trip — PERMUTATION
# ---------------------------------------------------------------------------


def test_inverse_closure_roundtrip_permutation(perm_puzzle):
    puzzle = perm_puzzle
    cfg = puzzle.get_solve_config()
    inv_map = np.asarray(puzzle.inverse_action_map)
    rng = np.random.default_rng(7)
    n = puzzle._state_length

    for i in range(puzzle.action_size):
        state_np = rng.permutation(n).astype(np.int32)
        state = puzzle.State(permutation=jnp.array(state_np, dtype=puzzle._state_dtype))
        mid_state, _ = puzzle.get_actions(cfg, state, jnp.array(i), filled=True)
        back_state, _ = puzzle.get_actions(
            cfg, mid_state, jnp.array(int(inv_map[i])), filled=True
        )
        assert jnp.array_equal(back_state.permutation, state.permutation), (
            f"Round-trip failed for action {i}"
        )


# ---------------------------------------------------------------------------
# Test 4: inverse closure round-trip — MATRIX
# ---------------------------------------------------------------------------


def test_inverse_closure_roundtrip_matrix(mat_puzzle):
    puzzle = mat_puzzle
    cfg = puzzle.get_solve_config()
    inv_map = np.asarray(puzzle.inverse_action_map)
    rng = np.random.default_rng(13)
    state_length = puzzle._state_length
    modulo = puzzle._modulo

    for i in range(puzzle.action_size):
        state_np = rng.integers(0, modulo, size=state_length).astype(np.int32)
        state = puzzle.State(vector=jnp.array(state_np, dtype=puzzle._state_dtype))
        mid_state, _ = puzzle.get_actions(cfg, state, jnp.array(i), filled=True)
        back_state, _ = puzzle.get_actions(
            cfg, mid_state, jnp.array(int(inv_map[i])), filled=True
        )
        assert jnp.array_equal(back_state.vector, state.vector), (
            f"Round-trip failed for matrix action {i}"
        )


# ---------------------------------------------------------------------------
# Test 5: self-inverse involution — inverse_action_map[i] == i
# ---------------------------------------------------------------------------


def test_self_inverse_involution():
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    # Transposition swap: [1, 0, 2, 3] is self-inverse (it is its own argsort).
    n = 4
    swap01 = [1, 0, 2, 3]
    gd = _perm_graph_def([swap01], list(range(n)), name="swap")
    puzzle = CayleyPuzzle(gd, ensure_inverse_closed=True, num_shuffle=2)
    inv_map = np.asarray(puzzle.inverse_action_map)
    # The swap generator's inverse is itself.
    assert int(inv_map[0]) == 0, f"Expected self-inverse at index 0, got {inv_map[0]}"
    assert puzzle.is_reversible


# ---------------------------------------------------------------------------
# Test 6: non-closed graph with ensure_inverse_closed=False warns and sets None
# ---------------------------------------------------------------------------


def test_non_closed_not_reversible_warns():
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    # Single cyclic shift [1,2,3,0]: inverse is [3,0,1,2], not in generators.
    n = 4
    cycle = [1, 2, 3, 0]
    gd = _perm_graph_def([cycle], list(range(n)), name="asymm_cycle")

    with pytest.warns(RuntimeWarning, match="bi_astar|bi_qstar"):
        puzzle = CayleyPuzzle(gd, ensure_inverse_closed=False, num_shuffle=2)

    assert puzzle.inverse_action_map is None
    assert puzzle.is_reversible is False


# ---------------------------------------------------------------------------
# Test 7: import without cayleypy — verified in-process or via subprocess
# ---------------------------------------------------------------------------


def test_subprocess_import_without_cayleypy():
    import importlib.util

    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    cayleypy_present = importlib.util.find_spec("cayleypy") is not None

    if not cayleypy_present:
        # cayleypy is absent in this process — verify in-process that the class
        # imports (lazy module) and that constructing with a non-graph_def
        # raises ImportError naming [cayley].
        class FakeGraphDef:
            pass

        with pytest.raises(ImportError, match="[Cc]ayley"):
            CayleyPuzzle(FakeGraphDef())

    else:
        # cayleypy IS installed — use a subprocess that blocks it via an
        # import hook, inheriting the full env so JAX/chex/xtructure all work.
        code = """
import sys
import builtins

real_import = builtins.__import__
def blocking_import(name, *args, **kwargs):
    if name == 'cayleypy' or name.startswith('cayleypy.'):
        raise ImportError("cayleypy blocked for test")
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocking_import
for key in list(sys.modules):
    if key == 'cayleypy' or key.startswith('cayleypy.'):
        del sys.modules[key]

from puxle.puzzles.adapters.cayley import CayleyPuzzle
print('import_ok')

class FakeGraphDef:
    pass

try:
    CayleyPuzzle(FakeGraphDef())
    print('NO_ERROR')
except ImportError as e:
    msg = str(e)
    if 'cayley' in msg.lower():
        print('import_error_ok')
    else:
        print(f'wrong_error: {msg}')
except Exception as e:
    print(f'other_error: {type(e).__name__}: {e}')
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
        )
        assert "import_ok" in result.stdout, (
            f"CayleyPuzzle import failed in subprocess. stderr: {result.stderr}"
        )
        assert "import_error_ok" in result.stdout, (
            f"Expected ImportError naming [cayley]. stdout: {result.stdout!r}, "
            f"stderr: {result.stderr!r}"
        )


# ---------------------------------------------------------------------------
# Test 8: state_field_name kwarg is rejected
# ---------------------------------------------------------------------------


def test_state_field_name_kwarg_rejected():
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    n = 4
    rot = list(range(1, n)) + [0]
    gd = _perm_graph_def([rot], list(range(n)), name="kwarg_test")
    with pytest.raises(TypeError):
        CayleyPuzzle(gd, state_field_name="foo")


# ---------------------------------------------------------------------------
# Test 9: state field per mode
# ---------------------------------------------------------------------------


def test_state_field_per_mode(perm_puzzle, mat_puzzle):
    perm_cfg = perm_puzzle.get_solve_config()
    perm_state = perm_cfg.GoalSpec
    assert hasattr(perm_state, "permutation"), (
        "PERMUTATION state must have .permutation"
    )
    assert not hasattr(perm_state, "vector"), "PERMUTATION state must not have .vector"

    mat_cfg = mat_puzzle.get_solve_config()
    mat_state = mat_cfg.GoalSpec
    assert hasattr(mat_state, "vector"), "MATRIX state must have .vector"
    assert not hasattr(mat_state, "permutation"), (
        "MATRIX state must not have .permutation"
    )


# ---------------------------------------------------------------------------
# Test 10: MATRIX overflow precondition
# ---------------------------------------------------------------------------


def test_matrix_overflow_precondition():
    # The adapter rejects generators where m * (modulo - 1)**2 >= 2**63, the
    # point at which int64 matrix-vector products can overflow. With m=3 the
    # smallest triggering modulo still fits the <= 2**31-1 int32 bound, so this
    # exercises the overflow guard rather than the modulo-range check.
    import math

    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    m = 3
    p_min = int(math.ceil(math.sqrt(2**63 / m))) + 1
    modulo = p_min + 1

    # Ensure modulo fits in int32 check (modulo <= 2**31-1).
    if modulo > 2**31 - 1:
        pytest.skip("Cannot construct overflow case within modulo <= 2**31-1 for m=3")

    # 3x3 identity matrix (det=1, invertible mod any prime).
    ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    central = [0] * (m * m)  # flat 3x3 state = 9 elements
    gd = _mat_graph_def(
        [ident], modulo=modulo, central_state=central, name="overflow_test"
    )

    with pytest.raises(ValueError, match="overflow|precondition|2 \\*\\* 63|int64"):
        CayleyPuzzle(gd, ensure_inverse_closed=True)


# ---------------------------------------------------------------------------
# Test 11: cayleypy parity (oracle test against cayleypy.CayleyGraph engine)
# ---------------------------------------------------------------------------


def test_cayleypy_parity():
    """Author: tinker495.

    Why: Cross-validates CayleyPuzzle transitions against cayleypy==0.1.0's
    live CayleyGraph.get_neighbors engine across real PERMUTATION graphs
    (pancake, top_spin, coxeter) and a real MATRIX graph (heisenberg mod 5)
    with zero xfails and no transposed matrix reshape.
    """
    pytest.importorskip("cayleypy")
    from cayleypy import CayleyGraph, MatrixGroups, PermutationGroups

    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    perm_cases = [
        ("pancake(5)", PermutationGroups.pancake(5)),
        ("top_spin(6,4)", PermutationGroups.top_spin(6, 4)),
        ("coxeter(5)", PermutationGroups.coxeter(5)),
    ]
    for label, perm_gd in perm_cases:
        puzzle = CayleyPuzzle(perm_gd, ensure_inverse_closed=False, num_shuffle=3)
        cfg = puzzle.get_solve_config()
        cg = CayleyGraph(perm_gd, device="cpu")

        for state in (
            cfg.GoalSpec,
            puzzle.get_initial_state(cfg, key=jax.random.PRNGKey(7)),
        ):
            state_np = np.asarray(state.permutation, dtype=np.int64)
            ref_nbrs = (
                cg.decode_states(cg.get_neighbors(cg.encode_states(state_np[None, :])))
                .cpu()
                .numpy()
            )
            got_nbrs, costs = puzzle.get_neighbours(cfg, state, filled=True)
            assert np.all(np.asarray(costs) == 1.0), label
            assert np.array_equal(
                np.asarray(got_nbrs.permutation, dtype=np.int64), ref_nbrs
            ), f"PERMUTATION parity mismatch for {label}"

    # MATRIX parity: Heisenberg group mod 5 (3x3 matrices, naturally inverse-closed).
    mat_gd = MatrixGroups.heisenberg(modulo=5)
    mat_puzzle = CayleyPuzzle(mat_gd, ensure_inverse_closed=False, num_shuffle=3)
    mat_cfg = mat_puzzle.get_solve_config()
    mat_cg = CayleyGraph(mat_gd, device="cpu")

    for state in (
        mat_cfg.GoalSpec,
        mat_puzzle.get_initial_state(mat_cfg, key=jax.random.PRNGKey(11)),
    ):
        state_np = np.asarray(state.vector, dtype=np.int64)
        ref_nbrs = (
            mat_cg.decode_states(
                mat_cg.get_neighbors(mat_cg.encode_states(state_np[None, :]))
            )
            .cpu()
            .numpy()
            .reshape(mat_puzzle.action_size, -1)
        )
        got_nbrs, costs = mat_puzzle.get_neighbours(mat_cfg, state, filled=True)
        assert np.all(np.asarray(costs) == 1.0)
        assert np.array_equal(np.asarray(got_nbrs.vector, dtype=np.int64), ref_nbrs), (
            "MATRIX parity mismatch for MatrixGroups.heisenberg(modulo=5)"
        )

        # Also cross-check against MatrixGenerator.apply directly with true (m, n) shape.
        m, n = mat_puzzle._m, mat_puzzle._n
        v2d = state_np.reshape(m, n)
        for idx, gen in enumerate(mat_gd.generators_matrices):
            expected_flat = gen.apply(v2d).reshape(-1)
            assert np.array_equal(
                np.asarray(got_nbrs.vector[idx], dtype=np.int64), expected_flat
            ), f"MatrixGenerator.apply mismatch at generator {idx}"


# ---------------------------------------------------------------------------
# Test 13: Unified constructor, CayleyPresets, and list_sources()
# ---------------------------------------------------------------------------


def test_unified_constructor_presets_and_list_sources():
    """Author: tinker495.

    Why: Verifies the unified ``CayleyPuzzle(graph, *args, **kwargs)``
    constructor contract, ``CayleyPresets`` unpacking, and live
    ``list_sources()`` discovery after removing ``from_cayleypy_factory``
    and the 5 legacy ``Cayley*`` subclasses.
    """
    pytest.importorskip("cayleypy")

    from puxle import CayleyPresets, CayleyPuzzle

    sources = CayleyPuzzle.list_sources()
    assert set(sources.keys()) == {"PermutationGroups", "MatrixGroups", "Puzzles"}
    assert "pancake" in sources["PermutationGroups"]
    assert "top_spin" in sources["PermutationGroups"]

    p_pos = CayleyPuzzle("pancake", 7, num_shuffle=4)
    p_kw = CayleyPuzzle(**CayleyPresets.PANCAKE_7, num_shuffle=4)
    assert p_pos.action_size == p_kw.action_size

    p_topspin = CayleyPuzzle(**CayleyPresets.TOP_SPIN_8_K4)
    assert p_topspin.action_size > 0

    with pytest.raises(ValueError, match="cayleypy registry has no entry"):
        CayleyPuzzle("definitely_nonexistent_graph_name")
