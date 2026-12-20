# Author: tinker495.
# Why: Cross-validate RubiksCube action transitions and 24 global cube
# symmetries against an independent pure-NumPy slice-rotation oracle (fast on
# CPU and completely independent of JAX/XLA compilation).

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from puxle.puzzles.rubikscube import RubiksCube


def _np_rotate_slice(
    shaped: np.ndarray,
    axis: int,
    index: int,
    size: int,
    clockwise: bool = True,
) -> np.ndarray:
    """Pure-NumPy slice rotation matching RubiksCube geometric axes."""
    UP, FRONT, RIGHT, BACK, LEFT, DOWN = 0, 1, 2, 3, 4, 5
    edge_maps = (
        (UP, FRONT, DOWN, BACK),
        (LEFT, FRONT, RIGHT, BACK),
        (UP, LEFT, DOWN, RIGHT),
    )
    edge_rots = (
        (-1, -1, -1, -1),
        (2, 2, 2, 0),
        (2, 1, 0, 3),
    )
    out = shaped.copy()
    out[BACK] = np.flip(np.flip(out[BACK], axis=0), axis=1)
    edge_faces = list(edge_maps[axis])
    rots = edge_rots[axis]
    rolled = np.stack(
        [np.rot90(out[f], k=r % 4) for f, r in zip(edge_faces, rots)], axis=0
    )
    rolled[:, index, :] = np.roll(rolled[:, index, :], 1 if clockwise else -1, axis=0)
    for pos, (f, r) in enumerate(zip(edge_faces, rots)):
        out[f] = np.rot90(rolled[pos], k=(-r) % 4)
    out[BACK] = np.flip(np.flip(out[BACK], axis=1), axis=0)

    if index in (0, size - 1):
        face_rot_table = {
            (0, 0): (LEFT, -1),
            (0, size - 1): (RIGHT, 1),
            (1, 0): (DOWN, -1),
            (1, size - 1): (UP, 1),
            (2, 0): (FRONT, 1),
            (2, size - 1): (BACK, -1),
        }
        face_id, mul = face_rot_table[(axis, index)]
        k_rot = mul if clockwise else -mul
        out[face_id] = np.rot90(out[face_id], k=k_rot % 4)
    return out


@pytest.mark.parametrize(
    ("size", "metric", "color_embedding"),
    [
        (2, "QTM", False),
        (3, "QTM", True),
        (3, "UQTM", False),
        pytest.param(4, "QTM", False, marks=pytest.mark.slow),
    ],
)
def test_rubikscube_actions_match_slice_rotation_reference(
    rubikscube3_qtm, size: int, metric: str, color_embedding: bool
) -> None:
    """Author: tinker495.

    Why: Verifies all RubiksCube neighbour transitions match the independent
    pure-NumPy geometric slice-rotation oracle across sizes and metrics.
    """
    cube = (
        rubikscube3_qtm
        if (size == 3 and metric == "QTM" and color_embedding)
        else RubiksCube(
            size=size,
            initial_shuffle=0,
            color_embedding=color_embedding,
            metric=metric,
        )
    )
    solve_config = cube.get_solve_config()
    state = cube.get_target_state()

    neighbours, costs = cube.get_neighbours(solve_config, state)
    base_shaped = np.asarray(state.faces_unpacked, dtype=np.uint8).reshape(
        6, size, size
    )

    for action in range(cube.action_size):
        axis = (action // 2) % 3
        index = int(cube.index_grid[action // 6])
        clockwise = bool(action % 2)
        ref_faces = _np_rotate_slice(
            base_shaped, axis, index, size, clockwise=clockwise
        ).reshape(6, size * size)
        np.testing.assert_array_equal(
            np.asarray(neighbours.faces_unpacked[action]),
            ref_faces,
        )

    np.testing.assert_array_equal(
        np.asarray(costs), np.ones(cube.action_size, dtype=np.float32)
    )


def _ref_state_symmetries(cube: RubiksCube, state: RubiksCube.State) -> jnp.ndarray:
    """Author: tinker495.

    Why: Independent pure-NumPy whole-cube slice-rotation oracle verifying all
    24 global cube symmetries in milliseconds on CPU.
    """
    size = cube.size
    faces0 = np.asarray(state.faces_unpacked, dtype=np.uint8).reshape(6, size, size)

    def repeat(arr: np.ndarray, axis: int, k: int) -> np.ndarray:
        cur = arr
        for _ in range(k % 4):
            for i in range(size):
                cur = _np_rotate_slice(cur, axis, i, size, clockwise=True)
        return cur

    bases = [[], [(0, 1)], [(0, 2)], [(0, 3)], [(2, 1)], [(2, 3)]]
    unpacked_all = []
    for base in bases:
        cur_base = faces0
        for ax, kk in base:
            cur_base = repeat(cur_base, ax, kk)
        cur = cur_base
        for _ in range(4):
            unpacked_all.append(cur.reshape(6, size * size))
            cur = repeat(cur, 1, 1)

    stacked = jnp.asarray(np.stack(unpacked_all, axis=0), dtype=jnp.uint8)
    return jax.vmap(lambda f: cube.State.from_unpacked(faces=f).faces)(stacked)


@pytest.fixture(scope="module")
def _cube3_uqtm():
    return RubiksCube(size=3, initial_shuffle=0, color_embedding=True, metric="UQTM")


def test_rubikscube_state_symmetries_returns_24_and_identity_first(
    _cube3_uqtm,
) -> None:
    state = _cube3_uqtm.get_target_state()
    syms = _cube3_uqtm.state_symmetries(state)

    assert syms.faces.shape[0] == 24
    assert bool(jnp.all(syms.faces[0] == state.faces))


def test_rubikscube_state_symmetries_solved_are_all_unique(_cube3_uqtm) -> None:
    """For a standard solved cube (solid-color faces), global rotations permute faces,
    producing 24 distinct packed states.
    """
    state = _cube3_uqtm.get_target_state()
    syms = _cube3_uqtm.state_symmetries(state)

    faces_np = np.asarray(syms.faces)
    assert faces_np.shape[0] == 24
    assert np.unique(faces_np, axis=0).shape[0] == 24


def test_rubikscube_state_symmetries_works_for_scrambled_state(_cube3_uqtm) -> None:
    key = jax.random.PRNGKey(0)
    solve_config = _cube3_uqtm.get_solve_config(key=key)
    state = _cube3_uqtm._get_shuffled_state(
        solve_config, solve_config.GoalSpec, key, num_shuffle=5
    )
    syms = _cube3_uqtm.state_symmetries(state)

    assert syms.faces.shape[0] == 24


@pytest.mark.parametrize(
    "size",
    [
        3,
        pytest.param(4, marks=pytest.mark.slow),
        pytest.param(5, marks=pytest.mark.slow),
    ],
)
def test_rubikscube_state_symmetries_match_reference_for_sizes(
    _cube3_uqtm, size: int
) -> None:
    """Author: tinker495.

    Why: Cross-validates precomputed 24-symmetry gather/rot90 table against the
    pure-NumPy whole-cube slice-rotation oracle (3x3 in Tier 1, 4x4/5x5 in slow).
    """
    key = jax.random.PRNGKey(123)
    cube = (
        _cube3_uqtm
        if size == 3
        else RubiksCube(
            size=size, initial_shuffle=3, color_embedding=True, metric="UQTM"
        )
    )
    k = jax.random.fold_in(key, size)
    solve_config = cube.get_solve_config(key=k)
    state = cube._get_shuffled_state(
        solve_config, solve_config.GoalSpec, k, num_shuffle=3
    )

    got = cube.state_symmetries(state).faces
    ref = _ref_state_symmetries(cube, state)
    assert bool(jnp.all(got == ref))
