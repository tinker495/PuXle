# Author: tinker495.
# Why: Centralize session-scoped small puzzle fixtures and chex trace-counter
# cleanup so Tier 1 CPU tests share JIT-compiled puzzles instead of repeatedly
# instantiating large default-sized puzzles per test.

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import chex
import jax.numpy as jnp
import numpy as np
import pytest

SIMPLE_MOVE_DIR = Path(__file__).resolve().parent / "pddl_data" / "simple_move"


@pytest.fixture(autouse=True)
def _clear_chex_trace_counter():
    """Author: tinker495. Why: Isolate JAX trace counts across tests."""
    chex.clear_trace_counter()
    yield
    chex.clear_trace_counter()


def make_stub_cayley_perm_puzzle():
    """Build a small reversible PERMUTATION CayleyPuzzle without importing cayleypy/torch."""
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    n = 4
    rot_left = list(range(1, n)) + [0]
    rot_right = [n - 1] + list(range(n - 1))
    graph_def = SimpleNamespace(
        generators_type=SimpleNamespace(name="PERMUTATION"),
        generators_permutations=np.array([rot_left, rot_right], dtype=np.int32),
        generators_matrices=None,
        central_state=list(range(n)),
        name="cyclic4",
    )
    return CayleyPuzzle(graph_def, ensure_inverse_closed=True, num_shuffle=2)


def make_stub_cayley_matrix_puzzle():
    """Build a small non-square (m=2, n=3) MATRIX CayleyPuzzle over Z/5."""
    from puxle.puzzles.adapters.cayley import CayleyPuzzle

    gen_a = SimpleNamespace(matrix=np.array([[1, 1], [0, 1]], dtype=np.int32), modulo=5)
    gen_b = SimpleNamespace(matrix=np.array([[1, 0], [1, 1]], dtype=np.int32), modulo=5)
    graph_def = SimpleNamespace(
        generators_type=SimpleNamespace(name="MATRIX"),
        generators_permutations=None,
        generators_matrices=[gen_a, gen_b],
        central_state=[1, 0, 2, 0, 1, 3],
        name="mat2x3z5",
    )
    return CayleyPuzzle(graph_def, ensure_inverse_closed=True, num_shuffle=2)


def make_tiny_world_model_puzzle():
    """Build an offline tiny WorldModelPuzzle without loading external datasets."""
    from puxle.puzzles.adapters.world_model import WorldModelPuzzle

    class _TinyWorldModel(WorldModelPuzzle):
        def data_init(self):
            self.inits = jnp.zeros((1, 2), dtype=jnp.uint8)
            self.targets = self.inits
            self.init_state_size = 1

    return _TinyWorldModel(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
        str_parse_img=False,
    )


@pytest.fixture(scope="session")
def slide_puzzle_small():
    from puxle.puzzles import SlidePuzzle

    return SlidePuzzle(3)


@pytest.fixture(scope="session")
def lightsout_small():
    from puxle.puzzles import LightsOut

    return LightsOut(3)


@pytest.fixture(scope="session")
def maze_small():
    from puxle.puzzles import Maze

    return Maze(7)


@pytest.fixture(scope="session")
def pancake_small():
    from puxle.puzzles import PancakeSorting

    return PancakeSorting(6)


@pytest.fixture(scope="session")
def tsp_small():
    from puxle.puzzles import TSP

    return TSP(5)


@pytest.fixture(scope="session")
def rubikscube_small():
    from puxle.puzzles import RubiksCube

    return RubiksCube(2)


@pytest.fixture(scope="session")
def rubikscube3_qtm():
    """Author: tinker495. Why: Shared 3x3 QTM cube reused across trajectory, oracle, and symmetry tests."""
    from puxle.puzzles import RubiksCube

    return RubiksCube(size=3, initial_shuffle=0, metric="QTM")


@pytest.fixture(scope="session")
def hanoi_small():
    from puxle.puzzles import TowerOfHanoi

    return TowerOfHanoi(3)


@pytest.fixture(scope="session")
def dotknot_small():
    from puxle.puzzles import DotKnot

    return DotKnot(4, 1)


@pytest.fixture(scope="session")
def topspin_small():
    from puxle.puzzles import TopSpin

    return TopSpin(6, 4)


@pytest.fixture(scope="session")
def sokoban_small():
    from puxle.puzzles import Sokoban

    return Sokoban()


@pytest.fixture(scope="session")
def room_small():
    from puxle.puzzles import Room

    return Room(5)


@pytest.fixture(scope="session")
def pddl_small():
    from puxle.puzzles import PDDL

    return PDDL(
        str(SIMPLE_MOVE_DIR / "domain.pddl"),
        str(SIMPLE_MOVE_DIR / "problem.pddl"),
    )


@pytest.fixture(scope="session")
def cayley_perm_small():
    return make_stub_cayley_perm_puzzle()


@pytest.fixture(scope="session")
def cayley_matrix_small():
    return make_stub_cayley_matrix_puzzle()


@pytest.fixture(scope="session")
def world_model_small():
    return make_tiny_world_model_puzzle()


@pytest.fixture(scope="session")
def small_native_puzzles(
    slide_puzzle_small,
    lightsout_small,
    maze_small,
    pancake_small,
    tsp_small,
    rubikscube_small,
    hanoi_small,
    dotknot_small,
    topspin_small,
    sokoban_small,
    room_small,
):
    return {
        "SlidePuzzle": slide_puzzle_small,
        "LightsOut": lightsout_small,
        "Maze": maze_small,
        "PancakeSorting": pancake_small,
        "TSP": tsp_small,
        "RubiksCube": rubikscube_small,
        "TowerOfHanoi": hanoi_small,
        "DotKnot": dotknot_small,
        "TopSpin": topspin_small,
        "Sokoban": sokoban_small,
        "Room": room_small,
    }


@pytest.fixture(scope="session")
def small_default_ctor_puzzles(small_native_puzzles):
    """Author: tinker495.

    Why: Caches small instances of all default-constructible native puzzles and
    *Random/*Hard variants once per session so test_all_puzzles,
    test_action_contract, and test_string_parser_host_only share JIT caches.
    """
    from puxle.puzzles import (
        LightsOutRandom,
        RubiksCubeRandom,
        SlidePuzzleHard,
        SlidePuzzleRandom,
        SokobanHard,
    )

    return {
        **small_native_puzzles,
        "LightsOutRandom": LightsOutRandom(3, initial_shuffle=4),
        "RubiksCubeRandom": RubiksCubeRandom(2, initial_shuffle=4),
        "SlidePuzzleHard": SlidePuzzleHard(3),
        "SlidePuzzleRandom": SlidePuzzleRandom(3),
        "SokobanHard": SokobanHard(),
    }


@pytest.fixture(scope="session")
def pddl_blocksworld_s01():
    """Author: tinker495. Why: Share blocksworld/bw-S-01 across PDDL and SolveConfig tests."""
    from puxle.puzzles import PDDL

    return PDDL("blocksworld", "bw-S-01")


@pytest.fixture(scope="session")
def benchmark_instances():
    """Author: tinker495.

    Why: Lazy session-scoped cache of Benchmark instances so tests in
    test_benchmarks.py and test_puzzle_metadata_and_benchmarks.py reuse
    parsed CSV/pickle datasets and compiled replay kernels without touching
    anything at pytest collection time.
    """
    cache: dict[type, object] = {}

    def get(benchmark_cls):
        if benchmark_cls not in cache:
            cache[benchmark_cls] = benchmark_cls()
        return cache[benchmark_cls]

    return get


@pytest.fixture(scope="session")
def small_all_puzzles(
    small_default_ctor_puzzles,
    pddl_small,
    cayley_perm_small,
    cayley_matrix_small,
    world_model_small,
):
    """Author: tinker495.

    Why: Expose all 16 default-constructible native puzzles (11 base + 5
    *Random/*Hard variants) plus all 4 external adapter configurations from
    one session-cached registry so immutability, contract, and metadata suites
    cover every Puzzle subclass without repeating initialization.
    """
    return {
        **small_default_ctor_puzzles,
        "PDDL": pddl_small,
        "CayleyPuzzlePerm": cayley_perm_small,
        "CayleyPuzzleMatrix": cayley_matrix_small,
        "WorldModelPuzzle": world_model_small,
    }


@pytest.fixture(scope="session")
def small_all_puzzle_init_audit(small_all_puzzles):
    """Author: tinker495.

    Why: Construct 2 (solve_config, state) pairs per small puzzle once per
    session while capturing a host snapshot of solve_config[0] right before
    get_initial_state() so immutability, contract, action, and batched tests
    share the exact same initializations without repeating un-jitted scramble
    while_loops across files.
    """
    import jax

    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    audit = {}
    for name, puzzle in small_all_puzzles.items():
        # Element 0: step through get_data / get_solve_config / get_initial_state
        # explicitly and snapshot solve_config beforehand for immutability checks.
        datakey, sckey, initkey = jax.random.split(keys[0], 3)
        data = puzzle.get_data(datakey)
        sc0 = puzzle.get_solve_config(sckey, data)
        before_sc0 = [
            np.array(x, copy=True) if hasattr(x, "shape") else x
            for x in jax.tree_util.tree_leaves(sc0)
        ]
        st0 = puzzle.get_initial_state(sc0, initkey, data)
        sc1, st1 = puzzle.get_inits(keys[1])
        audit[name] = ([(sc0, st0), (sc1, st1)], before_sc0)
    return audit


@pytest.fixture(scope="session")
def small_all_puzzle_batches(small_all_puzzle_init_audit):
    """Author: tinker495. Why: Expose 2 cached (solve_config, state) pairs per small puzzle."""
    return {name: pairs for name, (pairs, _) in small_all_puzzle_init_audit.items()}
