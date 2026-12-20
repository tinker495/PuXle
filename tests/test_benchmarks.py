# Author: tinker495.
# Why: Parameterize benchmark validation by class only so pytest collection
# never instantiates benchmarks, loads CSV/pickle datasets, or replays paths;
# run 1-sample validation in Tier 1 and multi-sample sweeps under @pytest.mark.slow.

from __future__ import annotations

import inspect
from typing import Sequence, Type

import pytest

from puxle.benchmark import Benchmark

_BENCHMARK_CLASSES_WITH_OPTIMAL_PATHS: frozenset[str] = frozenset(
    {
        "RubiksCubeDeepCubeABenchmark",
        "SlidePuzzleDeepCubeA24Benchmark",
    }
)


def discover_benchmark_classes() -> list[Type[Benchmark]]:
    """Return all benchmark implementations exported by puxle.benchmark."""
    import puxle.benchmark as benchmark_module

    benchmark_classes: list[Type[Benchmark]] = []
    for attr_name in sorted(dir(benchmark_module)):
        attr = getattr(benchmark_module, attr_name)
        if (
            inspect.isclass(attr)
            and issubclass(attr, Benchmark)
            and attr is not Benchmark
        ):
            benchmark_classes.append(attr)
    return benchmark_classes


def _sample_ids(benchmark: Benchmark, limit: int = 3) -> Sequence[int]:
    ids = list(benchmark.sample_ids())
    if not ids:
        raise AssertionError(
            f"{benchmark.__class__.__name__} did not return any sample ids."
        )
    return ids[: min(limit, len(ids))]


def _assert_sample_valid(benchmark: Benchmark, sample_id: int) -> bool:
    sample = benchmark.get_sample(sample_id)
    puzzle = benchmark.puzzle

    assert isinstance(sample.state, puzzle.State)
    assert sample.solve_config is not None

    if sample.optimal_action_sequence:
        assert benchmark.verify_solution(sample), (
            f"{benchmark.__class__.__name__} sample {sample_id} did not reach solved state."
        )
        return True

    assert not sample.optimal_path, (
        f"{benchmark.__class__.__name__} provided optimal_path without action sequence."
    )
    return False


_SLOW_BENCHMARKS: frozenset[str] = frozenset(
    {
        "RubiksCubeSanta444Benchmark",
        "RubiksCubeSanta555Benchmark",
        "RubiksCubeSanta666Benchmark",
        "RubiksCubeSantaRandom444Benchmark",
        "RubiksCubeSantaRandom555Benchmark",
        "RubiksCubeSantaRandom666Benchmark",
        "SlidePuzzleDeepCubeA35Benchmark",
        "SlidePuzzleDeepCubeA48Benchmark",
    }
)


def _tier1_benchmark_params():
    return [
        pytest.param(
            cls,
            id=cls.__name__,
            marks=pytest.mark.slow if cls.__name__ in _SLOW_BENCHMARKS else (),
        )
        for cls in discover_benchmark_classes()
    ]


@pytest.mark.parametrize("benchmark_cls", _tier1_benchmark_params())
def test_benchmarks_produce_sane_first_sample(
    benchmark_cls: Type[Benchmark],
    benchmark_instances,
) -> None:
    """Author: tinker495.

    Why: Verifies every exported Benchmark loads cleanly and produces a valid
    first sample (replaying and verifying optimal paths where available) without
    doing any dataset I/O at pytest collection time.
    """
    benchmark = benchmark_instances(benchmark_cls)
    first_id = _sample_ids(benchmark, limit=1)[0]
    validated = _assert_sample_valid(benchmark, first_id)

    if benchmark_cls.__name__ in _BENCHMARK_CLASSES_WITH_OPTIMAL_PATHS:
        assert validated, (
            f"{benchmark_cls.__name__} was expected to contain optimal paths but none were validated."
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "benchmark_cls",
    discover_benchmark_classes(),
    ids=lambda cls: cls.__name__,
)
def test_benchmarks_produce_sane_samples(
    benchmark_cls: Type[Benchmark],
    benchmark_instances,
) -> None:
    """Author: tinker495.

    Why: Exhaustive multi-sample benchmark sweep retained under @pytest.mark.slow
    for post-merge/nightly verification.
    """
    benchmark = benchmark_instances(benchmark_cls)
    ids = _sample_ids(benchmark, limit=3)
    validated = False
    for sample_id in ids:
        validated = _assert_sample_valid(benchmark, sample_id) or validated

    if benchmark_cls.__name__ in _BENCHMARK_CLASSES_WITH_OPTIMAL_PATHS:
        assert validated, (
            f"{benchmark_cls.__name__} was expected to contain optimal paths but none were validated."
        )
