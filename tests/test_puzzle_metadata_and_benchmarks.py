# Author: tinker495.
# Why: Verify PuzzleMetadata JSON serialization round-trip, immutability,
# finite-number validation, family invariance across *Random/*Hard variants,
# semantic-kwarg sensitivity, and Benchmark.get_sample(..., include_path=False)
# parity across DeepCubeA and Santa benchmarks.

from __future__ import annotations

import dataclasses
import json

import pytest

from puxle.benchmark import (
    LightsOutDeepCubeABenchmark,
    RubiksCubeDeepCubeABenchmark,
    RubiksCubeSanta222Benchmark,
    RubiksCubeSantaRandom222Benchmark,
    SlidePuzzleDeepCubeA15Benchmark,
    SlidePuzzleDeepCubeA24Benchmark,
)
from puxle.core.puzzle_base import PuzzleMetadata
from puxle.puzzles import (
    TSP,
    DotKnot,
    LightsOut,
    LightsOutRandom,
    Maze,
    Room,
    RubiksCube,
    RubiksCubeRandom,
    SlidePuzzle,
    SlidePuzzleHard,
    SlidePuzzleRandom,
    Sokoban,
    SokobanHard,
    TopSpin,
    TowerOfHanoi,
)
from tests._contracts import assert_trees_equal


def test_puzzle_metadata_json_roundtrip_all_puzzles(small_all_puzzles) -> None:
    """Author: tinker495.

    Why: Ensures every native puzzle and adapter exports JSON-serializable
    PuzzleMetadata that round-trips identically through json.dumps/from_dict.
    """
    for key, puzzle in small_all_puzzles.items():
        meta = puzzle.export_metadata()
        assert isinstance(meta, PuzzleMetadata), key
        assert meta.action_size == puzzle.action_size, key

        encoded = json.dumps(meta.to_dict())
        decoded = PuzzleMetadata.from_dict(json.loads(encoded))
        assert decoded == meta, f"{key}: metadata JSON round-trip mismatch"
        assert decoded.to_dict() == meta.to_dict(), key


def test_puzzle_metadata_immutability_and_validation() -> None:
    """Author: tinker495.

    Why: Enforces deep immutability (MappingProxyType + tuples) and rejects
    NaN/inf floats, non-string keys, non-mapping configs, and unsupported types.
    """
    meta = PuzzleMetadata(
        name="Synthetic",
        action_size=4,
        config={"size": 3, "nested": {"vals": [1, 2, 3]}},
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        meta.name = "Mutated"  # type: ignore[misc]

    with pytest.raises(TypeError):
        meta.config["size"] = 99  # type: ignore[index]

    with pytest.raises(TypeError):
        meta.config["nested"]["vals"] = []  # type: ignore[index]

    assert isinstance(meta.config["nested"]["vals"], tuple)

    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            PuzzleMetadata("Synthetic", 4, {"x": bad_float})
        with pytest.raises(ValueError, match="finite"):
            PuzzleMetadata("Synthetic", 4, {"nested": {"x": [1.0, bad_float]}})

    with pytest.raises(TypeError, match="mapping"):
        PuzzleMetadata("Synthetic", 4, [1, 2])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="keys must be strings"):
        PuzzleMetadata("Synthetic", 4, {1: "a"})  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="Unsupported puzzle metadata value"):
        PuzzleMetadata("Synthetic", 4, {"bad": {1, 2}})  # type: ignore[dict-item]


def test_puzzle_metadata_family_invariance_and_sampling_exclusions(
    slide_puzzle_small,
    lightsout_small,
    rubikscube_small,
    sokoban_small,
    room_small,
) -> None:
    """Author: tinker495.

    Why: Confirms *Random/*Hard variants share base family metadata and
    sampling-only kwargs (initial_shuffle, prob_open_extra_door) do not alter
    PuzzleMetadata so checkpoints transfer across difficulty splits.
    """
    assert (
        SlidePuzzleRandom(3).export_metadata() == slide_puzzle_small.export_metadata()
    )
    assert SlidePuzzleHard(3).export_metadata() == slide_puzzle_small.export_metadata()
    assert (
        LightsOutRandom(3, initial_shuffle=2).export_metadata()
        == lightsout_small.export_metadata()
    )
    assert (
        LightsOut(3, initial_shuffle=1).export_metadata()
        == LightsOut(3, initial_shuffle=12).export_metadata()
    )
    assert (
        RubiksCubeRandom(2, initial_shuffle=3).export_metadata()
        == rubikscube_small.export_metadata()
    )
    assert (
        RubiksCube(2, initial_shuffle=1).export_metadata()
        == RubiksCube(2, initial_shuffle=15).export_metadata()
    )
    assert SokobanHard().export_metadata() == sokoban_small.export_metadata()
    assert (
        Room(5, prob_open_extra_door=0.25).export_metadata()
        == room_small.export_metadata()
    )


def test_puzzle_metadata_semantic_kwarg_sensitivity(
    slide_puzzle_small,
    lightsout_small,
    rubikscube_small,
    topspin_small,
    dotknot_small,
    sokoban_small,
    hanoi_small,
    tsp_small,
    maze_small,
    room_small,
) -> None:
    """Author: tinker495.

    Why: Ensures any kwarg changing state meaning, action semantics, or solved
    condition produces a distinct PuzzleMetadata so incompatible checkpoints
    are rejected on reload.
    """
    assert SlidePuzzle(4).export_metadata() != slide_puzzle_small.export_metadata()
    assert LightsOut(4).export_metadata() != lightsout_small.export_metadata()
    assert (
        RubiksCube(2, metric="UQTM").export_metadata()
        != rubikscube_small.export_metadata()
    )
    assert (
        RubiksCube(2, color_embedding=False).export_metadata()
        != rubikscube_small.export_metadata()
    )
    assert (
        TopSpin(6, turnstile_size=3).export_metadata()
        != topspin_small.export_metadata()
    )
    assert DotKnot(4, color_num=2).export_metadata() != dotknot_small.export_metadata()
    assert (
        Sokoban(
            solve_condition=Sokoban.SolveCondition.ALL_BOXES_ON_TARGET_AND_PLAYER_ON_TARGET
        ).export_metadata()
        != sokoban_small.export_metadata()
    )
    assert TowerOfHanoi(4).export_metadata() != hanoi_small.export_metadata()
    assert TSP(6).export_metadata() != tsp_small.export_metadata()
    assert Maze(9).export_metadata() != maze_small.export_metadata()
    assert Room(7).export_metadata() != room_small.export_metadata()


@pytest.mark.parametrize(
    "benchmark_cls",
    [
        SlidePuzzleDeepCubeA15Benchmark,
        SlidePuzzleDeepCubeA24Benchmark,
        RubiksCubeDeepCubeABenchmark,
        LightsOutDeepCubeABenchmark,
        RubiksCubeSanta222Benchmark,
        RubiksCubeSantaRandom222Benchmark,
    ],
    ids=lambda cls: cls.__name__,
)
def test_benchmark_get_sample_include_path_false_parity(
    benchmark_cls, benchmark_instances
) -> None:
    """Author: tinker495.

    Why: Verifies Benchmark.get_sample(id, include_path=False) skips eager
    optimal_path reconstruction (leaving optimal_path=None) while returning
    identical state, solve_config, optimal_action_sequence, optimal_path_costs,
    and verify_solution outcome as include_path=True across DeepCubeA & Santa.
    """
    benchmark = benchmark_instances(benchmark_cls)
    sample_id = next(iter(benchmark.sample_ids()))

    with_path = benchmark.get_sample(sample_id, include_path=True)
    without_path = benchmark.get_sample(sample_id, include_path=False)

    assert without_path.optimal_path is None
    assert_trees_equal(without_path.state, with_path.state, "sample.state")
    assert_trees_equal(
        without_path.solve_config, with_path.solve_config, "sample.solve_config"
    )
    assert without_path.optimal_action_sequence == with_path.optimal_action_sequence
    assert without_path.optimal_path_costs == with_path.optimal_path_costs

    if with_path.optimal_action_sequence:
        assert with_path.optimal_path is not None
        assert len(with_path.optimal_path) == len(with_path.optimal_action_sequence)
        assert benchmark.verify_solution(without_path) is True
        assert benchmark.verify_solution(with_path) is True
    else:
        assert with_path.optimal_path is None


def test_pddl_metadata_distinguishes_goal_and_action_schema_perturbations(
    tmp_path,
) -> None:
    """Author: tinker495.

    Why: Regression test for EC15 verifying PDDL.export_metadata() produces
    distinct metadata when two PDDL instances share identical domain/problem
    names, grounded_atoms, and action_size but differ in goal_mask, action
    preconditions/effects, or action declaration order (action index mapping).
    """
    from puxle.puzzles.adapters.pddl import PDDL

    base_domain = """(define (domain hop-world)
  (:requirements :strips :negative-preconditions)
  (:constants a b c)
  (:predicates (at ?x))
  (:action hop-ab
    :parameters ()
    :precondition (at a)
    :effect (and (not (at a)) (at b)))
  (:action hop-bc
    :parameters ()
    :precondition (at b)
    :effect (and (not (at b)) (at c))))
"""
    effect_perturbed_domain = """(define (domain hop-world)
  (:requirements :strips :negative-preconditions)
  (:constants a b c)
  (:predicates (at ?x))
  (:action hop-ab
    :parameters ()
    :precondition (and (at a) (not (at c)))
    :effect (and (not (at a)) (at b)))
  (:action hop-bc
    :parameters ()
    :precondition (at b)
    :effect (and (not (at b)) (at c))))
"""
    # Swaps the transition semantics between action names `hop-ab` and `hop-bc`,
    # preserving domain/problem names, grounded atoms, action count, and the
    # multiset of transitions while permuting action-index semantics.
    reordered_domain = """(define (domain hop-world)
  (:requirements :strips :negative-preconditions)
  (:constants a b c)
  (:predicates (at ?x))
  (:action hop-ab
    :parameters ()
    :precondition (at b)
    :effect (and (not (at b)) (at c)))
  (:action hop-bc
    :parameters ()
    :precondition (at a)
    :effect (and (not (at a)) (at b))))
"""
    base_problem = """(define (problem hop-p1)
  (:domain hop-world)
  (:init (at a))
  (:goal (at c)))
"""
    goal_perturbed_problem = """(define (problem hop-p1)
  (:domain hop-world)
  (:init (at a))
  (:goal (at b)))
"""

    d_base = tmp_path / "domain_base.pddl"
    d_eff = tmp_path / "domain_eff.pddl"
    d_ord = tmp_path / "domain_ord.pddl"
    p_base = tmp_path / "problem_base.pddl"
    p_goal = tmp_path / "problem_goal.pddl"

    d_base.write_text(base_domain, encoding="utf-8")
    d_eff.write_text(effect_perturbed_domain, encoding="utf-8")
    d_ord.write_text(reordered_domain, encoding="utf-8")
    p_base.write_text(base_problem, encoding="utf-8")
    p_goal.write_text(goal_perturbed_problem, encoding="utf-8")

    env_base = PDDL(d_base, p_base)
    env_same = PDDL(d_base, p_base)
    env_goal = PDDL(d_base, p_goal)
    env_eff = PDDL(d_eff, p_base)
    env_ord = PDDL(d_ord, p_base)

    # Confirm all variants share identical domain/problem names, atoms, and action count.
    for other in (env_same, env_goal, env_eff, env_ord):
        assert other.domain.name == env_base.domain.name
        assert other.problem.name == env_base.problem.name
        assert other.grounded_atoms == env_base.grounded_atoms
        assert other.action_size == env_base.action_size

    meta_base = env_base.export_metadata()
    meta_same = env_same.export_metadata()
    meta_goal = env_goal.export_metadata()
    meta_eff = env_eff.export_metadata()
    meta_ord = env_ord.export_metadata()

    assert meta_same == meta_base
    assert (
        PuzzleMetadata.from_dict(json.loads(json.dumps(meta_base.to_dict())))
        == meta_base
    )
    assert meta_goal != meta_base
    assert meta_goal.config["goal_mask_sha256"] != meta_base.config["goal_mask_sha256"]
    assert (
        meta_goal.config["grounded_actions_sha256"]
        == meta_base.config["grounded_actions_sha256"]
    )
    assert meta_eff != meta_base
    assert (
        meta_eff.config["grounded_actions_sha256"]
        != meta_base.config["grounded_actions_sha256"]
    )
    assert meta_eff.config["goal_mask_sha256"] == meta_base.config["goal_mask_sha256"]
    assert meta_ord != meta_base
    assert (
        meta_ord.config["grounded_actions_sha256"]
        != meta_base.config["grounded_actions_sha256"]
    )
