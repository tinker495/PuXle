from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Generic,
    Hashable,
    Iterable,
    Optional,
    Sequence,
    TypeVar,
)

import jax
import jax.numpy as jnp
from xtructure import Xtructurable

from puxle.core.puzzle_base import Puzzle

__all__ = ["BenchmarkSample", "Benchmark"]

StateT = TypeVar("StateT", bound=Xtructurable)
SolveConfigT = TypeVar("SolveConfigT", bound=Xtructurable)


@dataclass(frozen=True)
class BenchmarkSample(Generic[StateT, SolveConfigT]):
    """Immutable container for a single benchmark instance.

    Attributes:
        state: Initial puzzle state for this sample.
        solve_config: Instance context and goal specification for this sample.
        optimal_action_sequence: Known-optimal action string list, or
            ``None`` if unavailable.
        optimal_path: Sequence of states along the optimal path, or
            ``None``.
        optimal_path_costs: Total cost of the optimal path, or ``None``.
    """

    state: StateT
    solve_config: SolveConfigT
    optimal_action_sequence: Optional[None | Sequence[str]]
    optimal_path: Optional[None | Sequence[StateT]]
    optimal_path_costs: Optional[None | float]


class Benchmark(ABC, Generic[StateT, SolveConfigT]):
    """Abstract base class for a benchmark dataset.

    Subclasses must implement:

    * :meth:`build_puzzle` — create the :class:`Puzzle` instance.
    * :meth:`load_dataset` — load or generate the raw dataset.
    * :meth:`get_sample` — retrieve a :class:`BenchmarkSample` by ID.

    The base class provides lazy caching for ``puzzle`` and ``dataset``
    plus a default ``sample_ids`` implementation for datasets with a
    ``"states"`` list. It also provides generic :meth:`verify_solution`
    logic that checks both validity (is the final state solved?) and
    optimality (is the cost ≤ optimal?).
    """

    def __init__(self) -> None:
        self._puzzle: Puzzle | None = None
        self._dataset: Any = None
        self._notation_to_action: dict[str, int] | None = None
        self._jitted_step = None
        self._solve_config_cache: SolveConfigT | None = None

    @property
    def puzzle(self) -> Puzzle:
        """Return the puzzle used for this benchmark, constructing it lazily."""
        if self._puzzle is None:
            self._puzzle = self.build_puzzle()
        return self._puzzle

    @abstractmethod
    def build_puzzle(self) -> Puzzle:
        """Instantiate the puzzle that defines this benchmark."""

    @property
    def dataset(self) -> Any:
        """Load the dataset on demand and cache the result."""
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return self._dataset

    @abstractmethod
    def load_dataset(self) -> Any:
        """Return the raw dataset object backing the benchmark."""

    def sample_ids(self) -> Iterable[Hashable]:
        """Return iterable sample identifiers available in the dataset."""
        return range(len(self.dataset["states"]))

    @abstractmethod
    def get_sample(
        self, sample_id: Hashable, *, include_path: bool = True
    ) -> BenchmarkSample[StateT, SolveConfigT]:
        """Fetch the state, solve configuration and optimal action sequence for a sample.

        Args:
            sample_id: Identifier from :meth:`sample_ids`.
            include_path: When ``False``, skip eager per-step state path
                reconstruction (leaving ``optimal_path=None``) while keeping
                ``optimal_action_sequence`` and ``optimal_path_costs`` intact.
        """

    def verify_solution(
        self,
        sample: BenchmarkSample[StateT, SolveConfigT],
        states: Sequence[StateT] | None = None,
        action_sequence: Sequence[str] | None = None,
    ) -> bool | None:
        """
        Verify that a solution is valid and optimal for the given sample.

        If `action_sequence` or `states` are provided, they are treated as the candidate solution.
        Otherwise, verifies `sample.optimal_action_sequence`.

        Returns:
            - True: if valid (solved) and length matches optimal (<= optimal cost).
            - False: if invalid (not solved) or suboptimal (> optimal cost).
            - None: if valid (solved) but sample has no optimal info to compare against.
        """
        target_sequence = (
            action_sequence
            if action_sequence is not None
            else sample.optimal_action_sequence
        )
        target_path = states if states is not None else sample.optimal_path

        if target_sequence is None:
            if target_path and not action_sequence:
                # Only raise if we are validating the sample itself and it's inconsistent
                if sample.optimal_path and not sample.optimal_action_sequence:
                    raise ValueError(
                        "Sample has optimal_path but no optimal_action_sequence."
                    )
            # If no sequence provided and sample has none, we can't verify steps.
            # But if path provided, we can check validity.
            if target_path is None:
                return None

        final_state: StateT
        # Use path if available to avoid simulation
        if target_path:
            final_state = target_path[-1]
        else:
            # Reconstruct the path from the action sequence via the shared helper.
            reconstructed = self._build_optimal_path(
                sample.state, sample.solve_config, target_sequence
            )
            final_state = reconstructed[-1] if reconstructed else sample.state

        # 1. Check validity
        if not self.puzzle.is_solved(sample.solve_config, final_state):
            return False

        # 2. Check optimality
        if sample.optimal_action_sequence is None:
            return None

        optimal_cost = sample.optimal_path_costs
        if optimal_cost is None:
            optimal_cost = len(sample.optimal_action_sequence)

        candidate_cost = 0
        if action_sequence is not None:
            candidate_cost = len(action_sequence)
        elif states is not None:
            candidate_cost = max(0, len(states) - 1)
        else:
            # Verifying sample against itself
            candidate_cost = len(sample.optimal_action_sequence)

        # Allow for floating point inaccuracies if costs are floats
        if candidate_cost > optimal_cost:
            if math.isclose(candidate_cost, optimal_cost):
                return True
            return False

        return True

    def _ensure_solve_config(self) -> SolveConfigT:
        """Return the puzzle solve configuration, building it once and caching it."""
        if self._solve_config_cache is None:
            self._solve_config_cache = self.puzzle.get_solve_config()
        return self._solve_config_cache

    @staticmethod
    def _normalize_dataset_path(dataset_path: str | Path | None) -> Path | None:
        return Path(dataset_path).expanduser().resolve() if dataset_path else None

    def _ensure_cached(self, attr_name: str, factory: Callable[[], Any]) -> Any:
        value = getattr(self, attr_name)
        if value is None:
            value = factory()
            setattr(self, attr_name, value)
        return value

    def _build_action_lookup(self) -> dict[str, int]:
        """Build a mapping from action notation to action index."""
        if self._notation_to_action is None:
            puzzle = self.puzzle
            self._notation_to_action = {
                puzzle.action_to_string(action): action
                for action in range(puzzle.action_size)
            }
        return self._notation_to_action

    def _build_optimal_path(
        self,
        initial_state: StateT,
        solve_config: SolveConfigT,
        action_sequence: Sequence[str] | None,
    ) -> tuple[StateT, ...] | None:
        """Reconstruct the sequence of states from an action sequence."""
        if not action_sequence:
            return tuple() if action_sequence is not None else None

        action_lookup = self._build_action_lookup()
        step_fn = self._ensure_cached("_jitted_step", self._build_jitted_step)
        current_state = initial_state
        path: list[StateT] = []

        for step, notation in enumerate(action_sequence, start=1):
            try:
                action_idx = action_lookup[notation]
            except KeyError as exc:
                raise KeyError(
                    f"Unknown action notation '{notation}' at step {step}"
                ) from exc

            next_state, _ = step_fn(solve_config, current_state, jnp.int32(action_idx))
            path.append(next_state)
            current_state = next_state

        return tuple(path)

    def _build_jitted_step(self):
        """One jitted `get_actions` step: eager `get_neighbours` per move dispatched
        every transition op separately (~1 ms per move on GPU)."""
        puzzle = self.puzzle

        def step(solve_config, state, action):
            return puzzle.get_actions(solve_config, state, action, True)

        return jax.jit(step)
