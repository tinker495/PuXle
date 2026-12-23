from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Annotated, Any, Optional

import chex
import jax
import jax.numpy as jnp
import numpy as np
from xtructure import FieldDescriptor, RaggedArray, Xtructurable
from xtructure.core.layout import get_type_layout

from puxle.render import attach_state_renderer
from puxle.render.state_renderer import (
    make_state_img_renderer,
    make_state_str_renderer,
)

type MetadataValue = (
    str
    | int
    | float
    | bool
    | None
    | Mapping[str, MetadataValue]
    | Sequence[MetadataValue]
)


def _copy_metadata(value: MetadataValue, *, frozen: bool) -> MetadataValue:
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("Puzzle metadata numbers must be finite.")
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Puzzle metadata object keys must be strings.")
        fields = {k: _copy_metadata(v, frozen=frozen) for k, v in value.items()}
        return MappingProxyType(fields) if frozen else fields
    if isinstance(value, Sequence):
        items = (_copy_metadata(item, frozen=frozen) for item in value)
        return tuple(items) if frozen else list(items)
    raise TypeError(f"Unsupported puzzle metadata value: {type(value).__name__}")


@dataclass(frozen=True)
class PuzzleMetadata:
    """Everything needed to interpret a puzzle's states, actions and goals.

    Consumers that persist puzzle-bound data, such as trained networks, record this and compare
    it when they reload. ``name`` is the puzzle family, shared by goal-sampling variants such as
    ``*Random`` and ``*Hard``. ``config`` holds every setting that changes what a state, an
    action or the solved condition means, including class-level constants such as the number of
    pegs, as JSON values. Settings that only change which instances are sampled, such as
    ``initial_shuffle``, a dataset split or level file, are excluded.
    """

    name: str
    action_size: int
    config: Mapping[str, MetadataValue]

    def __post_init__(self) -> None:
        if not isinstance(self.config, Mapping):
            raise TypeError("Puzzle metadata config must be a mapping.")
        object.__setattr__(self, "config", _copy_metadata(self.config, frozen=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "action_size": self.action_size,
            "config": _copy_metadata(self.config, frozen=False),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PuzzleMetadata":
        return cls(
            name=data["name"],
            action_size=data["action_size"],
            config=data["config"],
        )


class Puzzle(ABC):
    """Abstract base class for all PuXle puzzle and planning environments.

    Every concrete puzzle subclass must:

    1. Set ``action_size`` (number of possible actions).
    2. Implement :meth:`define_state_class` to return a ``Xtructurable`` subclass.
    3. Implement :meth:`_apply`, :meth:`get_solve_config`,
       :meth:`get_initial_state`, :meth:`get_string_parser`, and :meth:`get_img_parser`.
       Override :meth:`is_solved` when the goal is not one complete state.

    The base class handles JIT compilation of core methods and provides
    default batch and inverse-neighbour logic. Native puzzles also implement
    :meth:`_get_neighbours` to optimize all-action expansion independently of
    the single-action kernel.

    Attributes:
        ACTION_DTYPE: Dtype for storing action ids. Its largest value is reserved for
            "no action", so it also bounds ``action_size``.
        action_size: Number of discrete actions available in this puzzle.
        State: The ``Xtructurable`` subclass representing states (set during ``__init__``).
        InstanceContext: The ``Xtructurable`` subclass for action validity,
            transitions, and edge costs.
        GoalSpec: The ``Xtructurable`` subclass for solved predicates, rewards,
            and objectives.
        SolveConfig: The fixed two-child ``Xtructurable`` configuration class.
    """

    ACTION_DTYPE = jnp.uint16
    action_size: int = None
    renderer_host_inputs: bool = True

    @property
    def supports_sparse_neighbours(self) -> bool:
        """Whether this puzzle provides a dedicated sparse ragged neighbour kernel."""
        return False

    @property
    def inverse_action_map(self) -> Optional[jnp.ndarray]:
        """
        Returns an array mapping each action to its inverse, or None if not defined.
        If implemented, this method should return a jnp.ndarray where `map[i]` is the
        inverse of action `i`. This is used by the default `get_inverse_neighbours`
        to automatically calculate inverse transitions for reversible puzzles.

        For example, if action 0 is 'up' and 1 is 'down', then the map
        should contain inverse_action_map[0] = 1 and inverse_action_map[1] = 0.

        If this is not implemented or returns None, `get_inverse_neighbours` will raise
        a NotImplementedError.
        """
        return None

    @property
    def is_reversible(self) -> bool:
        """
        Indicates whether the puzzle is fully reversible through the inverse_action_map.
        This is true if an inverse_action_map is provided.
        Puzzles with custom, non-symmetric inverse logic (like Sokoban)
        should override this to return False.
        """
        return self.inverse_action_map is not None

    State = InstanceContext = GoalSpec = SolveConfig = Xtructurable

    def define_instance_context_class(self) -> type[Xtructurable]:
        """Return the instance-specific transition context type.

        The default context is empty because most puzzles encode all transition
        rules in their class and state.
        """

        class InstanceContext(Xtructurable):
            pass

        return InstanceContext

    def define_goal_spec_class(self) -> type[Xtructurable]:
        """Return the objective type.

        A goal described by one target state uses the state class directly.
        """
        return self.State

    @abstractmethod
    def define_state_class(self) -> type[Xtructurable]:
        """Return the ``Xtructurable`` subclass used for puzzle states.

        Subclasses **must** implement this method.  The returned class should
        use :class:`FieldDescriptor` to declare its fields.

        Returns:
            A ``Xtructurable`` subclass describing the puzzle state.
        """
        pass

    @property
    def has_target(self) -> bool:
        """Return whether the goal specification class is exactly ``State``."""
        return self.GoalSpec is self.State

    @property
    def has_goal_data(self) -> bool:
        """Return whether the goal specification has stored data leaves."""
        return bool(get_type_layout(self.GoalSpec).leaves)

    @property
    def fixed_target(self) -> bool:
        """
        This function should return a boolean that indicates whether the target state is fixed and doesn't change.
        default is has_target, but if the target state is not fixed, you should redefine this function.
        """
        return self.has_target

    def export_metadata(self) -> PuzzleMetadata:
        """Return the puzzle family, action count and every setting that defines its meaning.

        Each puzzle family implements this. A new constructor argument or class constant that
        changes how states, actions or goals are read must be added to ``config``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not export metadata.")

    def __init__(self, **kwargs):
        """Initialise the puzzle.

        Subclass constructors **must** call ``super().__init__(**kwargs)``
        after setting ``action_size`` and any instance attributes needed by
        the dynamic class builders or :meth:`data_init`.

        This method:

        1. Calls :meth:`data_init` for optional dataset loading.
        2. Builds ``State``, ``InstanceContext``, ``GoalSpec``, and ``SolveConfig`` classes.
        3. JIT-compiles core methods (``get_neighbours``, ``is_solved``, etc.).
        4. Validates ``action_size`` and pre-computes the inverse-action permutation.

        Raises:
            ValueError: If ``action_size`` is still ``None`` after subclass init, or
                exceeds the ids :attr:`ACTION_DTYPE` can store.
        """
        super().__init__()
        self.data_init()

        self.State = self.define_state_class()
        self.InstanceContext = self.define_instance_context_class()
        self.GoalSpec = self.define_goal_spec_class()

        class SolveConfig(Xtructurable):
            InstanceContext: Annotated[
                Xtructurable, FieldDescriptor.scalar(dtype=self.InstanceContext)
            ]
            GoalSpec: Annotated[
                Xtructurable, FieldDescriptor.scalar(dtype=self.GoalSpec)
            ]

        self.SolveConfig = SolveConfig
        img_parser = self.get_img_parser()
        str_parser = self.get_string_parser()
        self._render_state_img = make_state_img_renderer(
            img_parser, host_inputs=self.renderer_host_inputs
        )
        self._render_state_str = make_state_str_renderer(str_parser)
        self.State = attach_state_renderer(
            self.State,
            img_parser,
            str_parser,
            host_inputs=self.renderer_host_inputs,
        )
        self.SolveConfig = attach_state_renderer(
            self.SolveConfig,
            self.get_solve_config_img_parser(),
            self.get_solve_config_string_parser(),
            host_inputs=self.renderer_host_inputs,
        )

        self.get_initial_state = jax.jit(self.get_initial_state)
        self.get_solve_config = jax.jit(self.get_solve_config)
        self.get_inits = jax.jit(self.get_inits)
        self.get_actions = jax.jit(self.get_actions)
        self._replay_block = jax.jit(self._replay_block)
        self.batched_get_actions = jax.jit(
            self.batched_get_actions, static_argnums=(4,)
        )
        self.get_neighbours = jax.jit(self.get_neighbours)
        self.batched_get_neighbours = jax.jit(
            self.batched_get_neighbours, static_argnums=(3,)
        )
        self._sparse_neighbour_cls: type[Xtructurable] | None = None
        self.batched_get_neighbours_ragged = jax.jit(
            self.batched_get_neighbours_ragged,
            static_argnames=("max_nnz", "multi_solve_config"),
        )
        self.is_solved = jax.jit(self.is_solved)
        self.batched_is_solved = jax.jit(self.batched_is_solved, static_argnums=(2,))

        if self.action_size is None:
            raise ValueError(
                f"{self.__class__.__name__} must define `action_size` before calling Puzzle.__init__"
            )
        max_action_size = int(jnp.iinfo(self.ACTION_DTYPE).max)
        if self.action_size > max_action_size:
            raise ValueError(
                f"{self.__class__.__name__} has action_size={self.action_size}, "
                f"but action ids support at most {max_action_size} actions."
            )

        # _inverse_action_permutation is either None or an array of indices such that
        # the i-th inverse neighbour is neighbours[_inverse_action_permutation[i]]
        # where neighbours are the forward neighbours from get_neighbours.
        self._inverse_action_permutation = self.inverse_action_map

    @property
    def inverse_action_permutation(self) -> Optional[jnp.ndarray]:
        """Return inverse-neighbour permutation indices for reversible puzzles."""
        return self._inverse_action_permutation

    def data_init(self):
        """Hook for loading datasets or heavy resources during init.

        Called *before* ``define_state_class()``.  Override in puzzles that
        require external data (e.g., Sokoban level files).
        """
        pass

    def render_img(
        self,
        state: Xtructurable,
        *,
        size: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Render ``state`` as a normalized host ``uint8`` ``(H, W, 3)`` RGB image."""
        return self._render_state_img(state, size=size, **kwargs)

    def render_str(self, state: Xtructurable, **kwargs: Any) -> str:
        """Render ``state`` as a human-readable string."""
        return self._render_state_str(state, **kwargs)

    def get_solve_config_string_parser(self) -> Callable:
        """Return a callable that renders a ``SolveConfig`` as a string.

        The default implementation delegates to :meth:`get_string_parser` on
        ``solve_config.GoalSpec``. Override when the goal is not one state.

        Returns:
            A function ``(solve_config: SolveConfig) -> str``.
        """
        assert self.has_target, (
            "You should redefine this function, because this function is only for target state"
            f"has_target: {self.has_target}"
            f"GoalSpec: {get_type_layout(self.GoalSpec).field_names}"
        )
        stringparser_state = self.get_string_parser()

        def stringparser(solve_config: "Puzzle.SolveConfig", **kwargs) -> str:
            return stringparser_state(solve_config.GoalSpec, **kwargs)

        return stringparser

    @abstractmethod
    def get_string_parser(self) -> Callable:
        """Return a callable that renders a ``State`` as a human-readable string.

        Returns:
            A function ``(state: State, **kwargs) -> str``.
        """
        pass

    def get_solve_config_img_parser(self) -> Callable:
        """Return a callable that renders a ``SolveConfig`` as an image array.

        The default implementation delegates to :meth:`get_img_parser` on
        ``solve_config.GoalSpec`` when :attr:`has_target` is ``True``. Puzzles
        whose goal is a predicate rather than a single state raise
        ``NotImplementedError`` unless they override this method.

        Returns:
            A function ``(solve_config: SolveConfig) -> np.ndarray``.
        """
        if not self.has_target:
            puzzle_name = type(self).__name__

            def unsupported(solve_config: "Puzzle.SolveConfig", **kwargs):
                raise NotImplementedError(f"{puzzle_name} has no single goal image")

            return unsupported
        imgparser_state = self.get_img_parser()

        def imgparser(solve_config: "Puzzle.SolveConfig", **kwargs):
            return imgparser_state(solve_config.GoalSpec, **kwargs)

        return imgparser

    @abstractmethod
    def get_img_parser(self) -> Callable:
        """Return a callable that renders a ``State`` as an image (NumPy/JAX array).

        Returns:
            A function ``(state: State, **kwargs) -> np.ndarray``
            producing an ``(H, W, 3)`` RGB image.
        """
        pass

    def get_data(self, key=None) -> Any:
        """Optionally sample or return puzzle-specific data used by ``get_inits``.

        Args:
            key: Optional JAX PRNG key for stochastic data selection.

        Returns:
            Puzzle-specific data (e.g., a Sokoban level index) or ``None``.
        """
        return None

    @abstractmethod
    def get_solve_config(self, key=None, data=None) -> SolveConfig:
        """Build and return an instance context and goal specification.

        Args:
            key: Optional JAX PRNG key for stochastic goal generation.
            data: Optional puzzle-specific data from :meth:`get_data`.

        Returns:
            A fixed two-child ``SolveConfig`` instance.
        """
        pass

    @abstractmethod
    def get_initial_state(
        self, solve_config: SolveConfig, key=None, data=None
    ) -> State:
        """Build and return the initial state for a solve configuration.

        Args:
            solve_config: The instance context and goal for this episode.
            key: Optional JAX PRNG key for random scrambling.
            data: Optional puzzle-specific data from :meth:`get_data`.

        Returns:
            A ``State`` instance representing the starting position.
        """
        pass

    def get_inits(self, key=None) -> tuple[SolveConfig, State]:
        """Convenience method returning ``(solve_config, initial_state)``.

        Splits ``key`` internally to call :meth:`get_data`,
        :meth:`get_solve_config`, and :meth:`get_initial_state`.

        Args:
            key: JAX PRNG key.

        Returns:
            A ``(SolveConfig, State)`` tuple.
        """
        if key is None:
            raise ValueError("A random key is required to generate initial states.")
        datakey, solveconfigkey, initkey = jax.random.split(key, 3)
        data = self.get_data(datakey)
        solve_config = self.get_solve_config(solveconfigkey, data)
        return solve_config, self.get_initial_state(solve_config, initkey, data)

    def batched_get_actions(
        self,
        solve_configs: SolveConfig,
        states: State,
        actions: jax.Array,
        filleds: bool | jax.Array = True,
        multi_solve_config: bool = False,
    ) -> tuple[State, chex.Array]:
        """Vectorised version of :meth:`get_actions`.

        Args:
            solve_configs: Solve configurations — single or batched.
            states: Batch of states with leading batch dimension.
            actions: Batch of action indices.
            filleds: Whether to fill invalid moves (broadcast scalar or batch).
            multi_solve_config: If ``True``, ``solve_configs`` has the same
                batch dimension as ``states``; otherwise a single config is
                broadcast.

        Returns:
            ``(next_states, costs)`` with shapes matching the input batch.
        """
        if multi_solve_config:
            return jax.vmap(self.get_actions, in_axes=(0, 0, 0, 0))(
                solve_configs, states, actions, filleds
            )
        else:
            return jax.vmap(self.get_actions, in_axes=(None, 0, 0, 0))(
                solve_configs, states, actions, filleds
            )

    def get_actions(
        self,
        solve_config: SolveConfig,
        state: State,
        action: int | jax.Array,
        filled: bool | jax.Array = True,
    ) -> tuple[State, jax.Array]:
        """Apply a single action, enforcing the filled/inf-cost contract.

        Puzzles implement the pure transition in :meth:`_apply`; this method
        owns the invariant shared by every puzzle: a move is taken only when it
        is both intrinsically valid (finite ``_apply`` cost) and ``filled``,
        otherwise the original ``state`` is returned with ``jnp.inf`` cost.

        Args:
            solve_config: Current solve configuration.
            state: Current puzzle state.
            action: Scalar action index.
            filled: If ``False``, the move is blocked regardless of validity.

        Returns:
            ``(next_state, cost)`` where ``cost`` is ``jnp.inf`` for blocked or
            invalid moves and ``next_state`` is then the unchanged ``state``.
        """
        next_state, cost = self._apply(solve_config, state, jnp.asarray(action))
        cost = jnp.asarray(cost, dtype=jnp.float32)
        valid = jnp.logical_and(filled, jnp.isfinite(cost))
        next_state = jax.tree.map(
            lambda candidate, original: jax.lax.select(valid, candidate, original),
            next_state,
            state,
        )
        return next_state, jax.lax.select(valid, cost, jnp.float32(jnp.inf))

    def _replay_block(self, solve_config, state, actions):
        # Return individual device states so the host need not slice a stacked
        # state tree at each step. Only the small cost vector is read back.
        def step(current, action):
            successor, cost = self.get_actions(solve_config, current, action)
            return successor, (successor, cost)

        _, (states, costs) = jax.lax.scan(step, state, actions, unroll=2)
        return tuple(states[i] for i in range(len(actions))), costs

    def replay_actions(
        self, solve_config: SolveConfig, state: State, actions: Sequence[int]
    ) -> Iterator[tuple[State, float]]:
        """Yield successive states and step costs up to the first blocked move.

        This host iterator excludes the starting state and the blocked move.
        Use in-range indices. Native transitions are evaluated in short blocks
        so path length does not affect the compiled shape.
        """
        # Preserve scalar dispatch for custom transitions and unusual indices.
        if (
            len(actions) <= 1
            or type(self).get_actions is not Puzzle.get_actions
            or any(a < 0 or a >= self.action_size for a in actions)
        ):
            for action in actions:
                state, cost = self.get_actions(solve_config, state, action)
                step_cost = float(cost)
                if not isfinite(step_cost):
                    return
                yield state, step_cost
            return

        width = 16
        for start in range(0, len(actions), width):
            block = actions[start : start + width]
            padded = np.zeros(width, dtype=np.int32)
            padded[: len(block)] = block
            states, costs = self._replay_block(solve_config, state, padded)
            for state, cost in zip(
                states, jax.device_get(costs)[: len(block)], strict=False
            ):
                if not isfinite(cost):
                    return
                yield state, float(cost)

    def _apply(
        self,
        solve_config: SolveConfig,
        state: State,
        action: jax.Array,
    ) -> tuple[State, jax.Array | float]:
        """Pure state transition for one action — the puzzle-specific seam.

        Return ``(next_state, cost)`` for taking ``action`` in ``state``. Set
        ``cost = jnp.inf`` for intrinsically invalid actions; do **not** inspect
        ``filled`` or reset the state — :meth:`get_actions` composes that
        contract once for every puzzle. Puzzles whose transition does not fit
        this shape may override :meth:`get_actions` directly instead.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _apply() or override get_actions()"
        )

    def batched_get_neighbours(
        self,
        solve_configs: SolveConfig,
        states: State,
        filleds: bool | jax.Array = True,
        multi_solve_config: bool = False,
    ) -> tuple[State, chex.Array]:
        """Vectorised version of :meth:`get_neighbours`.

        Args:
            solve_configs: Solve configurations — single or batched.
            states: Batch of states with leading batch dimension.
            filleds: Whether to fill invalid moves.
            multi_solve_config: If ``True``, ``solve_configs`` has the same
                batch dimension as ``states``.

        Returns:
            ``(neighbour_states, costs)`` with shapes
            ``(action_size, batch, ...)`` and ``(action_size, batch)``.
        """
        if multi_solve_config:
            return jax.vmap(self.get_neighbours, in_axes=(0, 0, 0), out_axes=(1, 1))(
                solve_configs, states, filleds
            )
        else:
            return jax.vmap(self.get_neighbours, in_axes=(None, 0, 0), out_axes=(1, 1))(
                solve_configs, states, filleds
            )

    @property
    def SparseNeighbour(self) -> type[Xtructurable]:
        """Lazily constructed ``Xtructurable`` entry stored inside ragged neighbour results."""
        if self._sparse_neighbour_cls is None:
            state_cls = self.State

            class SparseNeighbour(Xtructurable):
                state: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=state_cls)]
                parent_idx: Annotated[
                    jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)
                ]
                action: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.int32)]
                cost: Annotated[jax.Array, FieldDescriptor.scalar(dtype=jnp.float32)]

            self._sparse_neighbour_cls = SparseNeighbour
        return self._sparse_neighbour_cls

    def _batched_get_neighbours_ragged(
        self,
        solve_configs: SolveConfig,
        states: State,
        filleds: bool | jax.Array,
        *,
        max_nnz: int,
        multi_solve_config: bool = False,
    ) -> tuple[RaggedArray, jax.Array]:
        """Default dense-to-ragged adapter; sparse puzzles override without dense materialization."""
        neighbours, costs = self.batched_get_neighbours(
            solve_configs, states, filleds, multi_solve_config=multi_solve_config
        )
        costs_arr = jnp.asarray(costs, dtype=jnp.float32)
        valid_mask = jnp.isfinite(costs_arr.T)
        sparse_cls = self.SparseNeighbour

        def _gather(
            parent_idx: jax.Array, action_idx: jax.Array, active: jax.Array
        ) -> Xtructurable:
            gathered_states = jax.tree_util.tree_map(
                lambda x: x[action_idx, parent_idx], neighbours
            )
            gathered_costs = jnp.where(
                active,
                costs_arr[action_idx, parent_idx],
                jnp.float32(jnp.inf),
            )
            return sparse_cls(
                state=gathered_states,
                parent_idx=parent_idx,
                action=action_idx,
                cost=gathered_costs,
            )

        return RaggedArray.from_2d_mask_with(valid_mask, _gather, max_nnz=max_nnz)

    def batched_get_neighbours_ragged(
        self,
        solve_configs: SolveConfig,
        states: State,
        filleds: bool | jax.Array = True,
        *,
        max_nnz: int,
        multi_solve_config: bool = False,
    ) -> tuple[RaggedArray, jax.Array]:
        """Return active neighbours packed into a CSR ``RaggedArray`` and an ``overflow`` flag.

        The packed ``RaggedArray`` stores :attr:`SparseNeighbour` entries of length
        ``max_nnz`` grouped by parent batch index ``0..batch_size-1``. When the
        total number of valid children in the batch exceeds ``max_nnz``,
        ``overflow`` is ``True`` so callers can fall back without silent drops.
        """
        return self._batched_get_neighbours_ragged(
            solve_configs,
            states,
            filleds,
            max_nnz=max_nnz,
            multi_solve_config=multi_solve_config,
        )

    def get_neighbours(
        self, solve_config: SolveConfig, state: State, filled: bool | jax.Array = True
    ) -> tuple[State, jax.Array]:
        """Compute all successor states for every action.

        The result is equivalent to stacking :meth:`get_actions`. Native puzzles
        implement the all-action kernel independently in :meth:`_get_neighbours`;
        invalid or unfilled actions return the original state and infinite cost.
        Environments without that hook retain their public action method's contract.

        Args:
            solve_config: Current solve configuration.
            state: Current puzzle state.
            filled: If ``False``, every action is blocked.

        Returns:
            ``(neighbour_states, costs)`` where ``neighbour_states`` has
            shape ``(action_size, ...)`` and ``costs`` has shape
            ``(action_size,)``.
        """
        if type(self)._get_neighbours is Puzzle._get_neighbours:
            return jax.vmap(self.get_actions, in_axes=(None, None, 0, None))(
                solve_config, state, jnp.arange(self.action_size), filled
            )
        states, costs = self._get_neighbours(solve_config, state)
        costs = jnp.asarray(costs, dtype=jnp.float32)

        def restore_invalid(candidate, cost):
            return jax.lax.cond(
                jnp.logical_and(filled, jnp.isfinite(cost)),
                lambda: (candidate, cost),
                lambda: (state, jnp.asarray(jnp.inf, dtype=jnp.float32)),
            )

        return jax.vmap(restore_invalid)(states, costs)

    def _get_neighbours(
        self, solve_config: SolveConfig, state: State
    ) -> tuple[State, jax.Array]:
        """Return candidates and costs in action order, without filled handling.

        Native puzzles implement this bulk kernel separately from :meth:`_apply`.
        Environments without this hook retain their :meth:`get_actions` mapping.
        Invalid candidates need not restore the input state; the public method
        owns that invariant for both independently optimized transition paths.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no bulk transition kernel"
        )

    def batched_is_solved(
        self,
        solve_configs: SolveConfig,
        states: State,
        multi_solve_config: bool = False,
    ) -> jax.Array | bool:
        """Vectorised version of :meth:`is_solved`.

        Args:
            solve_configs: Solve configurations — single or batched.
            states: Batch of states.
            multi_solve_config: If ``True``, solve configs are batched
                alongside states.

        Returns:
            Boolean array of shape ``(batch,)``.
        """
        if multi_solve_config:
            return jax.vmap(self.is_solved, in_axes=(0, 0))(solve_configs, states)
        else:
            return jax.vmap(self.is_solved, in_axes=(None, 0))(solve_configs, states)

    def is_solved(self, solve_config: SolveConfig, state: State) -> jax.Array | bool:
        """Return whether ``state`` equals the single-state goal.

        Override when :attr:`GoalSpec` describes a predicate rather than one
        complete target state.
        """
        assert self.has_target, "This puzzle must define its solved predicate"
        return state == solve_config.GoalSpec

    def action_to_string(self, action: int) -> str:
        """Return a human-readable name for the given action index.

        Override in subclasses to provide meaningful names
        (e.g., ``"R"`` for right, ``"U'"`` for counter-clockwise).

        Args:
            action: Integer action index in ``[0, action_size)``.

        Returns:
            String representation of the action.
        """
        return f"action {action}"

    _DIRECTIONAL_LABELS = ("←", "→", "↑", "↓")

    @staticmethod
    def _directional_action_to_string(action: int) -> str:
        """Shared helper for puzzles using 4 directional actions (←→↑↓)."""
        if 0 <= action <= 3:
            return Puzzle._DIRECTIONAL_LABELS[action]
        raise ValueError(f"Invalid action: {action}")

    @staticmethod
    def _grid_visualize_format(size: int) -> str:
        """Build a box-drawing grid format string for an ``size × size`` board."""
        form = "┏━"
        for i in range(size):
            form += "━━" if i != size - 1 else "━━┓"
        form += "\n"
        for i in range(size):
            form += "┃ "
            for j in range(size):
                form += "{:s} "
            form += "┃\n"
        form += "┗━"
        for i in range(size):
            form += "━━" if i != size - 1 else "━━┛"
        return form

    def batched_hindsight_transform(
        self, solve_configs: SolveConfig, states: State
    ) -> SolveConfig:
        """Vectorised version of :meth:`hindsight_transform`.

        Args:
            solve_configs: Batch of solve configurations.
            states: Batch of states to treat as new goals.

        Returns:
            Batch of updated ``SolveConfig`` instances.
        """
        return jax.vmap(self.hindsight_transform)(solve_configs, states)

    def solve_config_to_state_transform(
        self, solve_config: SolveConfig, key: chex.PRNGKey | None = None
    ) -> State:
        """Convert a ``SolveConfig`` into the corresponding target ``State``.

        The default implementation simply extracts ``solve_config.GoalSpec``.
        Override for puzzles whose goal is not a single target state.

        Args:
            solve_config: The solve configuration.
            key: Optional PRNG key (unused in default implementation).

        Returns:
            The target ``State`` encoded in the configuration.

        Raises:
            AssertionError: If ``GoalSpec`` is not exactly ``State``.
        """
        assert self.has_target, "This puzzle does not have target state"
        return solve_config.GoalSpec

    def hindsight_transform(
        self, solve_config: SolveConfig, states: State
    ) -> SolveConfig:
        """Hindsight experience replay: rewrite the goal to match *states*.

        Creates a new ``SolveConfig`` whose ``GoalSpec`` equals the given state,
        preserving its ``InstanceContext``.

        Args:
            solve_config: Original solve configuration (used as template).
            states: State to embed as the new target.

        Returns:
            A new ``SolveConfig`` with ``GoalSpec`` replaced.

        Raises:
            AssertionError: If the puzzle goal is not a simple target state.
        """
        assert self.has_target, "This puzzle does not have target state"
        return solve_config.replace(GoalSpec=states)

    def get_inverse_neighbours(
        self, solve_config: SolveConfig, state: State, filled: bool = True
    ) -> tuple[State, chex.Array]:
        """
        This function should return inverse neighbours and the cost of the move.
        By default, it uses `inverse_action_map` to calculate inverse transitions
        for reversible puzzles. If `inverse_action_map` is not defined, this function
        will raise a NotImplementedError.

        For puzzles that are not reversible (e.g., Sokoban), this method must be
        overridden with a specific implementation.
        """
        if self._inverse_action_permutation is None:
            raise NotImplementedError(
                "This puzzle does not define an `inverse_action_map`. "
                "To use `get_inverse_neighbours`, you must either implement the map "
                "for a reversible puzzle or override this method for a non-reversible one."
            )

        neighbours, costs = self.get_neighbours(solve_config, state, filled)
        # The i-th inverse neighbour is the state from which applying action i leads to the current state.
        # This is found by permuting the forward neighbours using _inverse_action_permutation.
        permuted_neighbours = neighbours[self._inverse_action_permutation]
        permuted_costs = costs[self._inverse_action_permutation]

        return permuted_neighbours, permuted_costs

    def batched_get_inverse_neighbours(
        self,
        solve_configs: SolveConfig,
        states: State,
        filleds: bool = True,
        multi_solve_config: bool = False,
    ) -> tuple[State, chex.Array]:
        """Vectorised version of :meth:`get_inverse_neighbours`.

        Args:
            solve_configs: Solve configurations — single or batched.
            states: Batch of states.
            filleds: Whether to fill invalid moves.
            multi_solve_config: If ``True``, solve configs share the batch dim.

        Returns:
            ``(inverse_neighbour_states, costs)``.
        """
        if multi_solve_config:
            return jax.vmap(
                self.get_inverse_neighbours, in_axes=(0, 0, 0), out_axes=(1, 1)
            )(solve_configs, states, filleds)
        else:
            return jax.vmap(
                self.get_inverse_neighbours, in_axes=(None, 0, 0), out_axes=(1, 1)
            )(solve_configs, states, filleds)

    def _get_shuffled_state(
        self,
        solve_config: "Puzzle.SolveConfig",
        init_state: "Puzzle.State",
        key,
        num_shuffle,
    ):
        """Generate a scrambled state by applying random actions.

        Uses a ``while_loop`` to apply ``num_shuffle`` (±1) random actions,
        avoiding immediate backtracking. For reversible puzzles, this operates
        in O(N) by masking out the inverse of the previously applied action.
        For non-reversible puzzles, it falls back to O(A*N) dense tensor comparison.

        Args:
            solve_config: Solve configuration (passed to ``get_neighbours``).
            init_state: State to start scrambling from (usually the solved state).
            key: JAX PRNG key.
            num_shuffle: Base number of random actions to apply.

        Returns:
            A scrambled ``State``.
        """
        import puxle.core.scramble as scramble

        return scramble._get_shuffled_state(
            self, solve_config, init_state, key, num_shuffle
        )

    def batched_get_random_trajectory(
        self,
        k_max: int,
        shuffle_parallel: int,
        key: chex.PRNGKey,
        non_backtracking_steps: int = 3,
    ):
        import puxle.core.scramble as scramble

        return scramble._batched_get_random_trajectory(
            self, k_max, shuffle_parallel, key, non_backtracking_steps
        )

    def batched_get_random_inverse_trajectory(
        self,
        k_max: int,
        shuffle_parallel: int,
        key: chex.PRNGKey,
        non_backtracking_steps: int = 3,
    ):
        import puxle.core.scramble as scramble

        return scramble._batched_get_random_inverse_trajectory(
            self, k_max, shuffle_parallel, key, non_backtracking_steps
        )

    def __repr__(self):
        state_fields = list(get_type_layout(self.State).field_names)
        solve_config_fields = list(get_type_layout(self.SolveConfig).field_names)
        return (
            f"Puzzle({self.__class__.__name__}, "
            f"action_size={self.action_size}, "
            f"state_fields={state_fields}, "
            f"solve_config_fields={solve_config_fields})"
        )
