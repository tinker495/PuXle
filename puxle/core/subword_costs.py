"""Start-independent costs of action sequences, shared by every left-invariant puzzle.

A puzzle contributes only its rule for which actions amount to the identity. The search for
cheaper equivalents and the pricing below are the same for all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import chex
import jax
import jax.numpy as jnp
import numpy as np
import xtructure.numpy as xnp
from xtructure import HashTable, Xtructurable

_BFS_PARENT_CHUNK = 2**14

type IdentityPredicate = Callable[[Xtructurable, Xtructurable], jax.Array | bool]
type _StepFn = Callable[
    [Xtructurable, jax.Array, jax.Array], tuple[Xtructurable, chex.Array]
]


@dataclass(frozen=True)
class SubwordCosts:
    """Prices action sequences by replaying them from one reference state.

    The puzzle's ``is_identity`` decides which sequences cancel out. ``table`` holds the
    states up to the radius away from ``origin``, excluding ``origin`` itself. ``distances``
    is aligned with its flat slots and is ``inf`` in empty ones. Build it with
    :meth:`puxle.core.puzzle_base.Puzzle.build_subword_costs`.
    """

    origin: Xtructurable
    step: _StepFn
    is_identity: IdentityPredicate
    table: HashTable
    distances: jax.Array

    def __call__(self, actions: jax.Array, max_window: int) -> jax.Array:
        """Return the cost of every subword of up to ``max_window`` actions.

        ``actions`` is ``[sequences, moves]`` in play order. ``result[n, s, i]`` belongs to
        the ``n + 1`` actions starting at move ``i`` and is ``inf`` when they run past the
        end. It is the optimal cost of any sequence with the same effect when that lies
        within the radius, and the cost of playing the actions as given otherwise. It is
        ``0`` exactly when the puzzle judges the actions to be the identity.
        """
        num_moves = actions.shape[1]
        window = min(max_window, num_moves)
        columns = jnp.arange(num_moves)
        start = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (actions.size, *leaf.shape)),
            self.origin,
        )
        returned = jax.vmap(self.is_identity, in_axes=(None, 0))

        def extend(
            carry: tuple[Xtructurable, jax.Array], offset: jax.Array
        ) -> tuple[tuple[Xtructurable, jax.Array], jax.Array]:
            # Column i extends its subword by move i + offset. Subwords that would pass the
            # end are blocked, which makes their cost infinite.
            states, played = carry
            inside = jnp.broadcast_to(
                columns < num_moves - offset, actions.shape
            ).reshape(-1)
            states, step_costs = self.step(
                states, jnp.roll(actions, -offset, axis=1).reshape(-1), inside
            )
            played = played + step_costs
            slots, found = self.table.lookup_parallel(states, inside)
            optimal = jnp.where(found, self.distances[slots.index], jnp.inf)
            optimal = jnp.where(inside & returned(self.origin, states), 0.0, optimal)
            return (states, played), jnp.minimum(played, optimal)

        _, costs = jax.lax.scan(
            extend,
            (start, jnp.zeros((actions.size,), dtype=jnp.float32)),
            jnp.arange(window),
        )
        return costs.reshape((window, *actions.shape))


def build_subword_costs(
    origin: Xtructurable,
    step: _StepFn,
    expand: Callable[[Xtructurable, jax.Array], tuple[Xtructurable, chex.Array]],
    is_identity: IdentityPredicate,
    radius: int,
    *,
    max_states: int,
) -> SubwordCosts:
    """Tabulate the optimal cost of every effect reachable within ``radius`` moves.

    ``step(states, actions, filleds)`` plays one action per state and
    ``expand(states, filleds)`` plays every action from each state.

    Breadth-first order is exact only when all moves cost the same, so mixed costs raise
    ``ValueError``. So does a table larger than ``max_states``: a truncated shell would
    silently turn missing states into wrong costs.
    """
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if max_states < 1:
        raise ValueError(f"max_states must be positive, got {max_states}")

    @jax.jit
    def expand_unseen(
        seen: HashTable, parents: Xtructurable, filled: jax.Array
    ) -> tuple[Xtructurable, jax.Array, jax.Array, jax.Array]:
        neighbours, costs = expand(parents, filled)
        neighbours, costs = neighbours.flatten(), costs.flatten()
        valid = jnp.isfinite(costs)
        representative = xnp.unique_mask(neighbours, filled=valid, exact=True)
        _, found = seen.lookup_parallel(neighbours, representative, assume_unique=True)
        fresh, count = xnp.compact(neighbours, representative & ~found)
        max_cost = jnp.max(jnp.where(valid, costs, -jnp.inf))
        return fresh, count, jnp.min(costs), max_cost

    @jax.jit
    def insert(
        table: HashTable, states: Xtructurable, filled: jax.Array
    ) -> tuple[HashTable, jax.Array]:
        table, _, _, slots = table.parallel_insert(states, filled, assume_unique=True)
        return table, slots.index

    root = origin[jnp.newaxis]
    seen = HashTable.build(type(origin), 0, max_states)
    seen, _ = insert(seen, root, jnp.ones((1,), dtype=jnp.bool_))
    layers = [root]
    num_states = 1
    move_cost: float | None = None
    for depth in range(1, radius + 1):
        fresh_chunks = []
        for parents, filled in _padded_chunks(layers[-1]):
            fresh, count, min_cost, max_cost = expand_unseen(seen, parents, filled)
            fresh_count, low, high = (
                x.item() for x in jax.device_get((count, min_cost, max_cost))
            )
            if np.isfinite(low):
                if low <= 0.0 or low != high or move_cost not in (None, low):
                    raise ValueError(
                        "Exact subword costs require one positive cost for all moves"
                    )
                move_cost = low
            num_states += fresh_count
            if num_states > max_states:
                raise ValueError(
                    f"Subword costs of radius {radius} exceed max_states={max_states} "
                    f"at depth {depth}"
                )
            if fresh_count:
                seen, _ = insert(seen, fresh, jnp.arange(fresh.shape[0]) < fresh_count)
                fresh_chunks.append(fresh[:fresh_count])
        if not fresh_chunks:
            break
        layers.append(xnp.concatenate(fresh_chunks))
    del seen

    # Size the retained table by its contents, not by the caller's safety limit. The origin
    # stays out because the puzzle's own predicate judges returns to it.
    table = HashTable.build(type(origin), 0, max(num_states - 1, 1))
    distances = jnp.full(table.shape, jnp.inf, dtype=jnp.float32)
    for depth, layer in enumerate(layers[1:], start=1):
        for states, filled in _padded_chunks(layer):
            table, slots = insert(table, states, filled)
            distances = xnp.update_on_condition(
                distances,
                slots,
                filled,
                depth * (move_cost or 0.0),
                unique_indices=True,
            )
    if int(table.size) != num_states - 1:
        raise RuntimeError(f"Stored {int(table.size)} of {num_states - 1} states")
    return SubwordCosts(origin, step, is_identity, table, distances)


def _padded_chunks(states: Xtructurable) -> Iterator[tuple[Xtructurable, jax.Array]]:
    """Yield fixed-width slices so every chunk reuses one compiled shape."""
    total = states.shape[0]
    for start in range(0, total, _BFS_PARENT_CHUNK):
        rows = jnp.arange(start, start + _BFS_PARENT_CHUNK)
        yield states[jnp.minimum(rows, total - 1)], rows < total
