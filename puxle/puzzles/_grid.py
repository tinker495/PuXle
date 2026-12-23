"""Signed coordinates for moves on flat square boards."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))


class GridMoves(NamedTuple):
    """Address one action or all four (action=None) without clipping candidates."""

    size: int
    action: jax.Array | None = None

    def position(self, cell: jax.Array) -> jax.Array:
        return jnp.array([cell // self.size, cell % self.size])

    def offsets(
        self, directions: tuple[tuple[int, int], ...] = DIRECTIONS
    ) -> jax.Array:
        steps = jnp.array(directions)
        return steps if self.action is None else steps[self.action]

    def cell_index(self, position: jax.Array) -> jax.Array:
        if self.action is None:
            return position[:, 0] * self.size + position[:, 1]
        return position[0] * self.size + position[1]

    def in_bounds(
        self, position: jax.Array, *, active: jax.Array | None = None
    ) -> jax.Array:
        # A negative column can flatten to a valid cell in the previous row.
        axis = 1 if self.action is None else None
        valid = (position >= 0).all(axis=axis)
        if active is not None:
            valid = active & valid
        return valid & (position < self.size).all(axis=axis)
