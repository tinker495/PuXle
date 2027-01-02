"""JAX bit-packed mask construction for PDDL preconditions, effects, and goals.

Each grounded action is encoded as four 32-bit word-packed bitmasks over the
atom universe (little-bit order matching ``State.atoms``): positive
preconditions, negative preconditions, add effects, and delete effects.
Initial-state and goal masks are also built here.
"""

from __future__ import annotations

import sys
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

if sys.byteorder != "little":
    raise RuntimeError(
        "PDDL bit-packed uint32 masks assume a little-endian host/device layout."
    )


def num_packed_bytes(num_atoms: int) -> int:
    """Return the byte count for 1-bit packed atoms (matching Xtructure bitpack)."""
    return (num_atoms + 7) // 8


def num_packed_words(num_atoms: int) -> int:
    """Return the uint32 word count covering ``num_atoms`` bits."""
    return (num_atoms + 31) // 32


def pack_bool_to_uint32(mask: np.ndarray) -> jnp.ndarray:
    """Pack a boolean array along its last axis into little-bit-order ``uint32`` words."""
    bool_arr = np.asarray(mask, dtype=np.bool_)
    num_atoms = bool_arr.shape[-1]
    n_words = num_packed_words(num_atoms)
    leading = bool_arr.shape[:-1]
    if n_words == 0:
        return jnp.zeros((*leading, 0), dtype=jnp.uint32)
    packed_bytes = np.packbits(bool_arr, axis=-1, bitorder="little")
    pad_bytes = n_words * 4 - packed_bytes.shape[-1]
    if pad_bytes:
        pad_width = [(0, 0)] * packed_bytes.ndim
        pad_width[-1] = (0, pad_bytes)
        packed_bytes = np.pad(packed_bytes, pad_width)
    words = np.ascontiguousarray(packed_bytes).view(np.dtype("<u4"))
    return jnp.asarray(words, dtype=jnp.uint32)


def packed_bytes_to_uint32(atoms_u8: jax.Array, n_words: int) -> jax.Array:
    """Zero-pad 1-bit packed ``uint8`` atoms and bitcast to ``uint32`` words."""
    leading = atoms_u8.shape[:-1]
    if n_words == 0:
        return jnp.zeros((*leading, 0), dtype=jnp.uint32)
    n_bytes = atoms_u8.shape[-1]
    pad_bytes = n_words * 4 - n_bytes
    if pad_bytes:
        pad_width = [(0, 0)] * atoms_u8.ndim
        pad_width[-1] = (0, pad_bytes)
        atoms_u8 = jnp.pad(atoms_u8, pad_width)
    return jax.lax.bitcast_convert_type(
        atoms_u8.reshape((*leading, n_words, 4)), jnp.uint32
    )


def uint32_to_packed_bytes(words_u32: jax.Array, n_bytes: int) -> jax.Array:
    """Bitcast ``uint32`` atom words back to canonical 1-bit packed ``uint8`` bytes."""
    leading = words_u32.shape[:-1]
    if n_bytes == 0:
        return jnp.zeros((*leading, 0), dtype=jnp.uint8)
    raw_bytes = jax.lax.bitcast_convert_type(words_u32, jnp.uint8).reshape(
        (*leading, words_u32.shape[-1] * 4)
    )
    if raw_bytes.shape[-1] == n_bytes:
        return raw_bytes
    return raw_bytes[..., :n_bytes]


def extract_goal_conditions(goal) -> List[str]:
    """Extract atomic conditions from a goal formula object."""
    if goal is None:
        return []

    goal_type = type(goal).__name__
    if goal_type == "Not":
        raise ValueError("Negative goals are not supported in STRIPS mode.")
    if goal_type == "Or":
        parts = []
        if hasattr(goal, "parts"):
            parts = list(goal.parts)
        elif hasattr(goal, "operands"):
            parts = list(goal.operands)
        if not parts:
            # pddl parser may represent empty `()` as `Or()`; treat as empty goal.
            return []
        raise ValueError(
            "Disjunctive goals `(or ...)` are not supported in STRIPS mode."
        )
    if goal_type == "EqualTo":
        raise ValueError("Equality goals are not supported in STRIPS mode.")

    if hasattr(goal, "name"):
        # Handle atomic predicate
        args = " ".join([getattr(arg, "name", str(arg)) for arg in goal.terms])
        return [f"({goal.name} {args})" if args else f"({goal.name})"]

    if hasattr(goal, "parts"):
        conditions: List[str] = []
        for part in goal.parts:
            conditions.extend(extract_goal_conditions(part))
        return conditions

    if hasattr(goal, "operands"):
        conditions = []
        for operand in goal.operands:
            conditions.extend(extract_goal_conditions(operand))
        return conditions

    raise ValueError(f"Unsupported goal node `{goal_type}` in STRIPS mode.")


def build_masks(
    grounded_actions: List[Dict], atom_to_idx: Dict[str, int], num_atoms: int
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build ``uint32`` word-packed masks for preconditions (pos/neg) and effects."""
    num_actions = len(grounded_actions)
    pre_mask = np.zeros((num_actions, num_atoms), dtype=np.bool_)
    pre_neg_mask = np.zeros((num_actions, num_atoms), dtype=np.bool_)
    add_mask = np.zeros((num_actions, num_atoms), dtype=np.bool_)
    del_mask = np.zeros((num_actions, num_atoms), dtype=np.bool_)

    for i, action in enumerate(grounded_actions):
        for precondition in action.get("preconditions", []):
            if precondition in atom_to_idx:
                pre_mask[i, atom_to_idx[precondition]] = True

        for neg_precondition in action.get("preconditions_neg", []):
            if neg_precondition in atom_to_idx:
                pre_neg_mask[i, atom_to_idx[neg_precondition]] = True

        effects = action["effects"]
        for add_effect in effects["add"]:
            if add_effect in atom_to_idx:
                add_mask[i, atom_to_idx[add_effect]] = True
        for del_effect in effects["delete"]:
            if del_effect in atom_to_idx:
                del_mask[i, atom_to_idx[del_effect]] = True

    return (
        pack_bool_to_uint32(pre_mask),
        pack_bool_to_uint32(pre_neg_mask),
        pack_bool_to_uint32(add_mask),
        pack_bool_to_uint32(del_mask),
    )


def build_initial_state(
    problem, atom_to_idx: Dict[str, int], num_atoms: int
) -> jnp.ndarray:
    """Build initial state as boolean array from PDDL problem init facts."""
    init_state = np.zeros(num_atoms, dtype=np.bool_)

    for fact in getattr(problem, "init", []) or []:
        if not hasattr(fact, "name") or not hasattr(fact, "terms"):
            raise ValueError(
                f"Unsupported initial-state element `{type(fact).__name__}` in STRIPS mode."
            )
        args = " ".join([getattr(arg, "name", str(arg)) for arg in fact.terms])
        fact_str = f"({fact.name} {args})" if args else f"({fact.name})"
        if fact_str not in atom_to_idx:
            raise ValueError(
                f"Initial fact `{fact_str}` is not in grounded atom universe."
            )
        init_state[atom_to_idx[fact_str]] = True

    return jnp.asarray(init_state, dtype=jnp.bool_)


def build_goal_mask(
    problem, atom_to_idx: Dict[str, int], num_atoms: int
) -> jnp.ndarray:
    """Build goal mask for conjunctive positive goals."""
    goal_mask = np.zeros(num_atoms, dtype=np.bool_)

    goal_conditions = extract_goal_conditions(getattr(problem, "goal", None))

    for condition in goal_conditions:
        if condition not in atom_to_idx:
            raise ValueError(
                f"Goal atom `{condition}` is not in grounded atom universe."
            )
        goal_mask[atom_to_idx[condition]] = True

    return jnp.asarray(goal_mask, dtype=jnp.bool_)
