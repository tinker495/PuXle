import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
import pddl
from pddl.core import Domain, Problem
from xtructure import RaggedArray, Xtructurable

from puxle.core.puzzle_base import Puzzle, PuzzleMetadata

from .formatting import (
    action_to_string as fmt_action_to_string,
)
from .formatting import (
    build_label_color_maps,
    build_solve_config_string_parser,
    build_state_string_parser,
)
from .grounding import ground_actions, ground_predicates
from .masks import (
    build_goal_mask,
    build_initial_state,
    build_masks,
    num_packed_bytes,
    num_packed_words,
    packed_bytes_to_uint32,
    uint32_to_packed_bytes,
)
from .state_defs import (
    build_goal_spec_class,
    build_instance_context_class,
    build_state_class,
)
from .type_system import collect_type_hierarchy, extract_objects_by_type


class PDDL(Puzzle):
    """PuXle wrapper that turns a PDDL domain + problem into a :class:`Puzzle`.

    Supports the **STRIPS** subset of PDDL:

    * Positive *and* negative preconditions (conjunctive).
    * Add / delete effects (no conditional or quantified effects).
    * Conjunctive positive goals.
    * Typed objects with type-hierarchy resolution.

    The state is a packed boolean vector over **grounded atoms**
    (1 bit per atom via xtructure bitpacking).  The solve-config
    stores a goal mask rather than a full target state, enabling
    partial-goal problems.

    The class delegates heavy lifting to helper modules:

    * :mod:`~puxle.puzzles.adapters.pddl.type_system` — type hierarchy extraction.
    * :mod:`~puxle.puzzles.adapters.pddl.grounding` — predicate and action grounding.
    * :mod:`~puxle.puzzles.adapters.pddl.masks` — JAX mask construction.
    * :mod:`~puxle.puzzles.adapters.pddl.formatting` — pretty-printing utilities.
    * :mod:`~puxle.puzzles.adapters.pddl.state_defs` — dynamic state/solve-config classes.

    Args:
        domain: Path to a PDDL domain file **or** a ``pddl.core.Domain``
            object.
        problem: Path to a PDDL problem file **or** a ``pddl.core.Problem``
            object.
    """

    def export_metadata(self) -> PuzzleMetadata:
        goal_mask_payload = json.dumps(
            np.asarray(self.goal_mask, dtype=np.bool_).tolist(),
            separators=(",", ":"),
        ).encode("utf-8")
        actions_payload = json.dumps(
            [
                {
                    "name": action["name"],
                    "parameters": list(action["parameters"]),
                    "preconditions": sorted(set(action["preconditions"])),
                    "preconditions_neg": sorted(set(action["preconditions_neg"])),
                    "add": sorted(set(action["effects"]["add"])),
                    "delete": sorted(set(action["effects"]["delete"])),
                }
                for action in self.grounded_actions
            ],
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return PuzzleMetadata(
            "PDDL",
            self.action_size,
            {
                "domain": self.domain.name,
                "problem": self.problem.name,
                "num_atoms": self.num_atoms,
                "grounded_atoms": self.grounded_atoms,
                "goal_mask_sha256": hashlib.sha256(goal_mask_payload).hexdigest(),
                "grounded_actions_sha256": hashlib.sha256(actions_payload).hexdigest(),
            },
        )

    def __init__(
        self,
        domain: Union[str, Path, Domain],
        problem: Union[str, Path, Problem],
        **kwargs,
    ):
        """Initialize PDDL puzzle from preset names, file paths, or parsed objects.

        Args:
            domain: Bundled preset domain name (e.g. ``"blocksworld"``), path to
                a PDDL domain file, or a ``pddl.core.Domain`` object.
            problem: Bundled preset problem name (e.g. ``"bw-S-01"``), path to
                a PDDL problem file, or a ``pddl.core.Problem`` object.
        """
        preset_dir: Path | None = None
        if isinstance(domain, (str, Path)):
            domain_path = Path(domain)
            if (
                not domain_path.is_file()
                and domain_path.name == str(domain)
                and not str(domain).endswith(".pddl")
            ):
                candidate_dir = self._bundled_pddls_dir() / str(domain)
                if (candidate_dir / "domain.pddl").is_file():
                    preset_dir = candidate_dir
                    domain_path = candidate_dir / "domain.pddl"
            self.domain_file = str(domain_path)
            try:
                self.domain = pddl.parse_domain(self.domain_file)
            except Exception as e:
                raise ValueError(f"Failed to parse PDDL domain file: {e}") from e
        else:
            self.domain_file = None
            self.domain = domain

        if isinstance(problem, (str, Path)):
            problem_path = Path(problem)
            if preset_dir is not None and not problem_path.is_file():
                problem_name = (
                    str(problem)
                    if str(problem).endswith(".pddl")
                    else f"{problem}.pddl"
                )
                problem_path = preset_dir / "problems" / problem_name
            self.problem_file = str(problem_path)
            try:
                self.problem = pddl.parse_problem(self.problem_file)
            except Exception as e:
                raise ValueError(f"Failed to parse PDDL problem file: {e}") from e
        else:
            self.problem_file = None
            self.problem = problem

        super().__init__(**kwargs)

    @staticmethod
    def _bundled_pddls_dir() -> Path:
        return Path(__file__).resolve().parents[3] / "data" / "pddls"

    @classmethod
    def list_sources(cls) -> dict[str, list[str]]:
        """List bundled PDDL domains and their problem names."""
        root = cls._bundled_pddls_dir()
        if not root.is_dir():
            return {}
        sources: dict[str, list[str]] = {}
        for domain_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if not (domain_dir / "domain.pddl").is_file():
                continue
            problems_dir = domain_dir / "problems"
            problems = (
                sorted(p.stem for p in problems_dir.glob("*.pddl"))
                if problems_dir.is_dir()
                else []
            )
            sources[domain_dir.name] = problems
        return sources

    def data_init(self) -> None:
        """Initialize PDDL data: ground atoms and actions, build masks."""
        type_hierarchy = collect_type_hierarchy(self.domain)
        objects_by_type = extract_objects_by_type(
            self.problem, type_hierarchy, domain=self.domain
        )

        self.grounded_atoms, atom_to_idx = ground_predicates(
            self.domain.predicates, objects_by_type, type_hierarchy
        )
        self.num_atoms = len(self.grounded_atoms)
        self.num_packed_bytes = num_packed_bytes(self.num_atoms)
        self.num_packed_words = num_packed_words(self.num_atoms)

        self.grounded_actions, _ = ground_actions(
            self.domain.actions, objects_by_type, type_hierarchy
        )
        self.num_actions = len(self.grounded_actions)
        self.action_size = self.num_actions

        self.pre_mask, self.pre_neg_mask, self.add_mask, self.del_mask = build_masks(
            self.grounded_actions, atom_to_idx, self.num_atoms
        )
        self.init_state = build_initial_state(self.problem, atom_to_idx, self.num_atoms)
        self.goal_mask = build_goal_mask(self.problem, atom_to_idx, self.num_atoms)

        _, self._label_text_color_map = build_label_color_maps(self.domain)

    def define_state_class(self) -> type[Xtructurable]:
        """Define state class with packed atoms."""
        return build_state_class(self, self.num_atoms, self.init_state)

    def define_instance_context_class(self) -> type[Xtructurable]:
        """Define grounded action masks used by transitions."""
        return build_instance_context_class(self)

    def define_goal_spec_class(self) -> type[Xtructurable]:
        """Define the conjunctive goal mask."""
        return build_goal_spec_class(self)

    def get_initial_state(
        self, solve_config: Puzzle.SolveConfig, key=None, data=None
    ) -> "PDDL.State":
        """Return initial state."""
        return self.State.from_unpacked(atoms=self.init_state)

    def get_solve_config(self, key=None, data=None) -> Puzzle.SolveConfig:
        """Return solve config with goal mask."""
        return self.SolveConfig(
            InstanceContext=self.InstanceContext(
                pre_mask=self.pre_mask,
                pre_neg_mask=self.pre_neg_mask,
                add_mask=self.add_mask,
                del_mask=self.del_mask,
            ),
            GoalSpec=self.GoalSpec.from_unpacked(GoalMask=self.goal_mask),
        )

    def get_actions(
        self,
        solve_config: Any,
        state: Any,
        action: int | jax.Array,
        filled: bool | jax.Array = True,
    ) -> tuple[Any, jax.Array]:
        """Single-action STRIPS transition: uint32 preconditions, byte-aligned effects."""
        s_words = packed_bytes_to_uint32(state.atoms, self.num_packed_words)
        context = solve_config.InstanceContext
        pre = context.pre_mask[action]
        pre_neg = context.pre_neg_mask[action]
        # Bitcast only the small per-action effect masks instead of the (A, B, W)
        # output tensor so XLA fuses the state update directly into the output buffer.
        add_bytes = uint32_to_packed_bytes(
            context.add_mask[action], self.num_packed_bytes
        )
        del_bytes = uint32_to_packed_bytes(
            context.del_mask[action], self.num_packed_bytes
        )

        applicable = (
            jnp.asarray(filled, dtype=jnp.bool_)
            & jnp.all((s_words & pre) == pre)
            & jnp.all((s_words & pre_neg) == 0)
        )
        next_atoms = jnp.where(
            applicable, (state.atoms & ~del_bytes) | add_bytes, state.atoms
        )
        cost = jnp.where(applicable, jnp.float32(1.0), jnp.float32(jnp.inf))
        return state.replace(atoms=next_atoms), cost

    @property
    def supports_sparse_neighbours(self) -> bool:
        """PDDL expands only applicable actions via the 3-stage ragged kernel."""
        return True

    def _batched_get_neighbours_ragged(
        self,
        solve_configs: Any,
        states: Any,
        filleds: bool | jax.Array,
        *,
        max_nnz: int,
        multi_solve_config: bool = False,
    ) -> tuple[RaggedArray, jax.Array]:
        """3-stage sparse PDDL expansion: bitpacked applicability -> O(BA) pack -> effects."""
        batch_size = states.atoms.shape[0]
        filled_mask = jnp.broadcast_to(
            jnp.asarray(filleds, dtype=jnp.bool_), (batch_size,)
        )
        s_words = packed_bytes_to_uint32(states.atoms, self.num_packed_words)
        context = solve_configs.InstanceContext

        # Stage 1: compute bool[B, A] applicability from uint32 preconditions only
        # (never materializes a dense (B, A) child-state tensor).
        if multi_solve_config:
            pre = context.pre_mask
            pre_neg = context.pre_neg_mask
        else:
            pre = context.pre_mask[None, :, :]
            pre_neg = context.pre_neg_mask[None, :, :]

        applicable = (
            filled_mask[:, None]
            & jnp.all((s_words[:, None, :] & pre) == pre, axis=-1)
            & jnp.all((s_words[:, None, :] & pre_neg) == 0, axis=-1)
        )

        # Bitcast only the small static action effect masks (A, W) -> (A, bytes).
        add_bytes = uint32_to_packed_bytes(context.add_mask, self.num_packed_bytes)
        del_bytes = uint32_to_packed_bytes(context.del_mask, self.num_packed_bytes)
        sparse_cls = self.SparseNeighbour

        # Stage 2 & 3: O(B*A) linear coordinate compaction (zero sort) followed by
        # bitwise effect transitions on only the `max_nnz` packed entries.
        def _apply_packed(
            parent_idx: jax.Array, action_idx: jax.Array, active: jax.Array
        ) -> Xtructurable:
            parent_atoms = states.atoms[parent_idx]
            if multi_solve_config:
                add_sel = add_bytes[parent_idx, action_idx]
                del_sel = del_bytes[parent_idx, action_idx]
            else:
                add_sel = add_bytes[action_idx]
                del_sel = del_bytes[action_idx]
            child_atoms = (parent_atoms & ~del_sel) | add_sel
            costs = jnp.where(active, jnp.float32(1.0), jnp.float32(jnp.inf))
            return sparse_cls(
                state=self.State(atoms=child_atoms),
                parent_idx=parent_idx,
                action=action_idx,
                cost=costs,
            )

        return RaggedArray.from_2d_mask_with(applicable, _apply_packed, max_nnz=max_nnz)

    def is_solved(self, solve_config: Any, state: Any) -> jax.Array:
        """Check if state satisfies conjunctive goal bits directly on packed bytes."""
        goal_mask = solve_config.GoalSpec.GoalMask
        return jnp.all((state.atoms & goal_mask) == goal_mask)

    def get_string_parser(self) -> Callable:
        """Return string parser for states. If a solve_config is provided, annotate goal atoms."""

        return build_state_string_parser(self)

    def get_img_parser(self) -> Callable:
        """Return image parser for states. If a solve_config is provided, annotate goal atoms."""
        num_atoms = self.num_atoms
        grid_size = max(1, math.ceil(math.sqrt(num_atoms)))

        def img_parser(
            state: "PDDL.State",
            solve_config: Optional["PDDL.SolveConfig"] = None,
            **kwargs,
        ) -> np.ndarray:
            atoms = np.asarray(jax.device_get(state).unpacked_atoms, dtype=bool)
            goal_mask = (
                np.asarray(
                    jax.device_get(solve_config).GoalSpec.GoalMask_unpacked, dtype=bool
                )
                if solve_config is not None
                else None
            )
            img = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
            for i in range(num_atoms):
                row, col = divmod(i, grid_size)
                if goal_mask is not None and goal_mask[i]:
                    img[row, col] = (0, 0, 255) if atoms[i] else (255, 255, 0)
                else:
                    img[row, col] = (0, 255, 0) if atoms[i] else (255, 0, 0)
            return img

        return img_parser

    def action_to_string(self, action: int, colored: bool = True) -> str:
        """Return string representation of action (delegated)."""
        return fmt_action_to_string(
            self.grounded_actions,
            action,
            self._label_text_color_map,
            colored,
        )

    @property
    def fixed_target(self) -> bool:
        """Override to handle goal mask instead of target state."""
        return True

    def get_solve_config_string_parser(self) -> Callable:
        """Return string parser for solve config with goal mask."""

        return build_solve_config_string_parser(self)

    def get_solve_config_img_parser(self) -> Callable:
        """Return image parser for solve config with goal mask."""
        num_atoms = self.num_atoms
        grid_size = max(1, math.ceil(math.sqrt(num_atoms)))

        def img_parser(solve_config: "PDDL.SolveConfig", **kwargs) -> np.ndarray:
            goal_mask = np.asarray(
                jax.device_get(solve_config).GoalSpec.GoalMask_unpacked, dtype=bool
            )
            img = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
            for i in range(num_atoms):
                row, col = divmod(i, grid_size)
                img[row, col] = (0, 0, 255) if goal_mask[i] else (128, 128, 128)
            return img

        return img_parser

    def state_to_atom_set(self, state: "PDDL.State") -> set[str]:
        """Convert state to set of true atom strings for testing."""
        s = state.unpacked_atoms
        return {self.grounded_atoms[i] for i in range(self.num_atoms) if bool(s[i])}

    def static_predicate_profile(
        self, state: "PDDL.State", pred_name: str
    ) -> list[bool]:
        """Get truth values of all grounded atoms for a predicate in given state."""
        s = state.unpacked_atoms
        vals = []
        for i, atom in enumerate(self.grounded_atoms):
            # parse predicate name from "(pred arg1 arg2 ...)"
            p = atom[1:].split(" ")[0]
            if p == pred_name:
                vals.append(bool(s[i]))
        return vals
