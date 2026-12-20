# Author: tinker495.
# Why: Independent pure-Python STRIPS reference oracle supporting type
# inheritance, domain constants, zero-arity atoms/actions, and negative
# preconditions so PDDL equivalence tests cross-validate grounding,
# applicability, successor states, and goals against an independent model.

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Set

import pddl
import pddl.logic.base
import pddl.logic.predicates
import pddl.logic.terms


def _format_sexpr(name: str, args: List[str] | tuple[str, ...]) -> str:
    if not args:
        return f"({name})"
    return f"({name} {' '.join(args)})"


def _extract_type_tags(obj) -> list[str]:
    raw = getattr(obj, "type_tags", None)
    if not raw:
        single = getattr(obj, "type_tag", None)
        return [str(single)] if single else ["object"]
    if isinstance(raw, (list, tuple, set, frozenset)):
        tags = sorted(str(t) for t in raw if t)
        return tags or ["object"]
    return [str(raw)]


class ReferenceSTRIPS:
    """Independent reference implementation of STRIPS semantics for cross-validation."""

    def __init__(self, domain_file: str, problem_file: str):
        """Initialize from PDDL domain and problem files."""
        self.domain = pddl.parse_domain(domain_file)
        self.problem = pddl.parse_problem(problem_file)

        # Build transitive type hierarchy (child -> parent) so supertype queries
        # include objects of every subtype.
        self._parent_type: dict[str, str] = {}
        raw_types = getattr(self.domain, "types", None)
        if isinstance(raw_types, dict):
            for sub_t, par_t in raw_types.items():
                if sub_t and par_t and str(sub_t) != str(par_t):
                    self._parent_type[str(sub_t)] = str(par_t)

        # Collect objects from problem.objects AND domain.constants, propagating to supertypes.
        self.objects: dict[str, list[str]] = {}
        seen_per_type: dict[str, set[str]] = {}

        def _register_object(name: str, tags: list[str]) -> None:
            all_types: set[str] = {"object"}
            for tag in tags:
                cur: str | None = tag
                while cur is not None and cur not in all_types:
                    all_types.add(cur)
                    cur = self._parent_type.get(cur)
            for t in all_types:
                bucket = seen_per_type.setdefault(t, set())
                if name not in bucket:
                    bucket.add(name)
                    self.objects.setdefault(t, []).append(name)

        for obj in self.problem.objects:
            _register_object(str(obj.name), _extract_type_tags(obj))

        for const in getattr(self.domain, "constants", None) or ():
            _register_object(str(const.name), _extract_type_tags(const))

        for obj_list in self.objects.values():
            obj_list.sort()

        # Ground all predicates
        self.grounded_atoms: set[str] = set()
        for predicate in self.domain.predicates:
            self._ground_predicate(predicate)

        # Ground all actions
        self.grounded_actions: list[dict] = []
        for action in self.domain.actions:
            self._ground_action(action)

        # Extract goal atoms
        self.goal_atoms: set[str] = set()
        self._extract_goal_atoms(self.problem.goal)

        # Extract initial state atoms
        self.initial_atoms: set[str] = set()
        for atom in self.problem.init:
            if isinstance(atom, pddl.logic.base.Atomic):
                self.initial_atoms.add(self._atom_to_string(atom))

    def _objects_for_tags(self, tags: list[str]) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()
        for tag in tags:
            for obj in self.objects.get(tag, ()):
                if obj not in seen:
                    seen.add(obj)
                    candidates.append(obj)
        return candidates

    def _generate_param_combinations(self, param_tag_lists: list[list[str]]):
        if not param_tag_lists:
            return [()]
        pools = [self._objects_for_tags(tags) for tags in param_tag_lists]
        return list(itertools.product(*pools))

    def _ground_predicate(self, predicate):
        param_tag_lists = [_extract_type_tags(term) for term in predicate.terms]
        for params in self._generate_param_combinations(param_tag_lists):
            self.grounded_atoms.add(_format_sexpr(predicate.name, params))

    def _ground_action(self, action):
        param_tag_lists = [_extract_type_tags(param) for param in action.parameters]
        for params in self._generate_param_combinations(param_tag_lists):
            param_map = {
                param.name: value for param, value in zip(action.parameters, params)
            }

            preconditions: set[str] = set()
            neg_preconditions: set[str] = set()
            if action.precondition:
                if not self._ground_formula(
                    action.precondition, param_map, preconditions, neg_preconditions
                ):
                    continue

            add_effects: set[str] = set()
            delete_effects: set[str] = set()
            if action.effect:
                self._ground_effect(
                    action.effect, param_map, add_effects, delete_effects
                )

            self.grounded_actions.append(
                {
                    "name": action.name,
                    "parameters": list(params),
                    "preconditions": preconditions,
                    "neg_preconditions": neg_preconditions,
                    "add_effects": add_effects,
                    "delete_effects": delete_effects,
                }
            )

    def _ground_formula(
        self,
        formula,
        param_map: dict[str, str],
        pos_set: set[str],
        neg_set: set[str],
    ) -> bool:
        """Ground a conjunctive precondition formula.

        Returns False if an equality/inequality guard statically falsifies this grounding.
        """
        if isinstance(formula, pddl.logic.base.Atomic):
            pos_set.add(self._atom_to_string(formula, param_map))
            return True
        if isinstance(formula, pddl.logic.predicates.EqualTo):
            lhs = param_map.get(formula.left.name, str(formula.left))
            rhs = param_map.get(formula.right.name, str(formula.right))
            return lhs == rhs
        if isinstance(formula, pddl.logic.base.Not):
            arg = formula.argument
            if isinstance(arg, pddl.logic.predicates.EqualTo):
                lhs = param_map.get(arg.left.name, str(arg.left))
                rhs = param_map.get(arg.right.name, str(arg.right))
                return lhs != rhs
            if isinstance(arg, pddl.logic.base.Atomic):
                neg_set.add(self._atom_to_string(arg, param_map))
                return True
        if isinstance(formula, pddl.logic.base.And):
            for operand in formula.operands:
                if not self._ground_formula(operand, param_map, pos_set, neg_set):
                    return False
            return True
        raise ValueError(
            f"Unsupported precondition node in ReferenceSTRIPS: {formula!r}"
        )

    def _ground_effect(self, effect, param_map, add_effects, delete_effects):
        if isinstance(effect, pddl.logic.base.Atomic):
            add_effects.add(self._atom_to_string(effect, param_map))
        elif isinstance(effect, pddl.logic.base.Not):
            if isinstance(effect.argument, pddl.logic.base.Atomic):
                delete_effects.add(self._atom_to_string(effect.argument, param_map))
        elif isinstance(effect, pddl.logic.base.And):
            for arg in effect.operands:
                self._ground_effect(arg, param_map, add_effects, delete_effects)

    def _atom_to_string(self, atom, param_map=None) -> str:
        if param_map:
            args = [param_map.get(arg.name, str(arg)) for arg in atom.terms]
        else:
            args = [str(arg) for arg in atom.terms]
        return _format_sexpr(atom.name, args)

    def _extract_goal_atoms(self, goal):
        if isinstance(goal, pddl.logic.base.Atomic):
            self.goal_atoms.add(self._atom_to_string(goal))
        elif isinstance(goal, pddl.logic.base.And):
            for arg in goal.operands:
                self._extract_goal_atoms(arg)

    def action_key(self, action: Dict) -> tuple[str, tuple[str, ...]]:
        return (str(action["name"]), tuple(str(p) for p in action["parameters"]))

    def action_by_key(self) -> dict[tuple[str, tuple[str, ...]], Dict]:
        return {self.action_key(a): a for a in self.grounded_actions}

    def is_applicable(self, action: Dict, state: Set[str]) -> bool:
        """Check if action is applicable in given state (positive + negative preconditions)."""
        pos_ok = set(action["preconditions"]).issubset(state)
        neg_ok = set(action.get("neg_preconditions", ())).isdisjoint(state)
        return pos_ok and neg_ok

    def apply_action(self, action: Dict, state: Set[str]) -> Set[str]:
        """Apply action to state, returning successor state."""
        if not self.is_applicable(action, state):
            raise ValueError("Action not applicable in state")

        successor = state.copy()
        successor.difference_update(action["delete_effects"])
        successor.update(action["add_effects"])
        return successor

    def is_goal_satisfied(self, state: Set[str]) -> bool:
        """Check if goal is satisfied in given state."""
        return self.goal_atoms.issubset(state)

    def get_applicable_actions(self, state: Set[str]) -> List[Dict]:
        """Get all applicable actions in given state."""
        return [
            action
            for action in self.grounded_actions
            if self.is_applicable(action, state)
        ]

    def bfs_search(self, max_depth: int = 6) -> Optional[List[Dict]]:
        """Breadth-first search for a plan."""
        if self.is_goal_satisfied(self.initial_atoms):
            return []

        queue = [(self.initial_atoms, [])]
        visited = {frozenset(self.initial_atoms)}

        for _ in range(max_depth):
            next_queue = []
            for state, plan in queue:
                for action in self.get_applicable_actions(state):
                    successor = self.apply_action(action, state)
                    successor_frozen = frozenset(successor)
                    if successor_frozen not in visited:
                        visited.add(successor_frozen)
                        new_plan = plan + [action]
                        if self.is_goal_satisfied(successor):
                            return new_plan
                        next_queue.append((successor, new_plan))
            queue = next_queue
            if not queue:
                break

        return None
