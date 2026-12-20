# Author: tinker495.
# Why: Share session-scoped PDDL puzzle instances across tests/pddls/ so each
# DATA_SPECS domain and S-01 preset is grounded and JIT-compiled once per session.

from __future__ import annotations

import jax
import pytest

from puxle.puzzles.adapters.pddl import PDDL
from tests.pddls.data_specs import DATA_SPECS
from tests.pddls.reference_strips import ReferenceSTRIPS


@pytest.fixture(scope="module")
def puzzle(pddl_small):
    """Return the shared simple_move PDDL puzzle instance."""
    return pddl_small


@pytest.fixture
def rng_key():
    """Provide a random key for JAX operations."""
    return jax.random.PRNGKey(42)


@pytest.fixture(scope="session")
def pddl_spec_pairs(pddl_small):
    """Cache (PDDL, ReferenceSTRIPS) once per spec across all PDDL test modules."""
    pairs = {}
    for spec in DATA_SPECS:
        env = (
            pddl_small
            if spec.name == "simple-move-3"
            else PDDL(spec.domain, spec.problem)
        )
        pairs[spec.name] = (env, ReferenceSTRIPS(spec.domain, spec.problem))
    return pairs


@pytest.fixture(scope="session")
def pddl_s01_presets(pddl_blocksworld_s01):
    """Cache lightweight *-S-01 preset PDDL instances once per session."""
    return {
        ("blocksworld", "bw-S-01"): pddl_blocksworld_s01,
        **{
            (domain, problem): PDDL(domain, problem)
            for domain, problem in (
                ("gripper", "gr-S-01"),
                ("logistics", "lg-S-01"),
                ("rovers", "rv-S-01"),
                ("satellite", "st-S-01"),
            )
        },
    }
