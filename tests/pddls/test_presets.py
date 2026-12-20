# Author: tinker495.
# Why: Reuse session-scoped *-S-01 presets in Tier 1 and mark large *-S-04
# presets slow for post-merge/nightly verification.

import pytest

from puxle.puzzles.adapters.pddl import PDDL


class TestPDDLPresets:
    @pytest.mark.parametrize(
        "domain, problem_basename",
        [
            ("blocksworld", "bw-S-01"),
            ("gripper", "gr-S-01"),
            ("logistics", "lg-S-01"),
            ("rovers", "rv-S-01"),
            ("satellite", "st-S-01"),
            pytest.param("blocksworld", "bw-S-04", marks=pytest.mark.slow),
            pytest.param("gripper", "gr-S-04", marks=pytest.mark.slow),
            pytest.param("logistics", "lg-S-04", marks=pytest.mark.slow),
            pytest.param("rovers", "rv-S-04", marks=pytest.mark.slow),
            pytest.param("satellite", "st-S-04", marks=pytest.mark.slow),
        ],
    )
    def test_from_preset_loads_and_runs(
        self, pddl_s01_presets, domain, problem_basename
    ):
        """Author: tinker495. Why: Verify PDDL presets load and generate neighbours."""
        env = pddl_s01_presets.get((domain, problem_basename)) or PDDL(
            domain, problem_basename
        )
        assert env.num_atoms > 0
        assert env.num_actions > 0

        sc = env.get_solve_config()
        st = env.get_initial_state(sc)
        ns, costs = env.get_neighbours(sc, st, filled=True)

        assert ns is not None and costs is not None
        assert costs.shape[0] == env.action_size
