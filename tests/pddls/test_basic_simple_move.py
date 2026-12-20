import jax
import jax.numpy as jnp
import pytest


class TestPDDLWrapper:
    """Test suite for PDDL wrapper functionality."""

    @pytest.fixture
    def puzzle(self, pddl_small):
        """Author: tinker495. Why: Reuse session-scoped simple_move PDDL fixture."""
        return pddl_small

    @pytest.fixture
    def rng_key(self):
        """Provide a random key for JAX operations."""
        return jax.random.PRNGKey(42)

    def test_parse_and_ground_counts(self, puzzle):
        """Test that parsing and grounding produces correct counts."""
        # 3 locations => 3 at() atoms + 3*3 connected() atoms = 3 + 9 = 12
        assert puzzle.num_atoms == 12
        # 3x3 possible moves => 9 grounded actions
        assert puzzle.num_actions == 9
        assert puzzle.action_size == 9

    def test_grounded_atoms(self, puzzle):
        """Test that atoms are grounded correctly."""
        assert len(puzzle.grounded_atoms) == 12

        # Check that all expected atoms are present
        expected_atoms = [
            "(at loc1)",
            "(at loc2)",
            "(at loc3)",
            "(connected loc1 loc1)",
            "(connected loc1 loc2)",
            "(connected loc1 loc3)",
            "(connected loc2 loc1)",
            "(connected loc2 loc2)",
            "(connected loc2 loc3)",
            "(connected loc3 loc1)",
            "(connected loc3 loc2)",
            "(connected loc3 loc3)",
        ]

        for expected in expected_atoms:
            assert expected in puzzle.grounded_atoms

    def test_grounded_actions(self, puzzle):
        """Test that actions are grounded correctly."""
        assert len(puzzle.grounded_actions) == 9

        # Check that all expected actions are present
        expected_parameters = [
            ["loc1", "loc1"],
            ["loc1", "loc2"],
            ["loc1", "loc3"],
            ["loc2", "loc1"],
            ["loc2", "loc2"],
            ["loc2", "loc3"],
            ["loc3", "loc1"],
            ["loc3", "loc2"],
            ["loc3", "loc3"],
        ]

        for expected_params in expected_parameters:
            found = False
            for action in puzzle.grounded_actions:
                if action["name"] == "move" and action["parameters"] == expected_params:
                    found = True
                    break
            assert found, f"Action move {expected_params} not found in grounded actions"

    def test_action_preconditions_and_effects(self, puzzle):
        """Test that action preconditions and effects are grounded correctly."""
        # Find move loc1 loc2 action
        move_loc1_loc2 = None
        for action in puzzle.grounded_actions:
            if action["name"] == "move" and action["parameters"] == ["loc1", "loc2"]:
                move_loc1_loc2 = action
                break

        assert move_loc1_loc2 is not None

        # Check preconditions
        preconditions = move_loc1_loc2["preconditions"]
        assert "(at loc1)" in preconditions
        assert "(connected loc1 loc2)" in preconditions
        assert len(preconditions) == 2

        # Check effects (now a dict with 'add' and 'delete' keys)
        effects = move_loc1_loc2["effects"]
        assert "(at loc2)" in effects["add"]
        assert "(at loc1)" in effects["delete"]
        assert len(effects["add"]) == 1
        assert len(effects["delete"]) == 1

    def test_initial_state_and_goal(self, puzzle, rng_key):
        """Test initial state and goal configuration."""
        solve_config, initial_state = puzzle.get_inits(rng_key)

        # Check initial state
        assert initial_state is not None
        assert isinstance(initial_state, puzzle.State)

        # Check solve config
        assert solve_config is not None
        assert isinstance(solve_config, puzzle.SolveConfig)

        # Initial state should not be solved
        assert not bool(puzzle.is_solved(solve_config, initial_state))

        # Check initial state string representation (with header/raw for deterministic text)
        state_str = puzzle.get_string_parser()(initial_state, header=True, raw=True)
        assert "(at loc1)" in state_str
        assert "(connected loc1 loc2)" in state_str
        assert "(connected loc2 loc3)" in state_str

    def test_neighbor_generation(self, puzzle, rng_key):
        """Test neighbor generation and state transitions."""
        solve_config, initial_state = puzzle.get_inits(rng_key)

        # Get neighbors
        neighbors, costs = puzzle.get_neighbours(
            solve_config, initial_state, filled=True
        )

        # Check structure
        assert neighbors is not None
        assert costs is not None
        assert len(costs) == puzzle.action_size

        # Check that some actions are applicable
        applicable = jnp.isfinite(costs)
        assert jnp.any(applicable), "At least some actions should be applicable"

        # Find move loc1->loc2 (should be applicable from init)
        move_idx = None
        for i in range(puzzle.num_actions):
            if puzzle.action_to_string(i, colored=False) == "(move loc1 loc2)":
                move_idx = i
                break

        assert move_idx is not None
        assert jnp.isfinite(costs[move_idx]), "move loc1->loc2 should be applicable"

        # Check that taking the action yields correct result
        next_state = jax.tree_util.tree_map(lambda x: x[move_idx], neighbors)
        next_state_str = puzzle.get_string_parser()(next_state, header=True, raw=True)

        # Should have at loc2 and not at loc1
        assert "(at loc2)" in next_state_str
        # Note: at loc1 might still appear if it's not properly deleted,
        # but the state should be different from initial

    def test_filled_false_contract(self, puzzle, rng_key):
        """Test that filled=False returns all infinite costs."""
        solve_config, initial_state = puzzle.get_inits(rng_key)

        _, costs = puzzle.get_neighbours(solve_config, initial_state, filled=False)

        # Contract: when filled=False, all costs are inf
        assert jnp.all(jnp.isinf(costs))

    def test_jit_compilation(self, puzzle, rng_key):
        """Test that puzzle methods work with JAX JIT compilation."""
        solve_config, initial_state = puzzle.get_inits(rng_key)

        # Test JIT compiled methods
        jitted_get_neighbours = jax.jit(puzzle.get_neighbours)
        neighbors, costs = jitted_get_neighbours(solve_config, initial_state)

        assert neighbors is not None
        assert costs is not None
        assert len(costs) == puzzle.action_size

        # Test JIT compiled is_solved
        jitted_is_solved = jax.jit(puzzle.is_solved)
        is_solved = jitted_is_solved(solve_config, initial_state)

        assert isinstance(is_solved, (bool, jnp.bool_)) or (
            hasattr(is_solved, "dtype") and is_solved.dtype == jnp.bool_
        )

    def test_batched_operations(self, puzzle, rng_key):
        """Test batched operations work correctly."""
        # Create multiple states and configs for batching
        keys = jax.random.split(rng_key, 4)
        solve_configs = jax.vmap(lambda k: puzzle.get_solve_config(k))(keys)
        initial_states = jax.vmap(lambda sc, k: puzzle.get_initial_state(sc, k))(
            solve_configs, keys
        )

        # Test batched is_solved
        solved_mask = puzzle.batched_is_solved(
            solve_configs, initial_states, multi_solve_config=True
        )
        assert solved_mask.shape[0] == 4
        assert isinstance(solved_mask, jnp.ndarray)

        # Test batched neighbors with single solve config
        solve_config = puzzle.get_solve_config(rng_key)
        # Create filleds as a batch of boolean values
        filleds = jnp.array(
            [True, True, True, True]
        )  # All actions available for all states
        batched_neighbors, batched_costs = puzzle.batched_get_neighbours(
            solve_config, initial_states, filleds=filleds, multi_solve_config=False
        )

        assert batched_neighbors is not None
        assert batched_costs is not None
        assert batched_costs.shape[0] == puzzle.action_size  # action size
        assert batched_costs.shape[1] == 4  # batch size

        # Test with different filleds values for each batch element
        mixed_filleds = jnp.array([True, False, True, False])  # Mixed availability
        mixed_neighbors, mixed_costs = puzzle.batched_get_neighbours(
            solve_config,
            initial_states,
            filleds=mixed_filleds,
            multi_solve_config=False,
        )

        # Check that costs are finite for True filleds and infinite for False filleds
        # Note: Even with filled=True, some actions may be inapplicable (inf cost)
        # So we check that at least some actions are applicable when filled=True
        assert jnp.any(
            jnp.isfinite(mixed_costs[:, 0])
        )  # First batch: True -> some finite costs
        assert jnp.all(
            jnp.isinf(mixed_costs[:, 1])
        )  # Second batch: False -> all infinite costs
        assert jnp.any(
            jnp.isfinite(mixed_costs[:, 2])
        )  # Third batch: True -> some finite costs
        assert jnp.all(
            jnp.isinf(mixed_costs[:, 3])
        )  # Fourth batch: False -> all infinite costs

    def test_action_to_string(self, puzzle):
        """Test action string conversion."""
        for i in range(puzzle.action_size):
            action_str = puzzle.action_to_string(i, colored=False)
            assert isinstance(action_str, str)
            assert len(action_str) > 0
            assert action_str.startswith("(move ")
            assert action_str.endswith(")")

    def test_string_parsing(self, puzzle, rng_key):
        """Test string representation of states and solve configs."""
        solve_config, initial_state = puzzle.get_inits(rng_key)

        # Test state string representation
        state_str = puzzle.get_string_parser()(initial_state, header=True, raw=True)
        assert isinstance(state_str, str)
        assert len(state_str) > 0
        assert state_str.startswith("State:")

        # Test solve config string representation
        solve_config_str = str(solve_config)
        assert isinstance(solve_config_str, str)
        assert len(solve_config_str) > 0
        assert "Goal" in solve_config_str

    def test_puzzle_properties(self, puzzle):
        """Test puzzle property flags."""
        # Test boolean properties
        assert isinstance(puzzle.has_target, bool)
        assert isinstance(puzzle.fixed_target, bool)
        assert isinstance(puzzle.is_reversible, bool)

        assert not puzzle.has_target
        assert puzzle.has_goal_data
        assert puzzle.fixed_target

    def test_state_equality(self, puzzle, rng_key):
        """Test state equality comparisons."""
        solve_config, state1 = puzzle.get_inits(rng_key)
        _, state2 = puzzle.get_inits(rng_key)

        # Test equality with same state
        assert state1 == state1, "State should equal itself"

        # Test that different states may or may not be equal (depends on randomness)
        # Just ensure comparison doesn't crash
        equality_result = state1 == state2
        assert isinstance(equality_result, (bool, jnp.bool_)) or (
            hasattr(equality_result, "dtype") and equality_result.dtype == jnp.bool_
        )

    def test_image_parser(self, puzzle, rng_key):
        """Author: tinker495.

        Why: Verifies PDDL get_img_parser() and State.img() render a valid
        3-channel uint8 RGB image without swallowing errors via pytest.skip.
        """
        solve_config, initial_state = puzzle.get_inits(rng_key)

        state_image = initial_state.img(solve_config=solve_config)
        assert state_image is not None
        assert state_image.ndim == 3 and state_image.shape[2] == 3

        raw_image = puzzle.get_img_parser()(initial_state, solve_config=solve_config)
        assert raw_image is not None
        assert raw_image.ndim == 3 and raw_image.shape[2] == 3

        solve_config_image = solve_config.img()
        assert solve_config_image is not None
        assert solve_config_image.ndim == 3 and solve_config_image.shape[2] == 3

    def test_inverse_actions(self, puzzle, rng_key):
        """Test inverse action functionality."""
        # PDDL puzzles are not reversible by default
        assert not puzzle.is_reversible

        # Should raise NotImplementedError for inverse actions
        solve_config, initial_state = puzzle.get_inits(rng_key)

        with pytest.raises(NotImplementedError):
            puzzle.get_inverse_neighbours(solve_config, initial_state, filled=True)

    def test_solution_path(self, puzzle, rng_key):
        """Author: tinker495.

        Why: Verifies simple_move reaches its goal `(at loc3)` via BFS and
        strictly asserts `path_found` rather than allowing unsolved states to pass.
        """
        from collections import deque

        solve_config, initial_state = puzzle.get_inits(rng_key)

        queue = deque([(initial_state, 0)])
        visited = {bytes(initial_state.atoms.tobytes())}
        max_steps = 10
        path_found = False
        goal_state = None

        while queue:
            current_state, depth = queue.popleft()
            if bool(puzzle.is_solved(solve_config, current_state)):
                path_found = True
                goal_state = current_state
                break
            if depth >= max_steps:
                continue

            neighbors, costs = puzzle.get_neighbours(
                solve_config, current_state, filled=True
            )
            for idx in jnp.where(jnp.isfinite(costs))[0].tolist():
                next_state = jax.tree_util.tree_map(lambda x: x[idx], neighbors)
                key_bytes = bytes(next_state.atoms.tobytes())
                if key_bytes not in visited:
                    visited.add(key_bytes)
                    queue.append((next_state, depth + 1))

        assert path_found, "Expected simple_move to reach goal within 10 steps"
        assert goal_state is not None and bool(
            puzzle.is_solved(solve_config, goal_state)
        )
        assert "(at loc3)" in puzzle.state_to_atom_set(goal_state)
