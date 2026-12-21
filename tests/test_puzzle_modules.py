"""Direct test coverage for puzzle modules: Maze, PancakeSorting, Room, and Sokoban.

This test suite provides focused, direct testing of puzzle-specific features and APIs
that complement the comprehensive generic tests in test_all_puzzles.py.
"""

import jax
import jax.numpy as jnp
import pytest

from puxle.puzzles.adapters.pddl.type_system import (
    collect_type_hierarchy,
    extract_objects_by_type,
    select_most_specific_types,
)
from puxle.puzzles.dotknot import DotKnot
from puxle.puzzles.hanoi import TowerOfHanoi
from puxle.puzzles.lightsout import LightsOut
from puxle.puzzles.maze import Maze
from puxle.puzzles.pancake import PancakeSorting
from puxle.puzzles.room import Room
from puxle.puzzles.slidepuzzle import SlidePuzzle
from puxle.puzzles.sokoban import Sokoban
from puxle.puzzles.topspin import TopSpin
from puxle.puzzles.tsp import TSP


@pytest.fixture
def rng_key():
    """Provide a reproducible random key for JAX operations."""
    return jax.random.PRNGKey(42)


class TestMaze:
    """Test suite for Maze puzzle."""

    def test_instantiation(self):
        """Test Maze can be instantiated with default and custom sizes."""
        maze = Maze()
        assert maze.action_size == 4  # L, R, U, D
        assert maze.size == 23  # Default size

        maze_custom = Maze(size=15)
        assert maze_custom.size == 15
        assert maze_custom.action_size == 4

    def test_state_generation(self, maze_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify solve config and state generation."""
        maze = maze_small
        sc, state = small_all_puzzle_batches["Maze"][0]

        # Verify state has position attribute
        assert hasattr(state, "pos")
        assert state.pos.shape == (2,)
        assert jnp.all(state.pos >= 0)
        assert jnp.all(state.pos < maze.size)

        assert sc.GoalSpec is not None
        assert sc.InstanceContext.Maze_unpacked.shape == (maze.size * maze.size,)

    def test_action_strings(self, maze_small):
        """Test action_to_string returns valid directional strings."""
        maze = maze_small
        expected = ["←", "→", "↑", "↓"]
        for i in range(maze.action_size):
            s = maze.action_to_string(i)
            assert isinstance(s, str)
            assert s in expected

    def test_is_solved(self, maze_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify is_solved logic for Maze."""
        maze = maze_small
        sc, state = small_all_puzzle_batches["Maze"][0]

        result = maze.is_solved(sc, state)
        assert isinstance(result, (bool, jnp.bool_)) or (
            hasattr(result, "dtype") and result.dtype == jnp.bool_
        )
        assert maze.is_solved(sc, sc.GoalSpec)

    def test_valid_moves(self, maze_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify get_actions respects maze walls."""
        maze = maze_small
        sc, state = small_all_puzzle_batches["Maze"][0]

        for action in range(maze.action_size):
            _, cost = maze.get_actions(
                sc, state, jnp.asarray(action, dtype=jnp.int32), filled=True
            )
            assert jnp.isfinite(cost) or jnp.isinf(cost)
            if jnp.isfinite(cost):
                assert cost == 1.0

    def test_inverse_action_map(self, maze_small):
        """Test that Maze has correct inverse action mapping."""
        inv_map = maze_small.inverse_action_map
        assert inv_map is not None
        assert len(inv_map) == 4
        assert inv_map[0] == 1 and inv_map[1] == 0
        assert inv_map[2] == 3 and inv_map[3] == 2

    def test_maze_generation(self, maze_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify DFS maze generation produces valid mazes."""
        maze = maze_small
        sc, _ = small_all_puzzle_batches["Maze"][0]
        maze_grid = sc.InstanceContext.Maze_unpacked.reshape((maze.size, maze.size))
        assert jnp.any(maze_grid)
        assert jnp.any(~maze_grid)


class TestPancakeSorting:
    """Test suite for PancakeSorting puzzle."""

    def test_instantiation(self):
        """Test PancakeSorting can be instantiated with default and custom sizes."""
        pancake = PancakeSorting()
        assert pancake.size == 35  # Default size
        assert pancake.action_size == 34  # size - 1

        pancake_custom = PancakeSorting(size=10)
        assert pancake_custom.size == 10
        assert pancake_custom.action_size == 9

    def test_state_generation(self, pancake_small, rng_key):
        """Test solve config and state generation."""
        pancake = pancake_small
        sc = pancake.get_solve_config(key=rng_key)
        state = pancake.get_initial_state(sc, key=rng_key)

        assert hasattr(state, "stack")
        assert state.stack.shape == (pancake.size,)
        sorted_stack = jnp.sort(state.stack)
        expected = jnp.arange(1, pancake.size + 1, dtype=jnp.uint8)
        assert jnp.array_equal(sorted_stack, expected)

    def test_target_state(self, pancake_small, rng_key):
        """Test that target state is sorted ascending."""
        pancake = pancake_small
        sc = pancake.get_solve_config(key=rng_key)
        expected = jnp.arange(1, pancake.size + 1, dtype=jnp.uint8)
        assert jnp.array_equal(sc.GoalSpec.stack, expected)

    def test_action_strings(self, pancake_small):
        """Test action_to_string returns valid flip descriptions."""
        pancake = pancake_small
        for i in range(pancake.action_size):
            s = pancake.action_to_string(i)
            assert isinstance(s, str) and len(s) > 0 and "Flip" in s

    def test_is_solved(self, pancake_small, rng_key):
        """Test is_solved logic for PancakeSorting."""
        pancake = pancake_small
        sc = pancake.get_solve_config(key=rng_key)
        assert pancake.is_solved(sc, sc.GoalSpec)
        state = pancake.get_initial_state(sc, key=rng_key)
        result = pancake.is_solved(sc, state)
        assert isinstance(result, (bool, jnp.bool_)) or (
            hasattr(result, "dtype") and result.dtype == jnp.bool_
        )

    def test_flip_action(self, pancake_small, rng_key):
        """Test that flip actions correctly reverse stack prefixes."""
        pancake = pancake_small
        sc = pancake.get_solve_config(key=rng_key)
        initial_stack = jnp.array([6, 5, 4, 3, 2, 1], dtype=jnp.uint8)
        state = pancake.State(stack=initial_stack)
        next_state, cost = pancake.get_actions(sc, state, jnp.asarray(2), filled=True)
        assert cost == 1.0
        expected = jnp.array([3, 4, 5, 6, 2, 1], dtype=jnp.uint8)
        assert jnp.array_equal(next_state.stack, expected)

    def test_inverse_action_map(self, pancake_small):
        """Test that each flip is its own inverse."""
        pancake = pancake_small
        inv_map = pancake.inverse_action_map
        assert inv_map is not None
        assert len(inv_map) == pancake.action_size
        assert jnp.array_equal(inv_map, jnp.arange(pancake.action_size))


class TestRoom:
    """Test suite for Room puzzle (Maze variant with 3x3 rooms)."""

    def test_instantiation(self):
        """Test Room can be instantiated and adjusts size correctly."""
        room = Room()
        assert room.action_size == 4  # Same as Maze

        # Default size should be valid (3*N+2 formula)
        assert (room.size - 2) % 3 == 0
        assert room.room_dim == (room.size - 2) // 3

    def test_size_adjustment(self):
        """Test that invalid sizes are adjusted to nearest valid size."""
        # Valid size: 11 = 3*3+2 -> room_dim=3
        room_valid = Room(size=11)
        assert room_valid.size == 11
        assert room_valid.room_dim == 3

        # Invalid size: 12 -> should adjust to 11 or 14
        room_invalid = Room(size=12)
        assert (room_invalid.size - 2) % 3 == 0

    def test_state_generation(self, room_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify solve config and state generation for Room."""
        room = room_small
        sc, state = small_all_puzzle_batches["Room"][0]

        assert hasattr(state, "pos")
        assert state.pos.shape == (2,)
        assert jnp.all(state.pos >= 0)
        assert jnp.all(state.pos < room.size)

    def test_action_strings(self, room_small):
        """Test action_to_string returns valid directional strings."""
        room = room_small
        expected = ["←", "→", "↑", "↓"]
        for i in range(room.action_size):
            s = room.action_to_string(i)
            assert isinstance(s, str) and s in expected

    def test_is_solved(self, room_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify is_solved logic for Room."""
        room = room_small
        sc, _ = small_all_puzzle_batches["Room"][0]
        assert room.is_solved(sc, sc.GoalSpec)

    def test_room_structure(self, room_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify generated map has proper 3x3 room structure."""
        room = room_small
        sc, _ = small_all_puzzle_batches["Room"][0]
        maze_grid = sc.InstanceContext.Maze_unpacked.reshape((room.size, room.size))
        room_dim = room.room_dim
        for r_idx in range(3):
            for c_idx in range(3):
                room_r_start = (room_dim + 1) * r_idx
                room_c_start = (room_dim + 1) * c_idx
                room_interior = maze_grid[
                    room_r_start : room_r_start + room_dim,
                    room_c_start : room_c_start + room_dim,
                ]
                assert jnp.all(~room_interior)

    def test_inverse_action_map(self, room_small):
        """Test that Room inherits Maze's inverse action mapping."""
        inv_map = room_small.inverse_action_map
        assert inv_map is not None
        assert len(inv_map) == 4
        assert inv_map[0] == 1 and inv_map[1] == 0
        assert inv_map[2] == 3 and inv_map[3] == 2


class TestSokoban:
    """Test suite for Sokoban puzzle."""

    def test_instantiation(self, sokoban_small):
        """Test Sokoban can be instantiated with correct size."""
        assert sokoban_small.size == 10
        assert sokoban_small.action_size == 4

    def test_size_constraint(self):
        """Test that non-10 sizes raise assertion error."""
        with pytest.raises(AssertionError):
            Sokoban(size=8)

    def test_state_generation(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify solve config and state generation for Sokoban."""
        sokoban = sokoban_small
        _, state = small_all_puzzle_batches["Sokoban"][0]

        assert hasattr(state, "board_unpacked")
        board = state.board_unpacked
        assert board.shape == (sokoban.size * sokoban.size,)
        assert jnp.any(board == Sokoban.Object.PLAYER.value)
        assert jnp.any(board == Sokoban.Object.BOX.value)
        assert jnp.any(board == Sokoban.Object.WALL.value)

    def test_action_strings(self, sokoban_small):
        """Test action_to_string returns valid directional strings."""
        expected = ["←", "→", "↑", "↓"]
        for i in range(sokoban_small.action_size):
            s = sokoban_small.action_to_string(i)
            assert isinstance(s, str) and s in expected

    def test_is_solved_all_boxes(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify is_solved with ALL_BOXES_ON_TARGET."""
        sokoban = sokoban_small
        sc, state = small_all_puzzle_batches["Sokoban"][0]
        result = sokoban.is_solved(sc, state)
        assert isinstance(result, (bool, jnp.bool_)) or (
            hasattr(result, "dtype") and result.dtype == jnp.bool_
        )

    def test_is_solved_all_boxes_and_player(self, rng_key):
        """Test is_solved with ALL_BOXES_ON_TARGET_AND_PLAYER_ON_TARGET condition."""
        sokoban = Sokoban(
            solve_condition=Sokoban.SolveCondition.ALL_BOXES_ON_TARGET_AND_PLAYER_ON_TARGET
        )
        sc = sokoban.get_solve_config(key=rng_key)
        assert sokoban.is_solved(sc, sc.GoalSpec)

    def test_not_reversible(self, sokoban_small):
        """Test that Sokoban is not marked as reversible."""
        assert sokoban_small.is_reversible is False

    def test_custom_inverse_neighbours(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify Sokoban custom get_inverse_neighbours."""
        sokoban = sokoban_small
        sc, state = small_all_puzzle_batches["Sokoban"][0]
        _, inv_costs = sokoban.get_inverse_neighbours(sc, state, filled=True)
        assert inv_costs.shape == (sokoban.action_size,)

    def test_player_position_detection(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify _get_player_position locates the player."""
        sokoban = sokoban_small
        _, state = small_all_puzzle_batches["Sokoban"][0]
        x, y = sokoban._get_player_position(state)
        board = state.board_unpacked.reshape((sokoban.size, sokoban.size))
        assert board[x, y] == Sokoban.Object.PLAYER.value

    def test_valid_moves(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify get_actions returns finite or inf costs."""
        sokoban = sokoban_small
        sc, state = small_all_puzzle_batches["Sokoban"][0]
        for action in range(sokoban.action_size):
            _, cost = sokoban.get_actions(
                sc, state, jnp.asarray(action, dtype=jnp.int32), filled=True
            )
            assert jnp.isfinite(cost) or jnp.isinf(cost)

    def test_filled_parameter(self, sokoban_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify filled=False blocks all moves."""
        sokoban = sokoban_small
        sc, state = small_all_puzzle_batches["Sokoban"][0]
        for action in range(sokoban.action_size):
            _, cost = sokoban.get_actions(
                sc, state, jnp.asarray(action, dtype=jnp.int32), filled=False
            )
            assert jnp.isinf(cost)


class TestPuzzleIntegration:
    """Integration tests across multiple puzzles."""

    def test_all_have_action_size(
        self, maze_small, pancake_small, room_small, sokoban_small
    ):
        """Test that all puzzle modules have positive action_size."""
        for puzzle in (maze_small, pancake_small, room_small, sokoban_small):
            assert hasattr(puzzle, "action_size") and puzzle.action_size > 0

    def test_all_generate_valid_states(self, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify Maze, Pancake, Room, Sokoban produce valid inits."""
        for name in ("Maze", "PancakeSorting", "Room", "Sokoban"):
            sc, state = small_all_puzzle_batches[name][0]
            assert sc is not None and state is not None

    def test_all_have_string_representations(self, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify string representations across module puzzles."""
        for name in ("Maze", "PancakeSorting", "Room", "Sokoban"):
            _, state = small_all_puzzle_batches[name][0]
            state_str = str(state)
            assert isinstance(state_str, str) and len(state_str) > 0

    def test_all_support_is_solved(self, small_all_puzzles, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify is_solved across module puzzles."""
        for name in ("Maze", "PancakeSorting", "Room", "Sokoban"):
            puzzle = small_all_puzzles[name]
            sc, state = small_all_puzzle_batches[name][0]
            result = puzzle.is_solved(sc, state)
            assert isinstance(result, (bool, jnp.bool_)) or (
                hasattr(result, "dtype") and result.dtype == jnp.bool_
            )


class TestDotKnot:
    """Test suite for DotKnot puzzle."""

    def test_instantiation(self):
        """Test DotKnot can be instantiated with default and custom sizes."""
        dotknot = DotKnot()
        assert dotknot.action_size == 4  # 4 directional moves
        assert dotknot.size == 10  # Default size
        assert dotknot.color_num == 4  # Default color count

        dotknot_custom = DotKnot(size=8, color_num=3)
        assert dotknot_custom.size == 8
        assert dotknot_custom.color_num == 3
        assert dotknot_custom.action_size == 4

    def test_state_generation(self, dotknot_small, rng_key):
        """Test solve config and state generation."""
        dotknot = dotknot_small
        sc = dotknot.get_solve_config(key=rng_key)
        state = dotknot.get_initial_state(sc, key=rng_key)

        assert hasattr(state, "board_unpacked")
        assert state.board_unpacked.shape == (dotknot.size * dotknot.size,)
        unpacked = state.board_unpacked
        assert jnp.any(unpacked > 0)
        assert jnp.any(unpacked <= 2 * dotknot.color_num)

    def test_action_strings(self, dotknot_small):
        """Test action_to_string returns valid directional strings."""
        expected = ["←", "→", "↑", "↓"]
        for i in range(dotknot_small.action_size):
            s = dotknot_small.action_to_string(i)
            assert isinstance(s, str) and s in expected

    def test_is_solved(self, dotknot_small, rng_key):
        """Test is_solved logic for DotKnot."""
        dotknot = dotknot_small
        sc = dotknot.get_solve_config(key=rng_key)
        state = dotknot.get_initial_state(sc, key=rng_key)
        result = dotknot.is_solved(sc, state)
        assert isinstance(result, (bool, jnp.bool_)) or (
            hasattr(result, "dtype") and result.dtype == jnp.bool_
        )

    def test_valid_moves(self, dotknot_small, rng_key):
        """Test that get_actions returns valid moves."""
        dotknot = dotknot_small
        sc = dotknot.get_solve_config(key=rng_key)
        state = dotknot.get_initial_state(sc, key=rng_key)
        for action in range(dotknot.action_size):
            _, cost = dotknot.get_actions(sc, state, jnp.asarray(action), filled=True)
            assert jnp.isfinite(cost) or jnp.isinf(cost)

    def test_get_string_parser(self, dotknot_small, rng_key):
        """Test that get_string_parser returns a callable."""
        dotknot = dotknot_small
        parser = dotknot.get_string_parser()
        assert callable(parser)
        sc = dotknot.get_solve_config(key=rng_key)
        state = dotknot.get_initial_state(sc, key=rng_key)
        assert isinstance(parser(state), str)


class TestTowerOfHanoi:
    """Test suite for Tower of Hanoi puzzle."""

    def test_instantiation(self):
        """Test Hanoi can be instantiated with default and custom sizes."""
        hanoi = TowerOfHanoi()
        assert hanoi.num_disks == 5  # Default size
        assert hanoi.num_pegs == 3  # Default pegs
        assert hanoi.action_size == 6  # 3 * (3 - 1) = 6 possible moves

        hanoi_custom = TowerOfHanoi(size=7)
        assert hanoi_custom.num_disks == 7
        assert hanoi_custom.action_size == 6

    def test_state_generation(self, hanoi_small, rng_key):
        """Test solve config and state generation."""
        hanoi = hanoi_small
        sc = hanoi.get_solve_config(key=rng_key)
        state = hanoi.get_initial_state(sc, key=rng_key)
        assert hasattr(state, "pegs")
        assert state.pegs.shape == (hanoi.num_pegs, hanoi.num_disks + 1)
        assert state.pegs[0, 0] == hanoi.num_disks
        assert state.pegs[1, 0] == 0
        assert state.pegs[2, 0] == 0

    def test_target_state(self, hanoi_small, rng_key):
        """Test that target state has all disks on third peg."""
        hanoi = hanoi_small
        sc = hanoi.get_solve_config(key=rng_key)
        assert sc.GoalSpec.pegs[2, 0] == hanoi.num_disks
        assert sc.GoalSpec.pegs[0, 0] == 0
        assert sc.GoalSpec.pegs[1, 0] == 0

    def test_action_strings(self, hanoi_small):
        """Test action_to_string returns valid move descriptions."""
        for i in range(hanoi_small.action_size):
            s = hanoi_small.action_to_string(i)
            assert isinstance(s, str) and "Move disk from peg" in s and "to peg" in s

    def test_is_solved(self, hanoi_small, rng_key):
        """Test is_solved logic for Hanoi."""
        hanoi = hanoi_small
        sc = hanoi.get_solve_config(key=rng_key)
        assert hanoi.is_solved(sc, sc.GoalSpec)
        state = hanoi.get_initial_state(sc, key=rng_key)
        assert not hanoi.is_solved(sc, state)

    def test_valid_moves(self, hanoi_small, rng_key):
        """Test that get_actions returns valid moves."""
        hanoi = hanoi_small
        sc = hanoi.get_solve_config(key=rng_key)
        state = hanoi.get_initial_state(sc, key=rng_key)
        for action in range(hanoi.action_size):
            _, cost = hanoi.get_actions(sc, state, jnp.asarray(action), filled=True)
            assert jnp.isfinite(cost) or jnp.isinf(cost)

    def test_get_string_parser(self, hanoi_small, rng_key):
        """Test that get_string_parser returns a callable."""
        hanoi = hanoi_small
        parser = hanoi.get_string_parser()
        assert callable(parser)
        sc = hanoi.get_solve_config(key=rng_key)
        state = hanoi.get_initial_state(sc, key=rng_key)
        assert isinstance(parser(state), str)


class TestLightsOut:
    """Test suite for LightsOut puzzle."""

    def test_instantiation(self):
        """Test LightsOut can be instantiated with default and custom sizes."""
        lightsout = LightsOut()
        assert lightsout.size == 7  # Default size
        assert lightsout.action_size == 49  # 7 * 7 = 49 buttons

        lightsout_custom = LightsOut(size=5)
        assert lightsout_custom.size == 5
        assert lightsout_custom.action_size == 25

    def test_state_generation(self, lightsout_small, rng_key):
        """Test solve config and state generation."""
        lightsout = lightsout_small
        sc = lightsout.get_solve_config(key=rng_key)
        state = lightsout.get_initial_state(sc, key=rng_key)
        assert hasattr(state, "board_unpacked")
        assert state.board_unpacked.shape == (lightsout.size * lightsout.size,)

    def test_target_state(self, lightsout_small, rng_key):
        """Test that target state is all lights off."""
        sc = lightsout_small.get_solve_config(key=rng_key)
        assert jnp.all(sc.GoalSpec.board_unpacked == 0)

    def test_action_strings(self, lightsout_small):
        """Test action_to_string returns valid strings."""
        for i in range(min(10, lightsout_small.action_size)):
            s = lightsout_small.action_to_string(i)
            assert isinstance(s, str) and len(s) > 0

    def test_is_solved(self, lightsout_small, rng_key):
        """Test is_solved logic for LightsOut."""
        sc = lightsout_small.get_solve_config(key=rng_key)
        assert lightsout_small.is_solved(sc, sc.GoalSpec)

    def test_valid_moves(self, lightsout_small, rng_key):
        """Test that get_actions returns valid moves."""
        lightsout = lightsout_small
        sc = lightsout.get_solve_config(key=rng_key)
        state = lightsout.get_initial_state(sc, key=rng_key)
        for action in range(min(5, lightsout.action_size)):
            _, cost = lightsout.get_actions(sc, state, jnp.asarray(action), filled=True)
            assert cost == 1.0

    def test_inverse_action_map(self, lightsout_small):
        """Test that each action is its own inverse."""
        inv_map = lightsout_small.inverse_action_map
        assert inv_map is not None
        assert len(inv_map) == lightsout_small.action_size
        assert jnp.array_equal(inv_map, jnp.arange(lightsout_small.action_size))

    def test_get_string_parser(self, lightsout_small, rng_key):
        """Test that get_string_parser returns a callable."""
        lightsout = lightsout_small
        parser = lightsout.get_string_parser()
        assert callable(parser)
        sc = lightsout.get_solve_config(key=rng_key)
        state = lightsout.get_initial_state(sc, key=rng_key)
        assert isinstance(parser(state), str)


class TestSlidePuzzle:
    """Test suite for SlidePuzzle puzzle."""

    def test_instantiation(self):
        """Test SlidePuzzle can be instantiated with default and custom sizes."""
        slide = SlidePuzzle()
        assert slide.size == 4  # Default size
        assert slide.action_size == 4  # L, R, U, D

        slide_custom = SlidePuzzle(size=3)
        assert slide_custom.size == 3
        assert slide_custom.action_size == 4

    def test_state_generation(self, slide_puzzle_small, rng_key):
        """Test solve config and state generation."""
        slide = slide_puzzle_small
        sc = slide.get_solve_config(key=rng_key)
        state = slide.get_initial_state(sc, key=rng_key)
        assert hasattr(state, "board_unpacked")
        assert state.board_unpacked.shape == (slide.size * slide.size,)
        sorted_board = jnp.sort(state.board_unpacked)
        expected = jnp.arange(slide.size * slide.size, dtype=jnp.uint8)
        assert jnp.array_equal(sorted_board, expected)

    def test_target_state(self, slide_puzzle_small, rng_key):
        """Test that target state is sorted order."""
        slide = slide_puzzle_small
        sc = slide.get_solve_config(key=rng_key)
        expected = jnp.array([*range(1, slide.size**2), 0], dtype=jnp.uint8)
        assert jnp.array_equal(sc.GoalSpec.board_unpacked, expected)

    def test_action_strings(self, slide_puzzle_small):
        """Test action_to_string returns valid directional strings."""
        expected = ["←", "→", "↑", "↓"]
        for i in range(slide_puzzle_small.action_size):
            s = slide_puzzle_small.action_to_string(i)
            assert isinstance(s, str) and s in expected

    def test_is_solved(self, slide_puzzle_small, rng_key):
        """Test is_solved logic for SlidePuzzle."""
        sc = slide_puzzle_small.get_solve_config(key=rng_key)
        assert slide_puzzle_small.is_solved(sc, sc.GoalSpec)

    def test_valid_moves(self, slide_puzzle_small, rng_key):
        """Test that get_actions returns valid moves."""
        slide = slide_puzzle_small
        sc = slide.get_solve_config(key=rng_key)
        state = slide.get_initial_state(sc, key=rng_key)
        for action in range(slide.action_size):
            _, cost = slide.get_actions(sc, state, jnp.asarray(action), filled=True)
            assert jnp.isfinite(cost) or jnp.isinf(cost)

    def test_inverse_action_map(self, slide_puzzle_small):
        """Test that SlidePuzzle has correct inverse action mapping."""
        inv_map = slide_puzzle_small.inverse_action_map
        assert inv_map is not None and len(inv_map) == 4
        assert jnp.array_equal(inv_map, jnp.array([1, 0, 3, 2]))

    def test_get_string_parser(self, slide_puzzle_small, rng_key):
        """Test that get_string_parser returns a callable."""
        slide = slide_puzzle_small
        parser = slide.get_string_parser()
        assert callable(parser)
        sc = slide.get_solve_config(key=rng_key)
        state = slide.get_initial_state(sc, key=rng_key)
        assert isinstance(parser(state), str)


class TestTopSpin:
    """Test suite for TopSpin puzzle."""

    def test_instantiation(self):
        """Test TopSpin can be instantiated with default and custom sizes."""
        topspin = TopSpin()
        assert topspin.n_discs == 20  # Default size
        assert topspin.turnstile_size == 4  # Default turnstile
        assert topspin.action_size == 3  # Shift left, shift right, reverse

        topspin_custom = TopSpin(size=10, turnstile_size=3)
        assert topspin_custom.n_discs == 10
        assert topspin_custom.turnstile_size == 3
        assert topspin_custom.action_size == 3

    def test_state_generation(self, topspin_small, rng_key):
        """Test solve config and state generation."""
        topspin = topspin_small
        sc = topspin.get_solve_config(key=rng_key)
        state = topspin.get_initial_state(sc, key=rng_key)
        assert hasattr(state, "permutation")
        assert state.permutation.shape == (topspin.n_discs,)
        sorted_perm = jnp.sort(state.permutation)
        expected = jnp.arange(1, topspin.n_discs + 1, dtype=jnp.uint8)
        assert jnp.array_equal(sorted_perm, expected)

    def test_target_state(self, topspin_small, rng_key):
        """Test that target state is sorted order."""
        topspin = topspin_small
        sc = topspin.get_solve_config(key=rng_key)
        expected = jnp.arange(1, topspin.n_discs + 1, dtype=jnp.uint8)
        assert jnp.array_equal(sc.GoalSpec.permutation, expected)

    def test_action_strings(self, topspin_small):
        """Test action_to_string returns valid move descriptions."""
        s0 = topspin_small.action_to_string(0)
        s1 = topspin_small.action_to_string(1)
        s2 = topspin_small.action_to_string(2)
        assert isinstance(s0, str) and "Shift Left" in s0
        assert isinstance(s1, str) and "Shift Right" in s1
        assert isinstance(s2, str) and "Reverse Turnstile" in s2

    def test_is_solved(self, topspin_small, rng_key):
        """Test is_solved logic for TopSpin."""
        sc = topspin_small.get_solve_config(key=rng_key)
        assert topspin_small.is_solved(sc, sc.GoalSpec)

    def test_valid_moves(self, topspin_small, rng_key):
        """Test that get_actions returns valid moves."""
        topspin = topspin_small
        sc = topspin.get_solve_config(key=rng_key)
        state = topspin.get_initial_state(sc, key=rng_key)
        for action in range(topspin.action_size):
            _, cost = topspin.get_actions(sc, state, jnp.asarray(action), filled=True)
            assert cost == 1.0

    def test_inverse_action_map(self, topspin_small):
        """Test that TopSpin has correct inverse action mapping."""
        inv_map = topspin_small.inverse_action_map
        assert inv_map is not None and len(inv_map) == 3
        assert jnp.array_equal(inv_map, jnp.array([1, 0, 2]))

    def test_get_string_parser(self, topspin_small, rng_key):
        """Test that get_string_parser returns a callable."""
        topspin = topspin_small
        parser = topspin.get_string_parser()
        assert callable(parser)
        sc = topspin.get_solve_config(key=rng_key)
        state = topspin.get_initial_state(sc, key=rng_key)
        assert isinstance(parser(state), str)


class TestTSP:
    """Test suite for TSP puzzle."""

    def test_instantiation(self):
        """Test TSP can be instantiated with default and custom sizes."""
        tsp = TSP()
        assert tsp.size == 16  # Default size
        assert tsp.action_size == 16  # One action per city

        tsp_custom = TSP(size=10)
        assert tsp_custom.size == 10
        assert tsp_custom.action_size == 10

    def test_state_generation(self, tsp_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify solve config and state generation for TSP."""
        tsp = tsp_small
        _, state = small_all_puzzle_batches["TSP"][0]
        assert hasattr(state, "mask_unpacked") and hasattr(state, "point")
        assert state.mask_unpacked.shape == (tsp.size,)
        assert jnp.sum(state.mask_unpacked) == 1
        assert state.mask_unpacked[state.point]

    def test_solve_config(self, tsp_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify TSP solve config context shapes."""
        tsp = tsp_small
        sc, _ = small_all_puzzle_batches["TSP"][0]
        context = sc.InstanceContext
        assert context.points.shape == (tsp.size, 2)
        assert context.distance_matrix.shape == (tsp.size, tsp.size)
        assert context.start.shape == ()

    def test_action_strings(self, tsp_small):
        """Test action_to_string returns valid city indices."""
        for i in range(tsp_small.action_size):
            s = tsp_small.action_to_string(i)
            assert isinstance(s, str) and len(s) > 0

    def test_is_solved(self, tsp_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify is_solved logic for TSP."""
        tsp = tsp_small
        sc, state = small_all_puzzle_batches["TSP"][0]
        assert not tsp.is_solved(sc, state)
        solved_mask = jnp.ones(tsp.size, dtype=jnp.bool_)
        solved_state = state.set_unpacked(mask=solved_mask)
        assert tsp.is_solved(sc, solved_state)

    def test_valid_moves(self, tsp_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify get_actions returns finite/inf TSP moves."""
        tsp = tsp_small
        sc, state = small_all_puzzle_batches["TSP"][0]
        for action in range(tsp.action_size):
            _, cost = tsp.get_actions(
                sc, state, jnp.asarray(action, dtype=jnp.int32), filled=True
            )
            if action == state.point:
                assert jnp.isinf(cost)
            else:
                assert jnp.isfinite(cost)

    def test_get_string_parser(self, tsp_small, small_all_puzzle_batches):
        """Author: tinker495. Why: Verify TSP string parser renders state."""
        tsp = tsp_small
        parser = tsp.get_string_parser()
        assert callable(parser)
        _, state = small_all_puzzle_batches["TSP"][0]
        assert isinstance(parser(state), str)


class TestTypeSystem:
    """Test suite for PDDL type system module."""

    def test_collect_type_hierarchy_empty(self):
        """Test collect_type_hierarchy with no types."""

        # Mock domain with no types
        class MockDomain:
            pass

        domain = MockDomain()
        parent, ancestors, descendants = collect_type_hierarchy(domain)

        assert isinstance(parent, dict)
        assert isinstance(ancestors, dict)
        assert isinstance(descendants, dict)
        assert len(parent) == 0

    def test_collect_type_hierarchy_simple(self):
        """Test collect_type_hierarchy with simple hierarchy."""

        # Mock domain with types dict
        class MockDomain:
            def __init__(self):
                self.types = {"car": "vehicle", "truck": "vehicle"}

        domain = MockDomain()
        parent, ancestors, descendants = collect_type_hierarchy(domain)

        # Check parent relationships
        assert parent["car"] == "vehicle"
        assert parent["truck"] == "vehicle"

        # Check ancestors
        assert "vehicle" in ancestors["car"]
        assert "vehicle" in ancestors["truck"]

        # Check descendants
        assert "car" in descendants["vehicle"]
        assert "truck" in descendants["vehicle"]

    def test_collect_type_hierarchy_multi_level(self):
        """Test collect_type_hierarchy with multi-level hierarchy."""

        class MockDomain:
            def __init__(self):
                self.types = {
                    "sedan": "car",
                    "car": "vehicle",
                    "truck": "vehicle",
                }

        domain = MockDomain()
        parent, ancestors, descendants = collect_type_hierarchy(domain)

        # Check transitive ancestors
        assert "car" in ancestors["sedan"]
        assert "vehicle" in ancestors["sedan"]
        assert "vehicle" in ancestors["car"]

        # Check transitive descendants
        assert "sedan" in descendants["vehicle"]
        assert "car" in descendants["vehicle"]
        assert "sedan" in descendants["car"]

    def test_select_most_specific_types_empty(self):
        """Test select_most_specific_types with empty input."""
        # Empty hierarchy
        hierarchy = ({}, {}, {})
        result = select_most_specific_types([], hierarchy)

        assert result == ["object"]

    def test_select_most_specific_types_single(self):
        """Test select_most_specific_types with single type."""
        hierarchy = ({}, {}, {})
        result = select_most_specific_types(["car"], hierarchy)

        assert result == ["car"]

    def test_select_most_specific_types_with_object(self):
        """Test select_most_specific_types removes 'object' when more specific types present."""
        hierarchy = ({}, {}, {})
        result = select_most_specific_types(["object", "car"], hierarchy)

        assert "object" not in result
        assert "car" in result

    def test_select_most_specific_types_filters_ancestors(self):
        """Test select_most_specific_types filters out ancestor types."""

        class MockDomain:
            def __init__(self):
                self.types = {"car": "vehicle"}

        domain = MockDomain()
        hierarchy = collect_type_hierarchy(domain)

        # When both car and vehicle are present, only car should remain
        result = select_most_specific_types(["car", "vehicle"], hierarchy)

        assert "car" in result
        assert "vehicle" not in result

    def test_extract_objects_by_type_empty_problem(self):
        """Test extract_objects_by_type with empty problem."""

        class MockProblem:
            def __init__(self):
                self.objects = []

        problem = MockProblem()
        hierarchy = ({}, {}, {})
        result = extract_objects_by_type(problem, hierarchy)

        assert isinstance(result, dict)
        assert "object" in result
        assert result["object"] == []

    def test_extract_objects_by_type_untyped_objects(self):
        """Test extract_objects_by_type with untyped objects."""

        class MockObject:
            def __init__(self, name):
                self.name = name

        class MockProblem:
            def __init__(self):
                self.objects = [MockObject("obj1"), MockObject("obj2")]

        problem = MockProblem()
        hierarchy = ({}, {}, {})
        result = extract_objects_by_type(problem, hierarchy)

        assert "object" in result
        assert "obj1" in result["object"]
        assert "obj2" in result["object"]

    def test_extract_objects_by_type_typed_objects(self):
        """Test extract_objects_by_type with typed objects."""

        class MockObject:
            def __init__(self, name, type_tag):
                self.name = name
                self.type_tag = type_tag

        class MockProblem:
            def __init__(self):
                self.objects = [
                    MockObject("car1", "car"),
                    MockObject("car2", "car"),
                    MockObject("truck1", "truck"),
                ]

        class MockDomain:
            def __init__(self):
                self.types = {"car": "vehicle", "truck": "vehicle"}

        domain = MockDomain()
        problem = MockProblem()
        hierarchy = collect_type_hierarchy(domain)
        result = extract_objects_by_type(problem, hierarchy, domain)

        # Check that objects are grouped by their direct types
        assert "car1" in result["car"]
        assert "car2" in result["car"]
        assert "truck1" in result["truck"]

        # Check that objects propagate to supertypes
        assert "car1" in result["vehicle"]
        assert "car2" in result["vehicle"]
        assert "truck1" in result["vehicle"]

    def test_extract_objects_by_type_dict_objects(self):
        """Test extract_objects_by_type when problem.objects is a dict."""

        class MockObject:
            def __init__(self, name):
                self.name = name

        class MockProblem:
            def __init__(self):
                self.objects = {
                    "car": [MockObject("car1"), MockObject("car2")],
                    "truck": [MockObject("truck1")],
                }

        problem = MockProblem()
        hierarchy = ({}, {}, {})
        result = extract_objects_by_type(problem, hierarchy)

        # Check that objects are in their type groups
        assert "car1" in result["car"]
        assert "car2" in result["car"]
        assert "truck1" in result["truck"]

    def test_type_hierarchy_cycle_prevention(self):
        """Author: tinker495.

        Why: Verifies collect_type_hierarchy terminates without infinite loops
        on actual cyclic type graphs (2-cycle, 3-cycle, and self-loop) instead
        of only testing an acyclic hierarchy.
        """

        class Cyclic2Domain:
            types = {"a": "b", "b": "a"}

        parent2, ancestors2, descendants2 = collect_type_hierarchy(Cyclic2Domain())
        assert parent2 == {"a": "b", "b": "a"}
        assert ancestors2["a"] == {"a", "b"}
        assert ancestors2["b"] == {"a", "b"}
        assert descendants2["a"] == {"a", "b"}

        class Cyclic3AndSelfLoopDomain:
            types = {"t1": "t2", "t2": "t3", "t3": "t1", "self_t": "self_t"}

        parent3, ancestors3, descendants3 = collect_type_hierarchy(
            Cyclic3AndSelfLoopDomain()
        )
        assert "self_t" not in parent3
        assert parent3 == {"t1": "t2", "t2": "t3", "t3": "t1"}
        assert ancestors3["t1"] == {"t1", "t2", "t3"}
        assert descendants3["t1"] == {"t1", "t2", "t3"}
