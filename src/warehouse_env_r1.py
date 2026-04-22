"""
Warehouse Navigation Environment (4x4 grid)
Stochastic transitions with 80/10/10 probability distribution
"""

import numpy as np
from typing import Tuple


class WarehouseEnv:
    """
    4x4 warehouse grid MDP with stochastic transitions.
    
    Grid layout:
    0  1  2  3
    4  5  6  7
    8  9  10 11
    12 13 14 15
    
    State 5 is the goal (absorbing state).
    State 11 is a hazard (absorbing with negative reward).
    """
    
    def __init__(self, seed: int = None):
        """Initialize the warehouse environment."""
        self.grid_size = 4
        self.num_states = 16
        self.num_actions = 4  # 0: up, 1: right, 2: down, 3: left
        self.goal_state = 5
        self.hazard_state = 11
        self.rng = np.random.RandomState(seed)
        self.current_state = 0
        
        # Action effects: (row_delta, col_delta)
        self.action_deltas = {
            0: (-1, 0),  # up
            1: (0, 1),   # right
            2: (1, 0),   # down
            3: (0, -1)   # left
        }
    
    def _state_to_coords(self, state: int) -> Tuple[int, int]:
        """Convert state index to (row, col) coordinates."""
        return state // self.grid_size, state % self.grid_size
    
    def _coords_to_state(self, row: int, col: int) -> int:
        """Convert (row, col) coordinates to state index."""
        row = np.clip(row, 0, self.grid_size - 1)
        col = np.clip(col, 0, self.grid_size - 1)
        return row * self.grid_size + col
    
    def _get_next_state(self, state: int, action: int) -> int:
        """
        Get next state from stochastic transition model.
        Probability distribution: 80/10/10
        - 80%: intended action
        - 10%: turn left (counterclockwise)
        - 10%: turn right (clockwise)
        """
        if state == self.goal_state or state == self.hazard_state:
            return state  # absorbing states
        
        # Determine which action to execute
        rand = self.rng.rand()
        if rand < 0.8:
            executed_action = action
        elif rand < 0.9:
            executed_action = (action - 1) % 4  # turn left
        else:
            executed_action = (action + 1) % 4  # turn right
        
        # Apply action
        row, col = self._state_to_coords(state)
        row_delta, col_delta = self.action_deltas[executed_action]
        next_row = row + row_delta
        next_col = col + col_delta
        
        # Clip to grid boundaries
        next_row = np.clip(next_row, 0, self.grid_size - 1)
        next_col = np.clip(next_col, 0, self.grid_size - 1)
        
        return self._coords_to_state(next_row, next_col)
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Take a step in the environment.
        
        Args:
            action: 0 (up), 1 (right), 2 (down), 3 (left)
        
        Returns:
            next_state: The state after taking the action
            reward: The reward received
            done: Whether the episode is finished
        """
        if self.current_state == self.goal_state or self.current_state == self.hazard_state:
            raise RuntimeError("Episode is already done. Call reset() to start a new episode.")
        
        next_state = self._get_next_state(self.current_state, action)
        
        # Determine reward
        if next_state == self.goal_state:
            reward = 1.0
        elif next_state == self.hazard_state:
            reward = -1.0
        else:
            reward = 0.0
        
        done = (next_state == self.goal_state or next_state == self.hazard_state)
        self.current_state = next_state
        
        return next_state, reward, done
    
    def reset(self) -> int:
        """Reset environment to initial state."""
        self.current_state = 0
        return self.current_state
    
    def render(self):
        """Render the current state of the grid."""
        grid = ['.' for _ in range(self.num_states)]
        grid[self.goal_state] = 'G'
        grid[self.hazard_state] = 'H'
        grid[self.current_state] = 'A'
        
        for i in range(self.grid_size):
            print(' '.join(grid[i * self.grid_size:(i + 1) * self.grid_size]))
        print()
