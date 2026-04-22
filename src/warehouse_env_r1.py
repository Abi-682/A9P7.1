"""
Warehouse Navigation Environment (4x4 grid)
Stochastic transitions with 80/10/10 probability distribution
"""

import numpy as np
from typing import Tuple


class WarehouseEnv:
    """
    4x4 warehouse grid MDP with stochastic transitions.
    
    Grid layout (coordinate system x, y where x=[0,3], y=[0,3]):
    (0,0) (1,0) (2,0) (3,0)     0  1  2  3
    (0,1) (1,1) (2,1) (3,1) =>  4  5  6  7
    (0,2) (1,2) (2,2) (3,2)     8  9  10 11
    (0,3) (1,3) (2,3) (3,3)     12 13 14 15
    
    Goal: (1, 3) = state 7 with reward +1
    Hazard: (3, 2) = state 14 with reward -1
    Living reward: -0.04 for each step in non-terminal states
    """
    
    def __init__(self, seed: int = None):
        """Initialize the warehouse environment."""
        self.GRID_W = 4
        self.GRID_H = 4
        self.GOAL = (1, 3)
        self.HAZARD = (3, 2)
        self.LIVING_REWARD = -0.04
        self.num_states = 16
        self.num_actions = 4  # 0: North, 1: East, 2: South, 3: West
        self.N_ACTIONS = 4  # For compatibility
        # Convert goal and hazard to state indices
        self.goal_state = self.GOAL[0] + self.GOAL[1] * self.GRID_W
        self.hazard_state = self.HAZARD[0] + self.HAZARD[1] * self.GRID_W
        self.rng = np.random.RandomState(seed)
        self.current_state = 0
        # Action effects: (dx, dy)
        self.ACTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # N, E, S, W
        self.ACTION_NAMES = ['N', 'E', 'S', 'W']
        self.TERMINALS = {self.goal_state, self.hazard_state}
    
    def _state_to_coords(self, state: int) -> Tuple[int, int]:
        """Convert state index to (x, y) coordinates."""
        x = state % self.GRID_W
        y = state // self.GRID_W
        return x, y
    
    def _coords_to_state(self, x: int, y: int) -> int:
        """Convert (x, y) coordinates to state index."""
        x = np.clip(x, 0, self.GRID_W - 1)
        y = np.clip(y, 0, self.GRID_H - 1)
        return x + y * self.GRID_W
    
    def _get_next_state(self, state: int, action: int) -> int:
        """
        Get next state from stochastic transition model.
        Probability distribution: 80/10/10
        - 80%: intended action
        - 10%: perpendicular action 1
        - 10%: perpendicular action 2
        """
        if state in self.TERMINALS:
            return state  # absorbing states
        
        # Determine which action to execute
        rand = self.rng.rand()
        perps = [i for i in range(4) if i != action and i != (action + 2) % 4]
        
        if rand < 0.8:
            executed_action = action
        elif rand < 0.9:
            executed_action = perps[0]
        else:
            executed_action = perps[1]
        
        # Apply action
        x, y = self._state_to_coords(state)
        dx, dy = self.ACTIONS[executed_action]
        next_x = np.clip(x + dx, 0, self.GRID_W - 1)
        next_y = np.clip(y + dy, 0, self.GRID_H - 1)
        
        return self._coords_to_state(next_x, next_y)
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Take a step in the environment.
        Reward convention: r_{t+1} = R(s_{t+1}) per Section 7.1 conventions.
        
        Args:
            action: 0 (North), 1 (East), 2 (South), 3 (West)
        
        Returns:
            next_state: The state after taking the action
            reward: The reward received (reward of entering next_state)
            done: Whether the episode is finished
        """
        if self.current_state in self.TERMINALS:
            raise RuntimeError("Episode is already done. Call reset() to start a new episode.")
        
        next_state = self._get_next_state(self.current_state, action)
        
        # Determine reward based on next state
        if next_state == self.goal_state:
            reward = 1.0
        elif next_state == self.hazard_state:
            reward = -1.0
        else:
            reward = self.LIVING_REWARD  # -0.04 for non-terminal states
        
        done = (next_state in self.TERMINALS)
        self.current_state = next_state
        
        return next_state, reward, done
    
    def reset(self) -> int:
        """Reset environment to initial state (0, 0)."""
        self.current_state = 0
        return self.current_state
    
    def get_all_states(self):
        """Return all non-terminal states."""
        return [s for s in range(self.num_states) if s not in self.TERMINALS]
    
    def render(self):
        """Render the current state of the grid."""
        grid = [['.' for _ in range(self.GRID_W)] for _ in range(self.GRID_H)]
        x_g, y_g = self.GOAL
        x_h, y_h = self.HAZARD
        x_c, y_c = self._state_to_coords(self.current_state)
        
        grid[y_g][x_g] = 'G'
        grid[y_h][x_h] = 'H'
        grid[y_c][x_c] = 'A'
        
        for row in grid:
            print(' '.join(row))
        print()
