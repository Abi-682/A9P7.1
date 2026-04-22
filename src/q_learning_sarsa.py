"""
Q-Learning and SARSA algorithms for the warehouse navigation task.
Implements tabular RL with epsilon-greedy exploration.
"""

import numpy as np
import matplotlib.pyplot as plt
from warehouse_env_r1 import WarehouseEnv
from typing import Dict, Tuple, List


class QLearningAgent:
    """Q-Learning agent with epsilon-greedy exploration."""
    
    def __init__(self, num_states: int, num_actions: int, alpha: float = 0.1, 
                 gamma: float = 0.99, epsilon: float = 1.0, rho: float = 0.995):
        """
        Initialize Q-Learning agent.
        
        Args:
            num_states: Number of states
            num_actions: Number of actions
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            rho: Exploration decay rate
        """
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rho = rho
        self.Q = np.zeros((num_states, num_actions))
    
    def select_action(self, state: int) -> int:
        """Select action using epsilon-greedy policy."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.Q[state])
    
    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Update Q-value using Q-learning update rule."""
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])
        
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon *= self.rho
    
    def get_policy(self) -> np.ndarray:
        """Get greedy policy: argmax Q(s,a) for each state."""
        return np.argmax(self.Q, axis=1)


class SARSAAgent:
    """SARSA agent with epsilon-greedy exploration."""
    
    def __init__(self, num_states: int, num_actions: int, alpha: float = 0.1, 
                 gamma: float = 0.99, epsilon: float = 1.0, rho: float = 0.995):
        """
        Initialize SARSA agent.
        
        Args:
            num_states: Number of states
            num_actions: Number of actions
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            rho: Exploration decay rate
        """
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rho = rho
        self.Q = np.zeros((num_states, num_actions))
    
    def select_action(self, state: int) -> int:
        """Select action using epsilon-greedy policy."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.Q[state])
    
    def update(self, state: int, action: int, reward: float, next_state: int, 
               next_action: int, done: bool):
        """Update Q-value using SARSA update rule."""
        if done:
            target = reward
        else:
            target = reward + self.gamma * self.Q[next_state, next_action]
        
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon *= self.rho
    
    def get_policy(self) -> np.ndarray:
        """Get greedy policy: argmax Q(s,a) for each state."""
        return np.argmax(self.Q, axis=1)


def train_qlearning(env: WarehouseEnv, agent: QLearningAgent, episodes: int = 1000) -> List[float]:
    """
    Train Q-Learning agent.
    
    Args:
        env: The warehouse environment
        agent: Q-Learning agent
        episodes: Number of training episodes
    
    Returns:
        episode_rewards: Total reward per episode
    """
    episode_rewards = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
        
        episode_rewards.append(total_reward)
        agent.decay_epsilon()
    
    return episode_rewards


def train_sarsa(env: WarehouseEnv, agent: SARSAAgent, episodes: int = 1000) -> List[float]:
    """
    Train SARSA agent.
    
    Args:
        env: The warehouse environment
        agent: SARSA agent
        episodes: Number of training episodes
    
    Returns:
        episode_rewards: Total reward per episode
    """
    episode_rewards = []
    
    for episode in range(episodes):
        state = env.reset()
        action = agent.select_action(state)
        total_reward = 0
        done = False
        
        while not done:
            next_state, reward, done = env.step(action)
            next_action = agent.select_action(next_state)
            agent.update(state, action, reward, next_state, next_action, done)
            total_reward += reward
            state = next_state
            action = next_action
        
        episode_rewards.append(total_reward)
        agent.decay_epsilon()
    
    return episode_rewards


def smooth_rewards(rewards: List[float], window: int = 50) -> List[float]:
    """Compute rolling average of rewards."""
    smoothed = []
    for i in range(len(rewards)):
        start = max(0, i - window // 2)
        end = min(len(rewards), i + window // 2 + 1)
        smoothed.append(np.mean(rewards[start:end]))
    return smoothed


def run_experiment(alpha: float = 0.1, rho: float = 0.995, episodes: int = 1000, seed: int = None):
    """
    Run Q-Learning and SARSA training experiments.
    
    Args:
        alpha: Learning rate
        rho: Exploration decay rate
        episodes: Number of training episodes
        seed: Random seed
    
    Returns:
        Dictionary with results
    """
    # Q-Learning
    env_q = WarehouseEnv(seed=seed)
    agent_q = QLearningAgent(num_states=16, num_actions=4, alpha=alpha, 
                             gamma=0.99, epsilon=1.0, rho=rho)
    q_rewards = train_qlearning(env_q, agent_q, episodes)
    q_policy = agent_q.get_policy()
    
    # SARSA
    env_s = WarehouseEnv(seed=seed)
    agent_s = SARSAAgent(num_states=16, num_actions=4, alpha=alpha, 
                         gamma=0.99, epsilon=1.0, rho=rho)
    s_rewards = train_sarsa(env_s, agent_s, episodes)
    s_policy = agent_s.get_policy()
    
    return {
        'q_learning': {
            'rewards': q_rewards,
            'policy': q_policy,
            'Q': agent_q.Q.copy(),
            'agent': agent_q
        },
        'sarsa': {
            'rewards': s_rewards,
            'policy': s_policy,
            'Q': agent_s.Q.copy(),
            'agent': agent_s
        }
    }


def plot_learning_curves(results: Dict, save_path: str = None):
    """
    Plot learning curves for Q-Learning and SARSA.
    
    Args:
        results: Results dictionary from run_experiment
        save_path: Optional path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    q_rewards = results['q_learning']['rewards']
    s_rewards = results['sarsa']['rewards']
    
    q_smooth = smooth_rewards(q_rewards, window=50)
    s_smooth = smooth_rewards(s_rewards, window=50)
    
    ax.plot(q_smooth, label='Q-Learning', linewidth=2, alpha=0.8)
    ax.plot(s_smooth, label='SARSA', linewidth=2, alpha=0.8)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Total Reward (Rolling Average)', fontsize=12)
    ax.set_title('Learning Curves: Q-Learning vs SARSA', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.tight_layout()
    return fig


def policy_to_arrows(policy: np.ndarray) -> np.ndarray:
    """Convert policy (action indices) to arrow symbols."""
    arrows = ['↑', '→', '↓', '←']
    return np.array([arrows[a] for a in policy])


def plot_policies(results: Dict, optimal_policy: np.ndarray = None, save_path: str = None):
    """
    Plot policies as arrow plots on 4x4 grid.
    
    Args:
        results: Results dictionary from run_experiment
        optimal_policy: Optional optimal policy from value iteration
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    policies = [
        ('Q-Learning', results['q_learning']['policy'], 'viridis'),
        ('SARSA', results['sarsa']['policy'], 'plasma'),
    ]
    if optimal_policy is not None:
        policies.append(('Value Iteration', optimal_policy, 'cool'))
    
    for idx, (title, policy, cmap) in enumerate(policies):
        ax = axes[idx]
        
        # Get Q-values for coloring
        if 'Value Iteration' in title:
            # For value iteration, use a uniform color scheme
            q_vals = np.zeros(16)
        else:
            if 'Q-Learning' in title:
                Q = results['q_learning']['Q']
            else:
                Q = results['sarsa']['Q']
            q_vals = np.max(Q, axis=1)
        
        # Create grid visualization
        grid = np.zeros((4, 4))
        for s in range(16):
            grid[s // 4, s % 4] = q_vals[s]
        
        im = ax.imshow(grid, cmap=cmap, alpha=0.6)
        
        # Add arrows
        arrows = policy_to_arrows(policy)
        for s in range(16):
            row, col = s // 4, s % 4
            ax.text(col, row, arrows[s], ha='center', va='center', 
                   fontsize=16, fontweight='bold')
        
        # Mark special states
        ax.text(1, 1, 'G', ha='center', va='center', fontsize=12, 
               bbox=dict(boxstyle='circle', facecolor='green', alpha=0.7))
        ax.text(3, 2, 'H', ha='center', va='center', fontsize=12, 
               bbox=dict(boxstyle='circle', facecolor='red', alpha=0.7))
        
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(range(4))
        ax.set_yticklabels(range(4))
        ax.set_title(title, fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Max Q-value')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def compare_policies(policy1: np.ndarray, policy2: np.ndarray) -> int:
    """
    Compare two policies and return number of matching actions.
    
    Args:
        policy1: Policy 1 (state -> action)
        policy2: Policy 2 (state -> action)
    
    Returns:
        Number of states where policies match
    """
    return np.sum(policy1 == policy2)


if __name__ == '__main__':
    print("Training Q-Learning and SARSA agents...")
    print("=" * 60)
    
    # Run experiment with default parameters
    results = run_experiment(alpha=0.1, rho=0.995, episodes=1000, seed=42)
    
    print(f"Q-Learning average reward (last 50 episodes): {np.mean(results['q_learning']['rewards'][-50:]):.3f}")
    print(f"SARSA average reward (last 50 episodes): {np.mean(results['sarsa']['rewards'][-50:]):.3f}")
    print()
    
    q_policy = results['q_learning']['policy']
    s_policy = results['sarsa']['policy']
    
    matches = compare_policies(q_policy, s_policy)
    print(f"Policy agreement: {matches}/16 states match")
    print()
    
    print("Q-Learning policy:", q_policy)
    print("SARSA policy:     ", s_policy)
    print()
    
    # Plot results
    plot_learning_curves(results, save_path='learning_curves.png')
    plot_policies(results, save_path='policies.png')
    print("Plots saved to learning_curves.png and policies.png")
