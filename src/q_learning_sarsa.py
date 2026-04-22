"""
Q-Learning and SARSA algorithms for the warehouse navigation task.
Implements tabular RL with epsilon-greedy exploration.
"""

import numpy as np
import matplotlib.pyplot as plt
from warehouse_env_r1 import WarehouseEnv
from typing import Dict, Tuple, List


def epsilon_greedy(Q, state, epsilon, n_actions):
    """Select action using epsilon-greedy policy."""
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    else:
        q_vals = [Q.get((state, a), 0.0) for a in range(n_actions)]
        return int(np.argmax(q_vals))


def q_learning(env, n_episodes=1000, alpha=0.1, gamma=0.99,
               epsilon_start=1.0, epsilon_decay=0.995,
               epsilon_min=0.01):
    """Train Q-Learning on the warehouse grid.
    
    Returns the Q-table and per-episode rewards.
    """
    Q = {}
    epsilon = epsilon_start
    rewards = []
    
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = epsilon_greedy(Q, state, epsilon, env.N_ACTIONS)
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            # Terminal states: Q(s', a') = 0 for all a'
            if done:
                target = reward
            else:
                max_q = max([Q.get((next_state, a), 0.0) for a in range(env.N_ACTIONS)])
                target = reward + gamma * max_q
            
            old_q = Q.get((state, action), 0.0)
            Q[(state, action)] = old_q + alpha * (target - old_q)
            state = next_state
        
        rewards.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    
    return Q, rewards


def sarsa(env, n_episodes=1000, alpha=0.1, gamma=0.99,
          epsilon_start=1.0, epsilon_decay=0.995,
          epsilon_min=0.01):
    """Train SARSA on the warehouse grid.
    
    Returns the Q-table and per-episode rewards.
    """
    Q = {}
    epsilon = epsilon_start
    rewards = []
    
    for _ in range(n_episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon, env.N_ACTIONS)
        done = False
        total_reward = 0
        
        while not done:
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            if done:
                target = reward
            else:
                next_action = epsilon_greedy(Q, next_state, epsilon, env.N_ACTIONS)
                target = reward + gamma * Q.get((next_state, next_action), 0.0)
            
            old_q = Q.get((state, action), 0.0)
            Q[(state, action)] = old_q + alpha * (target - old_q)
            
            if not done:
                state = next_state
                action = epsilon_greedy(Q, next_state, epsilon, env.N_ACTIONS)
        
        rewards.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    
    return Q, rewards


def extract_policy(Q, states, n_actions):
    """Extract greedy policy: pi(s) = argmax_a Q(s,a)."""
    policy = {}
    for s in states:
        q_vals = [Q.get((s, a), 0.0) for a in range(n_actions)]
        policy[s] = int(np.argmax(q_vals))
    return policy


def rolling_avg(data, window=50):
    """Compute rolling average of rewards."""
    return np.convolve(data, np.ones(window)/window, mode='valid')


if __name__ == '__main__':
    # Create environment
    env = WarehouseEnv(seed=42)
    
    # Train Q-Learning
    print("Training Q-Learning...")
    Q_q, rewards_q1 = q_learning(env, n_episodes=1000, alpha=0.1, gamma=0.99,
                                  epsilon_start=1.0, epsilon_decay=0.995)
    
    # Train SARSA
    print("Training SARSA...")
    Q_sarsa, rewards_sarsa = sarsa(env, n_episodes=1000, alpha=0.1, gamma=0.99,
                                    epsilon_start=1.0, epsilon_decay=0.995)
    
    # Extract policies
    all_states = env.get_all_states()
    policy_q = extract_policy(Q_q, all_states, env.num_actions)
    policy_sarsa = extract_policy(Q_sarsa, all_states, env.num_actions)
    
    print(f"Q-Learning: {len([r for r in rewards_q1 if r > 0])} positive reward episodes")
    print(f"SARSA: {len([r for r in rewards_sarsa if r > 0])} positive reward episodes")
