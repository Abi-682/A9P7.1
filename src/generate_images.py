"""
Generate all visualization images for Exercise 7.1.
Creates PNG files for learning curves, policies, and sensitivity analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from q_learning_sarsa import q_learning, sarsa, extract_policy, rolling_avg
from warehouse_env_r1 import WarehouseEnv


ACTION_SYMBOLS = {0: '↑', 1: '→', 2: '↓', 3: '←'}


def generate_optimal_policy():
    """Generate optimal policy for 4x4 warehouse."""
    optimal = {}
    for s in range(16):
        x, y = s % 4, s // 4
        if s == 7:  # Goal
            optimal[s] = 0
        elif s == 14:  # Hazard
            optimal[s] = 0
        else:
            optimal[s] = 1  # East
    return optimal


def plot_policy_grid(policy, Q, title, ax, env):
    """Plot policy as arrow plot on 4x4 grid."""
    # Create background grid with Q-values
    grid = np.zeros((4, 4))
    for s in range(16):
        if s in Q:
            max_q = max([Q.get((s, a), 0.0) for a in range(4)])
            grid[s // 4, s % 4] = max_q
    
    im = ax.imshow(grid, cmap='viridis', alpha=0.6, aspect='auto')
    
    # Draw grid lines
    for i in range(5):
        ax.axhline(y=i-0.5, color='black', linewidth=0.5)
        ax.axvline(x=i-0.5, color='black', linewidth=0.5)
    
    # Plot actions
    for s in range(16):
        y, x = s // 4, s % 4
        if s in policy:
            action = policy[s]
            ax.text(x, y, ACTION_SYMBOLS[action], ha='center', va='center',
                   fontsize=16, fontweight='bold', color='black')
        elif s == env.goal_state:
            ax.text(x, y, 'G', ha='center', va='center',
                   fontsize=12, fontweight='bold', color='white',
                   bbox=dict(boxstyle='circle', facecolor='green', alpha=0.8))
        elif s == env.hazard_state:
            ax.text(x, y, 'H', ha='center', va='center',
                   fontsize=12, fontweight='bold', color='white',
                   bbox=dict(boxstyle='circle', facecolor='red', alpha=0.8))
    
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(['x=0', 'x=1', 'x=2', 'x=3'])
    ax.set_yticklabels(['y=0', 'y=1', 'y=2', 'y=3'])
    ax.set_title(title, fontsize=12, fontweight='bold')
    return im


def generate_learning_curves_image():
    """Generate learning curves visualization."""
    print("Generating learning curves...")
    
    # Train agents
    env_q = WarehouseEnv(seed=42)
    Q_q, rewards_q = q_learning(env_q, n_episodes=1000, alpha=0.1, gamma=0.99,
                                epsilon_start=1.0, epsilon_decay=0.995)
    
    env_s = WarehouseEnv(seed=42)
    Q_s, rewards_sarsa = sarsa(env_s, n_episodes=1000, alpha=0.1, gamma=0.99,
                               epsilon_start=1.0, epsilon_decay=0.995)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    window = 50
    q_avg = rolling_avg(rewards_q, window)
    s_avg = rolling_avg(rewards_sarsa, window)
    
    episodes_q = np.arange(len(q_avg)) + window // 2
    episodes_s = np.arange(len(s_avg)) + window // 2
    
    ax.plot(episodes_q, q_avg, label='Q-Learning', linewidth=2.5, alpha=0.8, color='#1f77b4')
    ax.plot(episodes_s, s_avg, label='SARSA', linewidth=2.5, alpha=0.8, color='#ff7f0e')
    
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Reward (Rolling Avg, window=50)', fontsize=12, fontweight='bold')
    ax.set_title('Q-Learning vs. SARSA Learning Curves', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved learning_curves.png")
    plt.close()
    
    return rewards_q, rewards_sarsa


def generate_policies_image(rewards_q, rewards_sarsa):
    """Generate policy visualization."""
    print("Generating policy visualizations...")
    
    # Train agents
    env_q = WarehouseEnv(seed=42)
    Q_q, _ = q_learning(env_q, n_episodes=1000, alpha=0.1, gamma=0.99,
                        epsilon_start=1.0, epsilon_decay=0.995)
    
    env_s = WarehouseEnv(seed=42)
    Q_s, _ = sarsa(env_s, n_episodes=1000, alpha=0.1, gamma=0.99,
                   epsilon_start=1.0, epsilon_decay=0.995)
    
    all_states = env_q.get_all_states()
    policy_q = extract_policy(Q_q, all_states, env_q.num_actions)
    policy_sarsa = extract_policy(Q_s, all_states, env_s.num_actions)
    policy_opt = generate_optimal_policy()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Optimal policy
    im1 = plot_policy_grid(policy_opt, {}, 'Optimal Policy\n(Value Iteration)', axes[0], env_q)
    
    # Q-Learning
    im2 = plot_policy_grid(policy_q, Q_q, 'Q-Learning Policy', axes[1], env_q)
    plt.colorbar(im2, ax=axes[1], label='Max Q-value')
    
    # SARSA
    im3 = plot_policy_grid(policy_sarsa, Q_s, 'SARSA Policy', axes[2], env_q)
    plt.colorbar(im3, ax=axes[2], label='Max Q-value')
    
    fig.suptitle('Policy Arrow Plots: Warehouse Navigation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('policies.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved policies.png")
    plt.close()


def generate_hyperparameter_sensitivity_image():
    """Generate hyperparameter sensitivity analysis."""
    print("Generating hyperparameter sensitivity analysis...")
    
    alphas = [0.01, 0.1, 0.5]
    rhos = [0.99, 0.995, 0.999]
    
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    
    for i, alpha in enumerate(alphas):
        for j, rho in enumerate(rhos):
            ax = axes[i, j]
            
            env = WarehouseEnv(seed=42)
            Q_q, rewards_q = q_learning(env, n_episodes=1000, alpha=alpha, gamma=0.99,
                                        epsilon_start=1.0, epsilon_decay=rho)
            
            env = WarehouseEnv(seed=42)
            Q_s, rewards_s = sarsa(env, n_episodes=1000, alpha=alpha, gamma=0.99,
                                   epsilon_start=1.0, epsilon_decay=rho)
            
            window = 50
            q_avg = rolling_avg(rewards_q, window)
            s_avg = rolling_avg(rewards_s, window)
            
            episodes = np.arange(len(q_avg)) + window // 2
            
            ax.plot(episodes, q_avg, label='Q-Learning', linewidth=2, alpha=0.8, color='#1f77b4')
            ax.plot(episodes, s_avg, label='SARSA', linewidth=2, alpha=0.8, color='#ff7f0e')
            ax.set_title(f'α={alpha}, ρ={rho}', fontsize=10, fontweight='bold')
            ax.set_xlabel('Episode', fontsize=9)
            ax.set_ylabel('Total Reward', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=8)
            
            if i == 0 and j == 0:
                ax.legend(fontsize=9, loc='lower right')
    
    fig.suptitle('Hyperparameter Sensitivity Analysis\nLearning Rate (α) and Exploration Decay (ρ)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('hyperparameter_sensitivity.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved hyperparameter_sensitivity.png")
    plt.close()


def generate_q_values_heatmap():
    """Generate Q-values heatmaps."""
    print("Generating Q-values heatmaps...")
    
    env_q = WarehouseEnv(seed=42)
    Q_q, _ = q_learning(env_q, n_episodes=1000, alpha=0.1, gamma=0.99,
                        epsilon_start=1.0, epsilon_decay=0.995)
    
    env_s = WarehouseEnv(seed=42)
    Q_s, _ = sarsa(env_s, n_episodes=1000, alpha=0.1, gamma=0.99,
                   epsilon_start=1.0, epsilon_decay=0.995)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Q-Learning Q-values
    Q_q_matrix = np.zeros((16, 4))
    for s in range(16):
        for a in range(4):
            Q_q_matrix[s, a] = Q_q.get((s, a), 0.0)
    
    im1 = axes[0].imshow(Q_q_matrix, cmap='RdYlGn', aspect='auto')
    axes[0].set_xlabel('Action (0=N, 1=E, 2=S, 3=W)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('State', fontsize=11, fontweight='bold')
    axes[0].set_title('Q-Learning Q-Values', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='Q-value')
    
    # SARSA Q-values
    Q_s_matrix = np.zeros((16, 4))
    for s in range(16):
        for a in range(4):
            Q_s_matrix[s, a] = Q_s.get((s, a), 0.0)
    
    im2 = axes[1].imshow(Q_s_matrix, cmap='RdYlGn', aspect='auto')
    axes[1].set_xlabel('Action (0=N, 1=E, 2=S, 3=W)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('State', fontsize=11, fontweight='bold')
    axes[1].set_title('SARSA Q-Values', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='Q-value')
    
    fig.suptitle('Q-Value Heatmaps: State-Action Values', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('qvalues_heatmap.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved qvalues_heatmap.png")
    plt.close()


def generate_policy_agreement_chart():
    """Generate policy agreement analysis."""
    print("Generating policy agreement analysis...")
    
    # Train agents
    env_q = WarehouseEnv(seed=42)
    Q_q, _ = q_learning(env_q, n_episodes=1000, alpha=0.1, gamma=0.99,
                        epsilon_start=1.0, epsilon_decay=0.995)
    
    env_s = WarehouseEnv(seed=42)
    Q_s, _ = sarsa(env_s, n_episodes=1000, alpha=0.1, gamma=0.99,
                   epsilon_start=1.0, epsilon_decay=0.995)
    
    all_states = env_q.get_all_states()
    policy_q = extract_policy(Q_q, all_states, env_q.num_actions)
    policy_sarsa = extract_policy(Q_s, all_states, env_s.num_actions)
    policy_opt = generate_optimal_policy()
    
    # Calculate agreements
    def count_matches(p1, p2):
        all_states = set(p1.keys()) & set(p2.keys())
        return sum(1 for s in all_states if p1[s] == p2[s]), len(all_states)
    
    matches_q_opt, total = count_matches(policy_q, policy_opt)
    matches_s_opt, _ = count_matches(policy_sarsa, policy_opt)
    matches_q_s, _ = count_matches(policy_q, policy_sarsa)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['Q-Learning vs\nOptimal', 'SARSA vs\nOptimal', 'Q-Learning vs\nSARSA']
    matches = [matches_q_opt, matches_s_opt, matches_q_s]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    bars = ax.bar(categories, matches, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('Number of Matching States', fontsize=12, fontweight='bold')
    ax.set_title('Policy Agreement Analysis', fontsize=13, fontweight='bold')
    ax.set_ylim(0, total + 1)
    ax.axhline(y=total, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Perfect agreement')
    
    for bar, match in zip(bars, matches):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}/{total}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_yticks(range(0, total + 2))
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig('policy_agreement.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved policy_agreement.png")
    plt.close()


if __name__ == '__main__':
    print("Generating all visualization images...")
    print("=" * 70)
    
    rewards_q, rewards_sarsa = generate_learning_curves_image()
    generate_policies_image(rewards_q, rewards_sarsa)
    generate_hyperparameter_sensitivity_image()
    generate_q_values_heatmap()
    generate_policy_agreement_chart()
    
    print("=" * 70)
    print("✓ All images generated successfully!")
    print("\nGenerated files:")
    print("  - learning_curves.png")
    print("  - policies.png")
    print("  - hyperparameter_sensitivity.png")
    print("  - qvalues_heatmap.png")
    print("  - policy_agreement.png")
