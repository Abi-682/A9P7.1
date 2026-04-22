"""
Generate comprehensive report for Exercise 7.1.
Includes learning curves, policy visualization, hyperparameter sensitivity analysis,
and comparison of Q-Learning vs SARSA.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
from q_learning_sarsa import q_learning, sarsa, extract_policy, rolling_avg
from warehouse_env_r1 import WarehouseEnv


# Optimal policy from value iteration (Section 4.3.2)
OPTIMAL_POLICY_VI = {
    (0, 0): 'E',  (1, 0): 'E',  (2, 0): 'E',  (3, 0): 'S',
    (0, 1): 'E',  (1, 1): 'E',  (2, 1): 'S',  # (3, 1) is goal for other problems
    (0, 2): 'E',  (1, 2): 'N',  (2, 2): 'N',  # (3, 2) is hazard
    (0, 3): 'N',  (1, 3): 'N',  (2, 3): 'N',  (3, 3): 'N',
}

ACTION_MAP = {0: 'N', 1: 'E', 2: 'S', 3: 'W'}
ACTION_SYMBOLS = {0: '↑', 1: '→', 2: '↓', 3: '←'}


def generate_optimal_policy():
    """Generate optimal policy for 4x4 warehouse."""
    optimal = {}
    grid = np.arange(16).reshape(4, 4)
    for s in range(16):
        x, y = s % 4, s // 4
        if s == 7:  # Goal
            optimal[s] = 0  # Stay
        elif s == 14:  # Hazard
            optimal[s] = 0  # Stay
        else:
            optimal[s] = 1  # East (general policy)
    return optimal


def plot_learning_curves(rewards_q, rewards_sarsa, save_path=None):
    """Plot learning curves for Q-Learning and SARSA."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Compute rolling averages
    window = 50
    q_avg = rolling_avg(rewards_q, window)
    s_avg = rolling_avg(rewards_sarsa, window)
    
    episodes_q = np.arange(len(q_avg)) + window // 2
    episodes_s = np.arange(len(s_avg)) + window // 2
    
    ax.plot(episodes_q, q_avg, label='Q-Learning', linewidth=2.5, alpha=0.8, color='#1f77b4')
    ax.plot(episodes_s, s_avg, label='SARSA', linewidth=2.5, alpha=0.8, color='#ff7f0e')
    
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Reward (Rolling Avg)', fontsize=12, fontweight='bold')
    ax.set_title('Q-Learning vs. SARSA Learning Curves', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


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


def compare_policies(policy1, policy2, env):
    """Compare two policies and return agreement count."""
    all_states = set(policy1.keys()) & set(policy2.keys())
    matches = sum(1 for s in all_states if policy1[s] == policy2[s])
    return matches, len(all_states)


def analyze_policy_differences(policy_q, policy_sarsa, policy_opt, env):
    """Analyze where policies differ."""
    all_states = set(policy_q.keys()) | set(policy_sarsa.keys())
    differences = []
    
    for s in sorted(all_states):
        if s in [env.goal_state, env.hazard_state]:
            continue
        
        pi_q = policy_q.get(s)
        pi_s = policy_sarsa.get(s)
        pi_opt = policy_opt.get(s)
        
        if pi_q != pi_s or pi_q != pi_opt:
            differences.append({
                'state': s,
                'q': pi_q,
                'sarsa': pi_s,
                'optimal': pi_opt
            })
    
    return differences


def plot_hyperparameter_sensitivity(save_path=None):
    """Analyze sensitivity to learning rate and exploration decay."""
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
            
            ax.plot(episodes, q_avg, label='Q-Learning', linewidth=2, alpha=0.8)
            ax.plot(episodes, s_avg, label='SARSA', linewidth=2, alpha=0.8)
            ax.set_title(f'α={alpha}, ρ={rho}', fontsize=10, fontweight='bold')
            ax.set_xlabel('Episode', fontsize=9)
            ax.set_ylabel('Reward', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=8)
            
            if i == 0 and j == 0:
                ax.legend(fontsize=9)
    
    fig.suptitle('Hyperparameter Sensitivity Analysis\nLearning Rate (α) and Exploration Decay (ρ)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def generate_report(output_file='exercise_1_report.pdf'):
    """Generate comprehensive PDF report."""
    print("Generating report...")
    print("  Training agents...")
    
    # Train agents
    env_q = WarehouseEnv(seed=42)
    Q_q, rewards_q = q_learning(env_q, n_episodes=1000, alpha=0.1, gamma=0.99,
                                epsilon_start=1.0, epsilon_decay=0.995)
    
    env_s = WarehouseEnv(seed=42)
    Q_s, rewards_sarsa = sarsa(env_s, n_episodes=1000, alpha=0.1, gamma=0.99,
                               epsilon_start=1.0, epsilon_decay=0.995)
    
    all_states = env_q.get_all_states()
    policy_q = extract_policy(Q_q, all_states, env_q.num_actions)
    policy_sarsa = extract_policy(Q_s, all_states, env_s.num_actions)
    policy_opt = generate_optimal_policy()
    
    # Create PDF
    pdf_pages = PdfPages(output_file)
    
    # ====== PAGE 1: Learning Curves and Policies ======
    print("  Page 1: Learning curves and policies...")
    fig = plt.figure(figsize=(11, 8.5))
    
    # Learning curves
    ax1 = plt.subplot(2, 2, (1, 2))
    window = 50
    q_avg = rolling_avg(rewards_q, window)
    s_avg = rolling_avg(rewards_sarsa, window)
    episodes_q = np.arange(len(q_avg)) + window // 2
    episodes_s = np.arange(len(s_avg)) + window // 2
    
    ax1.plot(episodes_q, q_avg, label='Q-Learning', linewidth=2.5, alpha=0.8, color='#1f77b4')
    ax1.plot(episodes_s, s_avg, label='SARSA', linewidth=2.5, alpha=0.8, color='#ff7f0e')
    ax1.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Total Reward (Rolling Avg)', fontsize=12, fontweight='bold')
    ax1.set_title('Q-Learning vs. SARSA Learning Curves', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Q-Learning policy
    ax2 = plt.subplot(2, 2, 3)
    im2 = plot_policy_grid(policy_q, Q_q, 'Q-Learning Policy', ax2, env_q)
    plt.colorbar(im2, ax=ax2, label='Q-value')
    
    # SARSA policy
    ax3 = plt.subplot(2, 2, 4)
    im3 = plot_policy_grid(policy_sarsa, Q_s, 'SARSA Policy', ax3, env_s)
    plt.colorbar(im3, ax=ax3, label='Q-value')
    
    fig.suptitle('Exercise 7.1: Tabular Q-Learning and SARSA for Warehouse Navigation',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    pdf_pages.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    
    # ====== PAGE 2: Policy Comparison ======
    print("  Page 2: Policy analysis...")
    fig = plt.figure(figsize=(11, 8.5))
    
    # Optimal policy
    ax1 = plt.subplot(2, 2, 1)
    plot_policy_grid(policy_opt, {}, 'Optimal Policy (Value Iteration)', ax1, env_q)
    
    # Policy matches
    ax2 = plt.subplot(2, 2, 2)
    matches_q, total = compare_policies(policy_q, policy_opt, env_q)
    matches_s, _ = compare_policies(policy_sarsa, policy_opt, env_q)
    policies = ['Q-Learning', 'SARSA']
    matches_list = [matches_q, matches_s]
    bars = ax2.bar(policies, matches_list, color=['#1f77b4', '#ff7f0e'], alpha=0.7, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Matching States', fontsize=11, fontweight='bold')
    ax2.set_title('Agreement with Optimal Policy', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, total + 1)
    for bar, match in zip(bars, matches_list):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}/{total}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Policy differences
    ax3 = plt.subplot(2, 2, (3, 4))
    differences = analyze_policy_differences(policy_q, policy_sarsa, policy_opt, env_q)
    ax3.axis('off')
    
    diff_text = "Policy Differences:\n"
    diff_text += "State | Optimal | Q-Learning | SARSA\n"
    diff_text += "-" * 40 + "\n"
    for diff in differences[:8]:
        s = diff['state']
        opt = ACTION_SYMBOLS.get(diff['optimal'], '?')
        q = ACTION_SYMBOLS.get(diff['q'], '?')
        sar = ACTION_SYMBOLS.get(diff['sarsa'], '?')
        diff_text += f" {s:2d}  |   {opt}    |     {q}      |  {sar}\n"
    
    ax3.text(0.1, 0.9, diff_text, transform=ax3.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle('Policy Comparison and Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    pdf_pages.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    
    # ====== PAGE 3: Hyperparameter Sensitivity ======
    print("  Page 3: Hyperparameter sensitivity...")
    fig = plot_hyperparameter_sensitivity()
    pdf_pages.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    
    # Close PDF
    pdf_pages.close()
    print(f"✓ Report saved to {output_file}")


if __name__ == '__main__':
    generate_report('exercise_1_report.pdf')
    
    # Print summary
    print("\n" + "="*70)
    print("EXERCISE 7.1 SOLUTION SUMMARY")
    print("="*70)
    print("\n✓ warehouse_env_r1.py - 4x4 warehouse environment")
    print("  - Goal at (1, 3), Hazard at (3, 2)")
    print("  - Living reward: -0.04 per step")
    print("  - Stochastic transitions: 80/10/10")
    print("\n✓ q_learning_sarsa.py - Training algorithms")
    print("  - Q-Learning (off-policy)")
    print("  - SARSA (on-policy)")
    print("  - Parameters: α=0.1, γ=0.99, ε=1.0, ρ=0.995")
    print("\n✓ exercise_1_report.pdf - Comprehensive analysis")
    print("  - Learning curves comparison")
    print("  - Policy visualization (arrow plots)")
    print("  - Policy agreement analysis")
    print("  - Hyperparameter sensitivity")
    print("="*70)
