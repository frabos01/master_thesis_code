import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from maze_env.nf import NormalizingFlow
from maze_env.critic import V_Critic
from maze_env.sac_2 import SAC
from maze_env.ppo import PPO
import numpy as np
import os
import random
import matplotlib.pyplot as plt

def compute_return(rewards, gamma=0.99):
    """
    Compute discounted returns for a sequence of rewards.
    """
    #returns = 0 # Initialize returns array
    cumulative_return = 0  # Initialize cumulative return to zero
    for t in reversed(range(len(rewards))):
        cumulative_return = rewards[t] + gamma * cumulative_return
        #returns[t] = cumulative_return
    return cumulative_return

def test(actor):
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    #state, _ = env.reset()
    #done = np.zeros(1, dtype=bool)
    returns = []
    all_entropies = []

    for episode in range(10):
        # Set random seeds
        #env.seed(episode)
        random.seed(10*episode)
        np.random.seed(10*episode)
        torch.manual_seed(10*episode)

        rewards = []
        entropies = []
        state, _ = env.reset(seed=10*episode)
        done = np.zeros(1, dtype=bool)
        while not np.all(done):
            #print(f"Step: {t}")
            state = torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
            z = torch.randn(1, 2).to(device)  # Sample from a standard normal distribution
            action, log_det = actor.inverse(z, state)  # z -> a
            log_prob = actor.log_prob(z, log_det)  # Compute log probability of the action
            entropies.append(-log_prob.item()) # Store entropy
            action = action.detach().cpu().numpy()  # Convert actions to numpy array for the environment step
            next_state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated | truncated
            state = next_state
            
        cumulative_reward = compute_return(rewards)
        returns.append(cumulative_reward)
        all_entropies.append(np.mean(entropies))

    env.close()
    return np.mean(returns), np.std(returns), np.mean(all_entropies)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state_dim = 2
    action_dim = 2
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    
    mean_entropies = [0.0]
    mean_returns = [0.0]
    std_returns = [0.0]

    agent = PPO(env, 1)
    #agent = SAC(action_dim, state_dim, 1)
    #actor = NormalizingFlow().to(device)
    #critic = V_Critic(state_dim=2).to(device)

    for i in range(5, 65, 5):
        print(f"TEST: {i // 5}")

        # LOAD
        agent.actor.load_state_dict(torch.load(f"./maze_env/models/ppo_8/actor_model_{i}.pth", map_location=device, weights_only=True))
        agent.critic.load_state_dict(torch.load(f"./maze_env/models/ppo_8/critic_model_{i}.pth", map_location=device, weights_only=True))

        # TEST
        mean_return, std_return, entropy = test(agent.actor)
        print(f"Mean Return: {mean_return:.2f}, Std Return: {std_return:.2f}, Mean Entropy: {entropy:.2f}")
        
        mean_returns.append(mean_return)
        std_returns.append(std_return)
        mean_entropies.append(entropy)
    
    
    rollout_length = 1024
    timesteps = np.arange(0, len(mean_returns) * 5, 5) * rollout_length/1000
    #timesteps = np.arange(0, len(mean_returns) * 5, 5)

    mean_returns = np.array(mean_returns)
    std_returns = np.array(std_returns)
    mean_entropies = np.array(mean_entropies)

    # Plot discounted mean entropy
    plt.plot(timesteps, mean_entropies, label="Average Entropy", color='blue')


    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Entropy")
    plt.legend()
    plt.grid(True)
    plt.savefig("./maze_env/images/ppo/ENTROPIES_FINAL.png")
    plt.close()


    # Plot mean return
    plt.plot(timesteps, mean_returns, label="Average Return", color='blue')

    # Plot shaded area for ±2*std
    plt.fill_between(timesteps, mean_returns - 2*std_returns, mean_returns + 2*std_returns,
                    color='blue', alpha=0.2, label="±2 Std Dev")

    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig("./maze_env/images/ppo/RETURNS_FINAL.png")
    plt.close()


    
