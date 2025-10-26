import gymnasium as gym
import matplotlib.pyplot as plt
from maze_env.ppo import PPO
import numpy as np

if __name__ == "__main__":
    num_envs = 128
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=num_envs, render_mode="rgb_array")
    ppo = PPO(env, num_envs=128)
    rollout_length = 1024
    mean_returns, std_returns, mean_entropies = ppo.train(total_timesteps=60*num_envs*rollout_length, rollout_length=rollout_length)
    #returns = train(env)
    env.close()
    
    timesteps = np.arange(0, len(mean_returns) * 5, 5) * rollout_length/1000

    # Plot discounted mean entropy
    plt.plot(timesteps, mean_entropies, label="Average Entropy", color='blue')


    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Entropy")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    #plt.savefig("./maze_env/images/ppo/entropies_11.png")
    plt.close()


    # Plot mean return
    plt.plot(timesteps, mean_returns, label="Average Return", color='blue')

    # Plot shaded area for ±2*std
    plt.fill_between(timesteps, mean_returns - 2*std_returns, mean_returns + 2*std_returns,
                    color='blue', alpha=0.2, label="±2 Std Dev")

    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Return")
    plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    #plt.savefig("./maze_env/images/ppo/returns_ppo_new_11.png")
    plt.close()