import gymnasium as gym
import matplotlib.pyplot as plt
from maze_env.sac import train_sac
import numpy as np


if __name__ == "__main__":
    num_envs = 128
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=num_envs, render_mode="rgb_array")
    mean_returns, std_returns, mean_entropies = train_sac(env)
    env.close()

    
    timesteps = np.arange(0, len(mean_returns) * 5, 5)

    # Plot discounted mean entropy
    plt.plot(timesteps, mean_entropies, label="Average Entropy", color='blue')


    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Entropy")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    #plt.savefig("./maze_env/images/sac/entropies_16.png")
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
    #plt.savefig("./maze_env/images/sac/returns_sac_new_16.png")
    plt.close()