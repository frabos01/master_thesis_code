import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import matplotlib.pyplot as plt
from td3 import train_td3
import numpy as np
import os


if __name__ == "__main__":

    os.environ["MUJOCO_GL"] = "egl"

    video_dir = "./mujoco/video_mujoco/halfcheetah/t_K=4"
    os.makedirs(video_dir, exist_ok=True)

    model_dir = "./mujoco/models/halfcheetah/model_K=4"
    os.makedirs(model_dir, exist_ok=True)

    image_dir = "./mujoco/images/halfcheetah"
    os.makedirs(image_dir, exist_ok=True)

    # Create environment with render_mode set
    #env = gym.make("HalfCheetah-v5", render_mode="rgb_array")

    # Wrap with RecordVideo
    #env = RecordVideo(env, video_dir, episode_trigger=lambda ep: True)
    env_name = "HalfCheetah-v5"

    with gym.make("HalfCheetah-v5", render_mode="rgb_array") as env:
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        mean_returns, std_returns, mean_entropies = train_td3(env, state_dim, action_dim, max_action=1.0, env_name=env_name, video_dir=video_dir, model_dir=model_dir)


    '''state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    mean_returns, std_returns = train_td3(env, state_dim, action_dim, max_action=1.0)
    env.close()'''

    
    timesteps = np.arange(0, len(mean_returns)) * 0.005


    # Plot discounted mean return
    plt.plot(timesteps, mean_entropies, label="Average Entropy", color='blue')


    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Entropy")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir}/entropies_K=4.png")
    plt.close()


    # Plot mean return
    plt.plot(timesteps, mean_returns, label="Average Return", color='blue')

    # Plot shaded area for ±2*std
    plt.fill_between(timesteps, mean_returns - std_returns / 2.0, mean_returns + std_returns / 2.0,
                    color='blue', alpha=0.2, label="± Half Std Dev")

    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir}/returns_K=4.png")
    plt.close()