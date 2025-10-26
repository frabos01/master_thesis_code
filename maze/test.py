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

if __name__ == "__main__":
    #print(mujoco.__version__)
    # Load a simple model (e.g., Humanoid)
    # Create output directory
    '''os.environ["MUJOCO_GL"] = "egl"
    video_dir = "./video_mujoco"
    os.makedirs(video_dir, exist_ok=True)

    # Create environment with render_mode set
    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")

    # Wrap with RecordVideo
    env = RecordVideo(env, video_dir, episode_trigger=lambda ep: True)

    obs, _ = env.reset()
    done = False
    step = 0

    while not done and step < 500:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        done = terminated or truncated
        step += 1

    env.close()

    exit(0)'''
    # Set the seed and create the environment
    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    '''video_dir = "./videos_test_sac_new_2"
    os.makedirs(video_dir, exist_ok=True)'''

    state_dim = 2
    action_dim = 2
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    '''env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=f"prova",
            episode_trigger=lambda ep: True  # Record every episode
        )'''
    #agent = PPO(env, 1)
    agent = SAC(action_dim, state_dim, 1)
    #actor = NormalizingFlow().to(device)
    #critic = V_Critic(state_dim=2).to(device)


    agent.actor.load_state_dict(torch.load("./maze_env/models/sac_new_15/actor_model_60.pth", map_location=device, weights_only=True))
    agent.critic.load_state_dict(torch.load("./maze_env/models/sac_new_15/critic_model_60.pth", map_location=device, weights_only=True))

    num_episodes = int(1e3)
    goal_sx = np.array([[-11.0, 11.0]])
    goal_dx = np.array([[11.0, 11.0]])
    dx = 0
    sx = 0
    reached = 0
    '''env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=f"goal_1_",
            episode_trigger=lambda ep: True  # Record every episode
        )'''

    for episode in range(num_episodes):
        print(f"Episode: {episode + 1}")

        # Create a new environment with video recording for each episode
        #env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
        

        state, _ = env.reset()
        #env.render()
        done = np.zeros(1, dtype=bool)

        while not np.all(done):
            state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
            z = torch.randn(1, 2).to(device)
            action, _ = agent.actor.inverse(z, state_tensor)
            action = action.detach().cpu().numpy()
            next_state, reward, terminated, truncated, _ = env.step(action)
            #print(reward)
            done = terminated | truncated
            state = next_state
            if done:
                if terminated[0]:
                    reached += 1
                distance_sx = np.linalg.norm(state - goal_sx)
                distance_dx = np.linalg.norm(state - goal_dx)
                if distance_sx < distance_dx:
                    sx += 1
                else:
                    dx += 1

    env.close()
 
    # histograms
    plt.bar(['Sx', 'Dx'], [sx, dx])
    plt.xlabel('Goal')
    plt.ylabel('Count')
    plt.title('Goal Achievement Counts')
    plt.savefig("./maze_env/images/sac/dx_sx_sac_15_60.png")
    plt.close()

    '''plt.bar(["Reached"], [reached])
    plt.savefig("./maze_env/images/sac/reached_2.png")
    plt.close()'''
