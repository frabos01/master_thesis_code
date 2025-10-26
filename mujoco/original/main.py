import numpy as np
import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import matplotlib.pyplot as plt
import os
import random
from td3_original import TD3, ReplayBuffer


# Hyperparameters
BATCH_SIZE = 256
BUFFER_SIZE = int(1e6)
MAX_STEPS = 1000
WARMUP_STEPS = int(1e4) # Changes according to the environment
MAX_TOTAL_STEPS = int(1e6)
TEST_FREQ = int(5e3)
VIDEO_FREQ = int(5e4)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Test
def test_td3(actor, env_name, video_dir, total_steps, max_steps=1000):
    env = gym.make(env_name, render_mode="rgb_array")
    if total_steps % VIDEO_FREQ == 0:
        env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_{(total_steps+1) // VIDEO_FREQ}", episode_trigger=lambda ep: ep == 0)
    #state, _ = env.reset()
    #done = np.zeros(1, dtype=bool)
    
    returns = []

    for episode in range(10):
        # Set random seeds
        random.seed(10*episode)
        np.random.seed(10*episode)
        torch.manual_seed(10*episode)

        rewards = []
        entropies = []
        state, _ = env.reset(seed=10*episode)
        if total_steps % VIDEO_FREQ == 0:
            env.render() # Render the test environment
        done = np.zeros(1, dtype=bool)
        #i = 0
        #terminated = False
        while not done:
            #print(f"Step: {t}")
            state = torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
            state = state.unsqueeze(0)  # Add batch dimension
            action = actor(state)
            action = action.squeeze(0).detach().cpu().numpy()  # Convert actions to numpy array for the environment step
            #print(action)
            next_state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated | truncated
            #done = truncated
            state = next_state
        returns.append(np.sum(rewards))
    print(f"Test terminated with average return: {np.mean(returns)}")
    env.close() 
    return np.mean(returns), np.std(returns)


def train_td3(env, state_dim, action_dim, max_action, env_name, video_dir, model_dir):
    replay_buffer = ReplayBuffer(BUFFER_SIZE)
    td3 = TD3(state_dim, action_dim, max_action)

    mean_returns = [0.0]
    std_returns = [0.0]
    
    episode_rewards = []
    total_steps = 0
    episode = 0
    #for episode in range(MAX_EPISODES):
    while total_steps < MAX_TOTAL_STEPS:
        state, _ = env.reset()
        episode_reward = 0
        episode += 1
        for step in range(MAX_STEPS):
            
            # Select action with exploration noise during warmup
            if total_steps < WARMUP_STEPS:
                action = env.action_space.sample()
            else:
                action = td3.select_action(np.array(state))
            
            # Perform action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_steps += 1
            #done = truncated
            
            # Store transition in replay buffer
            replay_buffer.add(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            
            # Train after warmup period
            if total_steps >= WARMUP_STEPS and len(replay_buffer) > BATCH_SIZE:
                td3.train(replay_buffer)

            if total_steps % TEST_FREQ == 0:
                mean_return, std_return = test_td3(td3.actor, env_name, video_dir, total_steps)
                mean_returns.append(mean_return)
                std_returns.append(std_return)
                #td3.save(f"./mujoco/models/ant/model_1/td3_ep_{episode}.pth")
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        print(f"Episode: {episode+1}, Reward: {episode_reward:.2f}, Total Steps: {total_steps}")
    
    # Save final model
    td3.save(f"{model_dir}/td3_final.pth")
    return np.array(mean_returns), np.array(std_returns)

if __name__ == "__main__":

    os.environ["MUJOCO_GL"] = "egl"

    name = "humanoid"

    video_dir = f"./mujoco_original/video_mujoco_original/{name}/t1"
    os.makedirs(video_dir, exist_ok=True)

    model_dir = f"./mujoco_original/models_original/{name}/model_1"
    os.makedirs(model_dir, exist_ok=True)

    image_dir = f"./mujoco_original/images_original/{name}"
    os.makedirs(image_dir, exist_ok=True)

    env_name = "Humanoid-v5"

    with gym.make(env_name, render_mode="rgb_array") as env:
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        mean_returns, std_returns = train_td3(env, state_dim, action_dim, max_action=0.4, env_name=env_name, video_dir=video_dir, model_dir=model_dir)

    timesteps = np.arange(0, len(mean_returns)) * 0.005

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
    plt.savefig(f"{image_dir}/returns_1.png")
    plt.close()