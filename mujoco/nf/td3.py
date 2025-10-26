import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from gymnasium import make
from collections import deque
import random
import copy
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from nf import NormalizingFlow
import math

# Hyperparameters
BATCH_SIZE = 256
GAMMA = 0.99
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
BUFFER_SIZE = int(1e6)
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
EXPLORATION_NOISE = 0.1
#MAX_EPISODES = 1000
MAX_STEPS = 1000
WARMUP_STEPS = int(1e4) # Changes according to the environment, 1e3 or 1e4
MAX_TOTAL_STEPS = int(1e6)
TEST_FREQ = int(5e3)
VIDEO_FREQ = int(5e4)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(0)

# Replay Buffer
class ReplayBuffer:
    def __init__(self, max_size):
        self.buffer = deque(maxlen=max_size)
    
    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = torch.FloatTensor(np.array([x[0] for x in batch])).to(device)
        actions = torch.FloatTensor(np.array([x[1] for x in batch])).to(device)
        rewards = torch.FloatTensor(np.array([x[2] for x in batch])).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array([x[3] for x in batch])).to(device)
        dones = torch.FloatTensor(np.array([x[4] for x in batch])).unsqueeze(1).to(device)
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


# Critic Network (two Q-functions)
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1 architecture
        self.fc1 = nn.Linear(state_dim + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)
        
        # Q2 architecture
        self.fc4 = nn.Linear(state_dim + action_dim, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 1)
        
    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        
        q1 = F.relu(self.fc1(sa))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)
        
        q2 = F.relu(self.fc4(sa))
        q2 = F.relu(self.fc5(q2))
        q2 = self.fc6(q2)
        
        return q1, q2
    
    def Q1(self, state, action):
        sa = torch.cat([state, action], dim=1)
        q1 = F.relu(self.fc1(sa))
        q1 = F.relu(self.fc2(q1))
        q1 = self.fc3(q1)
        return q1

# TD3 Algorithm
class TD3:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = NormalizingFlow(n_flows=4, input_dim=action_dim, hidden_dim=128, conditional_dim=state_dim).to(device) 
        # n_flows = 8, ho provato con 4
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

        '''self.init_alpha = 1.0
        self.log_alpha = nn.Parameter(torch.tensor(math.log(self.init_alpha), dtype=torch.float32)) # learnable
        self.optimizer_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.target_entropy = -action_dim'''

        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.max_action = max_action
        self.total_it = 0

        self.policy_noise = POLICY_NOISE * self.max_action
        self.noise_clip = NOISE_CLIP * self.max_action
        self.exploration_noise = EXPLORATION_NOISE * self.max_action
        
    def select_action(self, state, noise=True):
        z = torch.randn(1, self.action_dim).to(device)
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        action, _ = self.actor(z, state, reverse=True)
        #z, _ = self.actor(action, state)
        action = action.cpu().data.numpy().flatten()
        if noise:
            action = (action + np.random.normal(0, self.exploration_noise, size=self.action_dim)).clip(
                -self.max_action, self.max_action)
        return action
    
    def train(self, replay_buffer):
        self.total_it += 1
        
        # Sample from replay buffer
        state, action, reward, next_state, done = replay_buffer.sample(BATCH_SIZE)
        
        with torch.no_grad():
            # Select action according to target policy and add noise
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            z = torch.randn(BATCH_SIZE, self.action_dim).to(device)
            next_action, _ = self.actor_target(z, next_state, reverse=True) # z -> a'
            z, _ = self.actor_target(next_action, next_state)
            next_action = (next_action + noise).clamp(-self.max_action, self.max_action)
            
            # Compute target Q values
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * GAMMA * target_Q
        
        # Get current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)
        
        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        '''# Compute log probability and action
        z = torch.randn(BATCH_SIZE, self.action_dim).to(device)
        action, _ = self.actor(z, state, reverse=True)
        z, log_det = self.actor(action, state)
        log_prob = self.actor.log_prob(z, log_det)

        # Compute alpha
        alpha = torch.exp(self.log_alpha)

        # Update alpha
        alpha_loss = -(alpha * (log_prob + self.target_entropy).detach()).mean()
        self.optimizer_alpha.zero_grad()
        alpha_loss.backward()'''
        
        # Delayed policy updates
        if self.total_it % POLICY_FREQ == 0:

            # Compute actor loss
            z = torch.randn(BATCH_SIZE, self.action_dim).to(device)
            action, _ = self.actor(z, state, reverse=True)
            #z, _ = self.actor(action, state)
            #log_prob = self.actor.log_prob(z, log_det)
            actor_loss = (-self.critic.Q1(state, action)).mean()
            
            # Optimize actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Update target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
            
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
    
    def save(self, filename):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }, filename)
    
    def load(self, filename):
        checkpoint = torch.load(filename)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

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

# Test
def test_td3(actor, action_dim, env_name, video_dir, total_steps, max_steps=1000):
    env = gym.make(env_name, render_mode="rgb_array")
    if total_steps % VIDEO_FREQ == 0:
        env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_{(total_steps+1) // VIDEO_FREQ}", episode_trigger=lambda ep: ep == 0)
    #state, _ = env.reset()
    #done = np.zeros(1, dtype=bool)
    all_entropies = []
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
            z = torch.randn(1, action_dim).to(device)  # Sample from a standard normal distribution
            action, log_det = actor(z, state, reverse=True)  # z -> a
            log_prob = actor.log_prob(z, log_det)  # Compute log probability of the action
            entropies.append(-log_prob.item()) # Store entropy
            action = action.squeeze(0).detach().cpu().numpy()  # Convert actions to numpy array for the environment step
            #print(action)
            next_state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated | truncated
            #done = truncated
            state = next_state
        returns.append(np.sum(rewards))
        all_entropies.append(np.mean(entropies))
    print(f"Test terminated with average return: {np.mean(returns)}")
    env.close() 
    return np.mean(returns), np.std(returns), np.mean(all_entropies)


# Training loop
def train_td3(env, state_dim, action_dim, max_action, env_name, video_dir, model_dir):
    replay_buffer = ReplayBuffer(BUFFER_SIZE)
    td3 = TD3(state_dim, action_dim, max_action)


    mean_returns = [0.0]
    std_returns = [0.0]

    mean_entropies = [0.0]
    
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
            total_steps += 1 # increment total number of steps
            #done = truncated
            
            # Store transition in replay buffer
            replay_buffer.add(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            
            # Train after warmup period
            if total_steps >= WARMUP_STEPS and len(replay_buffer) > BATCH_SIZE:
                td3.train(replay_buffer)
            
            # Test periodically
            if total_steps % TEST_FREQ == 0:
                mean_return, std_return, mean_entropy = test_td3(td3.actor, action_dim, env_name, video_dir, total_steps)
                mean_returns.append(mean_return)
                std_returns.append(std_return)
                mean_entropies.append(mean_entropy)
                #td3.save(f"./mujoco/models/ant/model_1/td3_ep_{episode}.pth")

            if done:
                break
        
        episode_rewards.append(episode_reward)
        print(f"Episode: {episode+1}, Reward: {episode_reward:.2f}, Total Steps: {total_steps}")
        
        # Save model periodically
        '''if (episode+1) % 5000 == 0:
            discounted_mean_return, discounted_std_return, mean_return, std_return = test_td3(td3.actor, action_dim, "./mujoco/video_mujoco/hopper", episode)
            discounted_mean_returns.append(discounted_mean_return)
            discounted_std_returns.append(discounted_std_return)
            mean_returns.append(mean_return)
            std_returns.append(std_return)
            td3.save(f"./mujoco/models/hopper/td3_hopper_ep{episode}.pth")'''
    
    # Save final model
    td3.save(f"{model_dir}/td3_final.pth")
    return np.array(mean_returns), np.array(std_returns), np.array(mean_entropies)