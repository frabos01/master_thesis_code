import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from maze_env.nf import NormalizingFlow
import numpy as np
from collections import deque, namedtuple
import random
import os
import math

torch.manual_seed(0)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#num_envs = 256
# Create output directory for videos
video_dir = "./maze_env/videos_ppo_new_11"
os.makedirs(video_dir, exist_ok=True)

model_dir = "./maze_env/models/ppo_11"
os.makedirs(model_dir, exist_ok=True)

'''def test(actor, video_dir, episode, max_steps=1000):
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_ppo_{episode+1}")
    state, _ = env.reset()
    env.render() # Render the test environment
    done = np.zeros(1, dtype=bool)
    #t = 0
    while not np.all(done):
        #print(f"Step: {t}")
        state = torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
        z = torch.randn(1, 2).to(device)  # Sample from a standard normal distribution
        action, _ = actor.inverse(z, state)  # z -> a
        #action = 2 * normalized_action - 1
        action = action.detach().cpu().numpy()  # Convert actions to numpy array for the environment step
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        state = next_state
        #t+=1
    env.close()'''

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

def test(actor, video_dir, episode, max_steps=1000):
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_ppo_{episode+1}", episode_trigger=lambda ep: ep % 5 == 0)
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
        env.render() # Render the test environment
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

class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        super(ValueNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, state):
        
        v = F.relu(self.fc1(state))
        v = F.relu(self.fc2(v))
        v = self.fc3(v) 
        
        return v

class PPO:
    def __init__(self, env_name, num_envs=128, gamma=0.99, gae_lambda=0.95,
                 clip_epsilon=0.2, ppo_epochs=6, mini_batch_size=64,
                 value_coef=0.5, entropy_coef=0.05, lr=3e-4):
        
        # Create vectorized environment
        '''def make_env():
            env = gym.make(env_name)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            return env'''
        
        self.env = gym.make("VectorizedContinuousMaze-v0", num_envs=num_envs, render_mode="rgb_array")
        self.num_envs = num_envs
        state_dim = 2
        action_dim = 2
        
        # Initialize networks
        self.actor = NormalizingFlow().to(device)
        self.critic = ValueNetwork(state_dim).to(device)
        self.actor_optimizer = optim.Adam(list(self.actor.parameters()), lr=lr)
        self.critic_optimizer = optim.Adam(list(self.critic.parameters()), lr=1e-3)
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_episode_length = 1000
        #self.max_grad_norm = max_grad_norm
        
        # Storage
        self.states = torch.zeros((num_envs, state_dim)).to(device)
        self.actions = torch.zeros((num_envs, action_dim)).to(device)
        self.log_probs = torch.zeros((num_envs, 1)).to(device)
        self.rewards = torch.zeros((num_envs, 1)).to(device)
        self.dones = torch.zeros((num_envs, 1)).to(device)
        self.values = torch.zeros((num_envs, 1)).to(device)
        
    def collect_rollout(self, rollout_length):

        states = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        values = []

        # Initial state
        state, _ = self.env.reset()
        state = torch.FloatTensor(state).to(device)
        
        for _ in range(rollout_length):

            '''mask_done = torch.zeros(self.num_envs, 1).to(device)
            NO_ACTION = torch.zeros(self.num_envs, 2).to(device)'''

            with torch.no_grad():
                z = torch.randn(self.num_envs, 2).to(device)
                action, log_det = self.actor.inverse(z, state)
                #z, log_det = self.actor.forward(action, state)
                log_prob = self.actor.log_prob(z, log_det)
                value = self.critic(state)
            #action[mask_done] = NO_ACTION[mask_done] 
            next_state, reward, terminated, truncated, _ = self.env.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)

            #reward[mask_done.cpu().numpy()] = 0.0
            
            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(torch.FloatTensor(reward).unsqueeze(-1).to(device))
            dones.append(torch.FloatTensor(done).unsqueeze(-1).to(device))
            values.append(value)
            
            state = torch.FloatTensor(next_state).to(device)
            #mask_done = torch.FloatTensor(done).to(device)

            # Check if any environments are done
            if np.any(done):
                #print("Ciao")
                # Reset only the environments that are done
                state, _ = self.env.reset()
                state = torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
        
        # Calculate advantages and returns
        with torch.no_grad():
            #last_value = self.value_net(state)
            #values.append(last_value)
            #entropy_coef = torch.zeros(self.num_envs, 1).to(device)

            advantages = torch.zeros(rollout_length, self.num_envs, 1).to(device)
            returns = torch.zeros(rollout_length, self.num_envs, 1).to(device)
            gae = torch.zeros_like(rewards[0]).to(device)
            
            for t in reversed(range(len(rewards))):
                '''mask = (states[t][:, 0] >= -1.0) & (states[t][:, 0] <= 1.0) & (states[t][:, 1] >= -2.0) & (states[t][:, 1] <= 0.0)
                entropy_coef[mask] = 0.01
                entropy_coef[~mask] = self.entropy_coef'''
                
                if t == len(rewards) - 1:
                    delta = rewards[t] - values[t]
                else:
                    delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                advantages[t] = gae
                returns[t] = advantages[t] + values[t]
        
        # Concatenate all data
        states = torch.cat(states)
        actions = torch.cat(actions)
        log_probs = torch.cat(log_probs)
        returns = returns.view(-1)
        advantages = advantages.view(-1)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return states, actions, log_probs, returns, advantages
    
    def update(self, states, actions, log_probs_old, returns, advantages):
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0

        with torch.no_grad():
            entropy_coef = torch.zeros(self.mini_batch_size).to(device)
        
        batch_size = states.size(0)
        indices = np.arange(batch_size)
        
        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, batch_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                idx = indices[start:end]
                
                # Get mini-batch
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_log_probs_old = log_probs_old[idx]
                batch_returns = returns[idx]
                batch_advantages = advantages[idx]
                
                if np.random.rand() < 0.5:
                    # Randomly flip states
                    batch_states[:, 0] = -batch_states[:, 0]
                    # Randomly flip actions
                    batch_actions[:, 0] = -batch_actions[:, 0]

                
                # Calculate new log probs and values
                z, log_det = self.actor.forward(batch_actions, batch_states)
                log_probs_new = self.actor.log_prob(z, log_det)
                values = self.critic(batch_states)
                
                # Policy loss (PPO clip objective)
                ratio = (log_probs_new - batch_log_probs_old).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (MSE)
                value_loss = (values - batch_returns).pow(2).mean()
                
                # Entropy bonus
                # Entropy coefficient
                
                '''mask = (batch_states[:, 1] >= -3.5) & (batch_states[:, 1] <= -2.0)
                entropy_coef[mask] = 5.0
                entropy_coef[~mask] = self.entropy_coef'''
                
                #_, log_std = self.policy(batch_states)
                #entropy = batch_log_probs_old.mean()
                '''entropy = -log_probs_new.mean()
                entropy_loss = -self.entropy_coef * entropy'''
                entropy_loss = (self.entropy_coef * log_probs_new).mean()
                
                # Policy loss
                policy_loss = policy_loss + entropy_loss

                # Value loss
                value_loss = self.value_coef * value_loss
                
                # Gradient step
                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                self.critic_optimizer.step()
                
                # Accumulate losses for logging
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
        
        # Average losses
        avg_policy_loss = total_policy_loss / (self.ppo_epochs * (batch_size // self.mini_batch_size))
        avg_value_loss = total_value_loss / (self.ppo_epochs * (batch_size // self.mini_batch_size))
        avg_entropy_loss = total_entropy_loss / (self.ppo_epochs * (batch_size // self.mini_batch_size))
        
        return avg_policy_loss, avg_value_loss, avg_entropy_loss
    
    def train(self, total_timesteps, rollout_length=1024):
        num_updates = total_timesteps // (self.num_envs * rollout_length)
        #best_return = -math.inf
        mean_returns = [0.0]
        std_returns = [0.0]
        mean_entropies = [0.0]
        for update in range(num_updates):
            # Collect rollout
            states, actions, log_probs, returns, advantages = self.collect_rollout(rollout_length)
            
            # Update networks
            policy_loss, value_loss, entropy_loss = self.update(states, actions, log_probs, returns, advantages)

            with open("./maze_env/log_files/losses_ppo.txt", "a") as f:
                f.write(f"Episode {update+1}: Policy Loss = {policy_loss:.4f}\n")
            
            # Logging
            if (update+1) % 5 == 0:
                mean_return, std_return, mean_entropy = test(self.actor, video_dir, update) # Test and record video of the simulation
                mean_returns.append(mean_return)
                std_returns.append(std_return)
                mean_entropies.append(mean_entropy)

                '''if mean_return > best_return:
                    best_return = mean_return'''
                
                # Save the model
                torch.save(self.actor.state_dict(), f"{model_dir}/actor_model_{update+1}.pth")
                torch.save(self.critic.state_dict(), f"{model_dir}/critic_model_{update+1}.pth")

                print(f"Update {update+1}/{num_updates}:")
                #print(f"  Avg Return: {avg_return:.2f}")
                print(f"  Policy Loss: {policy_loss:.4f}")
                print(f"  Value Loss: {value_loss:.4f}")
                print(f"  Entropy Loss: {entropy_loss:.4f}")
                print("------------------------")
    
        return np.array(mean_returns), np.array(std_returns), np.array(mean_entropies)