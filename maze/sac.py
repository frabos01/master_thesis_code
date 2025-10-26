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
import math
import os

torch.manual_seed(0)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_envs = 128
# Create output directory for videos
video_dir = "./maze_env/videos_sac_23"
os.makedirs(video_dir, exist_ok=True)

model_dir = "./maze_env/models/sac_new_16"
os.makedirs(model_dir, exist_ok=True)

# Replay buffer
class ReplayBuffer:
    def __init__(self, capacity, num_envs):
        self.buffer = deque(maxlen=capacity)
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.num_envs = num_envs
    
    def push(self, state, action, reward, next_state, done):
        # Convert tensors to numpy arrays if they are tensors
        '''state = state.cpu().numpy() if torch.is_tensor(state) else state
        action = action.cpu().numpy() if torch.is_tensor(action) else action
        reward = reward.cpu().numpy() if torch.is_tensor(reward) else reward
        next_state = next_state.cpu().numpy() if torch.is_tensor(next_state) else next_state
        done = done.cpu().numpy() if torch.is_tensor(done) else done'''

        """Save a transition"""
        for i in range(self.num_envs):
            self.buffer.append(self.experience(state[i], action[i], reward[i], next_state[i], done[i]))

        '''e = self.experience(state, action, reward, next_state, done)
        self.buffer.append(e)'''

    
    def sample(self, batch_size):
        experiences = random.sample(self.buffer, batch_size)
        batch = self.experience(*zip(*experiences))
        
        '''states = torch.FloatTensor(np.vstack([e.state for e in experiences])).to(device)
        actions = torch.FloatTensor(np.vstack([e.action for e in experiences])).to(device)
        rewards = torch.FloatTensor(np.vstack([e.reward for e in experiences])).to(device)
        next_states = torch.FloatTensor(np.vstack([e.next_state for e in experiences])).to(device)
        dones = torch.FloatTensor(np.vstack([e.done for e in experiences]).astype(np.uint8)).to(device)'''

        states = torch.FloatTensor(np.array(batch.state)).to(device)
        actions = torch.FloatTensor(np.array(batch.action)).to(device)
        rewards = torch.FloatTensor(np.array(batch.reward)).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(device)
        dones = torch.FloatTensor(np.array(batch.done)).unsqueeze(1).to(device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


# Critic Network
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        
        # Q1 architecture
        self.fc1_q1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2_q1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3_q1 = nn.Linear(hidden_dim, 1)
        
        # Q2 architecture
        self.fc1_q2 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2_q2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3_q2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        
        q1 = F.relu(self.fc1_q1(sa))
        q1 = F.relu(self.fc2_q1(q1))
        q1 = self.fc3_q1(q1)
        
        q2 = F.relu(self.fc1_q2(sa))
        q2 = F.relu(self.fc2_q2(q2))
        q2 = self.fc3_q2(q2)
        
        return q1, q2

# SAC Agent
class SAC:
    def __init__(self, state_dim, action_dim, num_envs, gamma=0.99, tau=0.001, alpha=3.0, lr=3e-4):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_envs = num_envs
        #self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        
        # Networks
        self.actor = NormalizingFlow().to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)
        
        # Temperature (alpha) tuning
        '''self.target_entropy = torch.tensor([-action_dim], dtype=torch.float32, device=device)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        #self.log_alpha = torch.log(torch.tensor(self.alpha, requires_grad=True, device=device))
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)'''
    
    '''def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).to(device).unsqueeze(0)
        if evaluate:
            action, _ = self.actor(state)
        else:
            action, _ = self.actor(state)
        return action.detach().cpu().numpy()[0]'''
    
    def update_parameters(self, batch):
        state, action, reward, next_state, done = batch
        
        with torch.no_grad():
            '''alpha = self.alpha * torch.ones_like(reward, device=device)
            mask = (next_state[:, 1] < -3.0) & (next_state[:, 1] > 0.0)
            alpha[mask] = 1.0'''
            #print("Ciao")
            z = torch.randn(action.shape[0], action.shape[1]).to(device) 
            next_action, _ = self.actor.inverse(z, next_state) # z -> a
            z, log_det = self.actor.forward(next_action, next_state)  # a -> z
            next_log_prob = self.actor.log_prob(z, log_det)  # Calculate log probabilities of the actions
            q1_next_target, q2_next_target = self.critic_target(next_state, next_action)
            min_q_next_target = torch.min(q1_next_target, q2_next_target) - self.alpha * next_log_prob.unsqueeze(1)
            next_q_value = reward + (1 - done) * self.gamma * min_q_next_target
        
        # Update critic
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, next_q_value) + F.mse_loss(q2, next_q_value)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Update actor
        '''with torch.no_grad():
            alpha = self.alpha * torch.ones_like(reward, device=device)
            mask = (state[:, 1] < -3.0) & (state[:, 1] > 0.0)
            alpha[mask] = 1.0'''
        z = torch.randn(action.shape[0], action.shape[1]).to(device)
        new_action, _ = self.actor.inverse(z, state) # z -> a
        z, log_det = self.actor.forward(new_action, state)  # a -> z
        log_prob = self.actor.log_prob(z, log_det) 
        #new_action, log_prob = self.actor(state)
        q1_new, q2_new = self.critic(state, new_action)
        min_q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_prob.unsqueeze(1) - min_q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update alpha
        #print(self.log_alpha.item())
        '''alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        self.alpha = self.log_alpha.exp()'''
        #print(self.alpha)'''
        

        # Write loss in a file
        '''with open("./maze_env/log_files/losses_sac.txt", "a") as f:
            f.write(f"Mean Actor Loss = {actor_loss.item():.4f}\n")'''
        
        #print(f"Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}, Alpha Loss: {alpha_loss.item():.4f}")
        #print(f"Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}")
        # Update target networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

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

def test_sac(actor, video_dir, ep):
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_sac_{ep+1}", episode_trigger=lambda ep: ep % 5 == 0)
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

# Goal state
def is_goal_state(state):
    """
    Check if the state is a goal state.
    """
    return state[:, 1] > 10.5  # Check if y-coordinate is greater than 10.5

# Flip state for relabling
def flip_state(state):
    """
    Flip the state horizontally for goal relabeling.
    """
    flipped_state = state.copy()
    flipped_state[:, 0] = -flipped_state[:, 0]  # Flip x-coordinate
    return flipped_state

def flip_action(action):
    """
    Flip the action horizontally for goal relabeling.
    """
    flipped_action = action.copy()
    flipped_action[:, 0] = -flipped_action[:, 0]  # Flip x-coordinate
    return flipped_action

# Training loop example
def train_sac(env, max_episodes=60, max_steps=1000, batch_size=256):
    state_dim = 2
    action_dim = 2
    #max_action = float(env.action_space.high[0])
    
    agent = SAC(state_dim, action_dim, num_envs)
    replay_buffer = ReplayBuffer(int(1e6), num_envs)
    
    mean_returns = [0.0]
    std_returns = [0.0]
    mean_entropies = [0.0]
    #best_return = -math.inf
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        #episode_reward = 0
        print(f"EPISODE {episode+1}")
        
        for _ in range(max_steps):
            
            #action = agent.select_action(state)
            z = torch.randn(num_envs, 2).to(device) 
            action, _ = agent.actor.inverse(z, state) # z -> a
            action = action.detach().cpu().numpy()
            #z, log_det = agent.actor.forward(action, next_state)  # a -> z
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            state = state.cpu().numpy()

            # Relabling
            '''mask_x = (state[:, 0] >= -10.0) & (state[:, 0] <= 10.0)
            mask_y = (state[:, 1] >= -2.0) & (state[:, 1] <= 0.0)'''
            #mask_pos = (state[:, 1] >= -3.0) & (next_state[:, 1] >= -3.0)
            #mask_state =  np.random.rand(state.shape[0]) < 0.5  # 50% chance to relabel
            if np.random.rand() < 0.5:
                #mask_pos = (state[:, 1] >= -3.0) & (next_state[:, 1] >= -3.0)
                state = flip_state(state)  # Mirror the current state
                next_state = flip_state(next_state)  # Mirror the next state
                action = flip_action(action) # Mirror the action
        
            replay_buffer.push(state, action, reward, next_state, done)
            #episode_reward += reward
            
            if len(replay_buffer) > batch_size:
                batch = replay_buffer.sample(batch_size)
                agent.update_parameters(batch)
            
            '''if done:
                break'''
                
            state = next_state
            state = torch.FloatTensor(state).to(device)

            # Check if any environment is done
            if np.any(done):
                # Reset only the environments that are done
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
        
        #episode_returns.append(np.mean(compute_returns(episode_reward)))
        #print(f"Episode {episode+1}, Return: {episode_returns[-1]}")

        # Test
        if (episode + 1) % 5 == 0:
            print("Test SAC")
            mean_return, std_return, mean_entropy = test_sac(agent.actor, video_dir, episode) # Test and record video of the simulation
            mean_returns.append(mean_return)
            std_returns.append(std_return)
            mean_entropies.append(mean_entropy)
            print(f"Mean Return: {mean_return:.2f}")
            '''if mean_return > best_return:
                best_return = mean_return'''
                
            # Save the model
            torch.save(agent.actor.state_dict(), f"{model_dir}/actor_model_{episode+1}.pth")
            torch.save(agent.critic.state_dict(), f"{model_dir}/critic_model_{episode+1}.pth")
    
    return np.array(mean_returns), np.array(std_returns), np.array(mean_entropies)
