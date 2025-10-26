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

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_envs = 128
# Create output directory for videos
video_dir = "./maze_env/videos_sac_original_3"

# Replay buffer
class ReplayBuffer:
    def __init__(self, capacity, num_envs):
        self.buffer = deque(maxlen=capacity)
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.num_envs = num_envs
    
    def push(self, state, action, reward, next_state, done):
        # Convert tensors to numpy arrays if they are tensors
        state = state.cpu().numpy() if torch.is_tensor(state) else state
        action = action.cpu().numpy() if torch.is_tensor(action) else action
        reward = reward.cpu().numpy() if torch.is_tensor(reward) else reward
        next_state = next_state.cpu().numpy() if torch.is_tensor(next_state) else next_state
        done = done.cpu().numpy() if torch.is_tensor(done) else done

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
class Q_Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=32):
        super(Q_Critic, self).__init__()
        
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
    
class V_Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=32):
        super(V_Critic, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, state):
        
        v = F.relu(self.fc1(state))
        v = F.relu(self.fc2(v))
        v = self.fc3(v) 
        
        return v

# SAC Agent
class SAC:
    def __init__(self, state_dim, action_dim, num_envs, gamma=0.99, tau=0.001, alpha=1e-5, lr=3e-4):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_envs = num_envs
        #self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        
        # Networks
        self.actor = NormalizingFlow().to(device)
        self.q_critic = Q_Critic(state_dim, action_dim).to(device)
        self.v_critic = V_Critic(state_dim).to(device)
        self.v_critic_target = V_Critic(state_dim).to(device)
        self.v_critic_target.load_state_dict(self.v_critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.q_critic_optimizer = optim.Adam(self.q_critic.parameters(), lr=1e-3)
        self.v_critic_optimizer = optim.Adam(self.v_critic.parameters(), lr=1e-3)
        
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
            #print("Ciao")
            target_value = self.v_critic_target(next_state)
            q_target = reward + (1 - done) * self.gamma * target_value
        
        # Update Q critic
        q1, q2 = self.q_critic(state, action)
        q_critic_loss = 0.5 * (F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target))
        
        self.q_critic_optimizer.zero_grad()
        q_critic_loss.backward()
        self.q_critic_optimizer.step()

        with torch.no_grad():
            min_q = torch.min(q1, q2).squeeze(1)
        
        z = torch.randn(action.shape[0], action.shape[1]).to(device)
        action, _ = self.actor.inverse(z, state) # z -> a
        z, log_det = self.actor.forward(action, state)  # a -> z
        log_prob = self.actor.log_prob(z, log_det)
        
        # Update V critic
        v = self.v_critic(state).squeeze(1)
        v_critic_loss = 0.5 * F.mse_loss(v, min_q - self.alpha * log_prob.detach())

        self.v_critic_optimizer.zero_grad()
        v_critic_loss.backward()
        self.v_critic_optimizer.step()

        # Update V critic target
        for param, target_param in zip(self.v_critic.parameters(), self.v_critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        # Update Actor
        actor_loss = (self.alpha * log_prob - min_q).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Write loss in a file
        '''with open("./maze_env/log_files/losses_sac.txt", "a") as f:
            f.write(f"Mean Actor Loss = {actor_loss.item():.4f}\n")'''
        
        print(f"Actor Loss: {actor_loss.item():.4f}, Q Critic Loss: {q_critic_loss.item():.4f}, V Critic Loss: {v_critic_loss.item():.4f}")

def compute_returns(rewards, gamma=0.99):
    """
    Compute discounted returns for a sequence of rewards.
    """
    returns = np.zeros_like(rewards) # Initialize returns array
    cumulative_return = np.zeros_like(rewards[0])  # Initialize cumulative return to zero
    for t in reversed(range(len(rewards))):
        cumulative_return = rewards[t] + gamma * cumulative_return
        returns[t] = cumulative_return
    return returns

def test_sac(actor, video_dir, episode, max_steps=1000):
    env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_sac_{episode+1}")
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
    env.close()

# Training loop example
def train_sac(env, max_episodes=500, max_steps=1000, batch_size=128):
    state_dim = 2
    action_dim = 2
    #max_action = float(env.action_space.high[0])
    
    agent = SAC(state_dim, action_dim, num_envs)
    replay_buffer = ReplayBuffer(int(1e6), num_envs)
    
    episode_returns = []
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        #episode_rewards = []
        print(f"EPISODE {episode+1}")
        
        for step in range(max_steps):
            
            #action = agent.select_action(state)
            z = torch.randn(num_envs, 2).to(device) 
            action, _ = agent.actor.inverse(z, state) # z -> a
            action = action.detach().cpu().numpy()
            #z, log_det = agent.actor.forward(action, next_state)  # a -> z
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated | truncated
            
            replay_buffer.push(state, action, reward, next_state, done)
            #episode_rewards.append(reward)
            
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
        
        #episode_returns.append(np.mean(compute_returns(episode_rewards)))
        #print(f"Episode {episode+1}, Return: {episode_returns[-1]}")

        # Test
        if (episode + 1) % 5 == 0:
            print("Test SAC")
            test_sac(agent.actor, video_dir, episode) # Test and record video of the simulation
    
    return
