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
import plotly.graph_objects as go
from scipy.stats import gaussian_kde


 # Set the seed and create the environment
'''np.random.seed(9)
random.seed(9)
torch.manual_seed(9)'''


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


state_dim = 2
action_dim = 2
env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")

#agent = PPO(env, 1)
agent = SAC(action_dim, state_dim, 1)
'''actor = NormalizingFlow().to(device)
critic = V_Critic(state_dim=2).to(device)'''

'''actor.load_state_dict(torch.load("./maze_env/models/reinforce_7/actor_model_60.pth", map_location=device, weights_only=True))
critic.load_state_dict(torch.load("./maze_env/models/reinforce_7/critic_model_60.pth", map_location=device, weights_only=True))'''

agent.actor.load_state_dict(torch.load("./maze_env/models/sac_new_16/actor_model_60.pth", map_location=device, weights_only=True))
agent.critic.load_state_dict(torch.load("./maze_env/models/sac_new_16/critic_model_60.pth", map_location=device, weights_only=True))

'''agent.actor.load_state_dict(torch.load("./maze_env/models/ppo_8/actor_model_60.pth", map_location=device, weights_only=True))
agent.critic.load_state_dict(torch.load("./maze_env/models/ppo_8/critic_model_60.pth", map_location=device, weights_only=True))'''

num_samples = int(1e4)
actions = []

'''env = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
env = RecordVideo(
        env,
        video_folder=video_dir,
        name_prefix=f"goal_1_",
        episode_trigger=lambda ep: True  # Record every episode
    )'''
with torch.no_grad():
    for i in range(num_samples):
        print(f"Sample: {i+1}/{num_samples}")
        state, _ = env.reset()
        state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
        z = torch.randn(1, 2).to(device)
        action, _ = agent.actor.inverse(z, state_tensor)
        action = action.detach().cpu().numpy()
        actions.append(action)


env.close()

actions = np.array(actions) # Convert to numpy array
actions = np.squeeze(actions, axis=1)

# Compute KDE
kde = gaussian_kde(actions.T)  # Transpose to shape (2, num_samples)

# Create grid for plotting
x = np.linspace(-1, 1, 100)
y = np.linspace(-1, 1, 100)
X, Y = np.meshgrid(x, y)
grid = np.vstack([X.ravel(), Y.ravel()])

# Evaluate KDE on grid
Z = kde(grid).reshape(X.shape)

# Plot with Plotly
fig = go.Figure(data=[go.Surface(z=Z, x=X, y=Y, colorscale='Viridis')])
fig.update_layout(
    title='Policy at the intersection',
    scene=dict(
        xaxis_title='Action X',
        yaxis_title='Action Y',
        zaxis_title='Policy'
    )
)

fig.write_html("./maze_env/images/sac/sac_16_0_-2.html")