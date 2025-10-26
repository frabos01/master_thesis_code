import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import gymnasium as gym
from pong_env_3 import ContinuousPongEnv
import numpy as np
from nf_spline_3 import ConditionalNeuralSplineFlow
import matplotlib.pyplot as plt
import os
from gymnasium.wrappers import RecordVideo
from maddpg_spline import MADDPG, MADDPGConfig
import argparse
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


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=20_000)
#parser.add_argument("--render", action="store_true")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--no-twin", action="store_true", help="Disable twin critics (pure MADDPG)")
args = parser.parse_args()
print(args.device)

cfg = MADDPGConfig(twin_critics=not args.no_twin, device=args.device)

env = ContinuousPongEnv(render_mode="rgb_array")
agents_MADDPG = MADDPG(obs_dim=6, action_dim=1, config=cfg)
'''actor = NormalizingFlow().to(device)
critic = V_Critic(state_dim=2).to(device)'''

'''actor.load_state_dict(torch.load("./maze_env/models/reinforce_7/actor_model_60.pth", map_location=device, weights_only=True))
critic.load_state_dict(torch.load("./maze_env/models/reinforce_7/critic_model_60.pth", map_location=device, weights_only=True))'''

agents_MADDPG.agents[0].actor.load_state_dict(torch.load("./models_train/maddpg_spline_EEE/actor0.pth", map_location=device, weights_only=True))
agents_MADDPG.agents[1].actor.load_state_dict(torch.load("./models_train/maddpg_spline_EEE/actor1.pth", map_location=device, weights_only=True))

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
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        a = agents_MADDPG.agents[1].actor.act(state_tensor)
        a = a.detach().cpu().numpy()
        actions.append(a)


env.close()

# Convert actions to numpy array
actions = np.array(actions).squeeze()

# Compute 1D KDE
kde = gaussian_kde(actions)

# Create grid for plotting
x = np.linspace(-1, 1, 200)
y = kde(x)  # Evaluate KDE

# Plot with Plotly
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=x, y=y,
    mode='lines',
    line=dict(color='blue')
    #name='Policy Density'
))

fig.update_layout(
    #title='1D Policy Distribution',
    xaxis_title='Action',
    yaxis_title='Density'
)

fig.write_html("./images_train/policy_agent1_NEW.html")