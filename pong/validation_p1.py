import gymnasium as gym
import numpy as np
import torch
from pong_env_3 import ContinuousPongEnv

from gymnasium.wrappers import RecordVideo
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

'''video_dir = "./videos_train/validation_p1_QQQ"
os.makedirs(video_dir, exist_ok=True)'''

def validate_p1(agent_1, agent_0, i, episodes=30):

    #video_dir = "./videos_train/validation_p1_QQQ"
    env = ContinuousPongEnv(render_mode="rgb_array")
    #env = RecordVideo(env, video_folder=video_dir, name_prefix=f"validation_p1_{i}", episode_trigger=lambda x: x % 5 == 0)


    returns0 = []
    returns1 = []

    for ep in range(episodes):
        '''random.seed(10*episode)
        np.random.seed(10*episode)
        torch.manual_seed(10*episode)'''

        obs, _ = env.reset(seed=10*ep+i)
        #env.render() # Render the test environment
        done = False
        ep_ret0, ep_ret1 = 0.0, 0.0
        t = 0

        while not done:
            s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            obs_0 = s_t
            obs_1 = s_t
            obs_1[:, [4, 5]] = obs_1[:, [5, 4]]


            with torch.no_grad():
                a0 = agent_0(obs_0).cpu().numpy().item()
                a1 = agent_1.act(obs_1).cpu().numpy().item()
                

            obs, reward, terminated, truncated, _ = env.step(np.array([a0, a1], dtype=np.float32))
            done = terminated or truncated

            ep_ret0 += reward[0]
            ep_ret1 += reward[1]

            t += 1

        returns0.append(ep_ret0)
        returns1.append(ep_ret1)
        print(f"Test Episode {ep+1}: R0={ep_ret0:.2f}, R1={ep_ret1:.2f}, Terminated after: {t} timesteps")

    env.close()
    mean_r0 = np.mean(returns0)
    mean_r1 = np.mean(returns1)
    print(f"Mean returns over {episodes} episodes -> Agent0: {mean_r0:.2f}, Agent1: {mean_r1:.2f}")
    return [mean_r0], [mean_r1]