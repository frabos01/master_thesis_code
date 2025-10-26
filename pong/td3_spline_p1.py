from __future__ import annotations
import math
import random
from dataclasses import dataclass
from typing import Tuple, Optional

import gymnasium as gym
from pong_env_3 import ContinuousPongEnv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nf_spline_3 import ConditionalNeuralSplineFlow
import matplotlib.pyplot as plt
from maddpg_spline import Agent as Agent_MADDPG

from gymnasium.wrappers import RecordVideo
import os

torch.manual_seed(0)

AGENT_IDX = 1 # which agent to train (0 or 1)

VIDEO_FREQ = int(5000)
TEST_FREQ = int(5000)

video_dir = "./videos_train/player1_best_response"
os.makedirs(video_dir, exist_ok=True)

model_dir = "./models_train/player1_best_response"
os.makedirs(model_dir, exist_ok=True)

adversary_actor_model_dir = "./models_train/maddpg_spline/actor0.pth" # Adversary actor pretrained model directory
adversary_actor_target_model_dir = "./models_train/maddpg_spline/actor0_target.pth" # Adversary actor target pretrained model directory

device =  torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
#  Utilities
# ==========================

def to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    return torch.tensor(x, dtype=torch.float32, device=device)


@dataclass
class TD3Config:
    gamma: float = 0.99
    tau: float = 0.005  # target smoothing
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 300_000
    start_steps: int = 500 # steps of random play before training
    train_every: int = 1
    updates_per_step: int = 1
    policy_delay: int = 2  # update actors every N critic updates (TD3-style)
    target_noise_std: float = 0.1  # optional smoothing on target actions
    target_noise_clip: float = 0.2
    twin_critics: bool = True  # enable MATD3-style twin critics
    action_dim: int = 1
    obs_dim: int = 6
    device: str = "cuda"
    deterministic_eval: bool = True


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int, device: str):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)  # both agents
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        obs = torch.tensor(self.obs[idx], device=self.device)
        next_obs = torch.tensor(self.next_obs[idx], device=self.device)
        actions = torch.tensor(self.actions[idx], device=self.device)
        rewards = torch.tensor(self.rewards[idx], device=self.device)
        dones = torch.tensor(self.dones[idx], device=self.device)
        return obs, actions, rewards, next_obs, dones


class FlowActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = 1):
        super().__init__()
        assert action_dim == 1, "This NF actor is set up for 1D actions per your spec."
        self.flow = ConditionalNeuralSplineFlow()
        self.obs_dim = obs_dim

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """obs: [B, obs_dim] -> actions: [B, action_dim] in [-1,1]"""
        self.eval()
        B = obs.shape[0]
        if deterministic:
            z = torch.zeros((B, 1), device=obs.device)
        else:
            z = torch.randn((B, 1), device=obs.device)
            #z = Uniform(-1.0, 1.0).sample((B,1)).to(device)
        a, _ = self.flow.inverse(z, obs)
        return torch.clamp(a, -1.0, 1.0)

    def sample_and_logprob(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action and return log-prob under the policy; both with gradients.
        Returns a: [B,1] in [-1,1], logp: [B]
        """
        B = obs.shape[0]
        z = torch.randn((B, 1), device=obs.device)
        #z = Uniform(-1.0, 1.0).sample((B,1)).to(device)
        a, _ = self.flow.inverse(z, obs)  # a: [B,1], ldj: [B]
        logp = self.flow.log_prob(z, obs)   # [B]
        return torch.clamp(a, -1.0, 1.0), logp


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim_total: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim_total, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class Agent:
    def __init__(self, obs_dim: int, action_dim: int, lr_actor: float, lr_critic: float,
                 twin_critics: bool, device: str):
        self.device = device

        self.actor = FlowActor(obs_dim, action_dim).to(device)
        self.actor_target = FlowActor(obs_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)

        action_dim_total = action_dim
        self.critic1 = Critic(obs_dim, action_dim_total).to(device)
        self.critic1_target = Critic(obs_dim, action_dim_total).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=lr_critic)

        self.twin = twin_critics
        if twin_critics:
            self.critic2 = Critic(obs_dim, action_dim_total).to(device)
            self.critic2_target = Critic(obs_dim, action_dim_total).to(device)
            self.critic2_target.load_state_dict(self.critic2.state_dict())
            self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=lr_critic)

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> float:
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor.act(o, deterministic=deterministic)
        return a.squeeze(0).squeeze(0).cpu().numpy().item()


class TD3_p1:
    def __init__(self, obs_dim: int, action_dim: int = 2, config: Optional[TD3Config] = None, device: Optional[str] = None):
        self.cfg = config or TD3Config(obs_dim=obs_dim, action_dim=action_dim)
        if device is not None:
            self.cfg.device = device
        self.device = self.cfg.device

        self.adversary_agent = Agent_MADDPG(obs_dim, action_dim, self.cfg.actor_lr, self.cfg.critic_lr, True, self.device)
        #self.adversary_agent.actor_target.load_state_dict(torch.load(f"{adversary_actor_target_model_dir}", map_location=self.device, weights_only=True))

        self.agent = Agent(obs_dim, action_dim, self.cfg.actor_lr, self.cfg.critic_lr, self.cfg.twin_critics, self.device)

        self.buffer = ReplayBuffer(obs_dim, action_dim, self.cfg.buffer_size, self.device)
        self.total_updates = 0

    @staticmethod
    def soft_update(net: nn.Module, target: nn.Module, tau: float):
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.mul_(1 - tau).add_(tau * p.data)

    def _critic_target(self, next_obs: torch.Tensor, noise_std: float, noise_clip: float) -> torch.Tensor:
        # target actions from target actors + optional smoothing
        #a0 = self.adversary_agent.actor_target.act(next_obs, deterministic=False)
        a1 = self.agent.actor_target.act(next_obs, deterministic=False)
        if noise_std > 0.0:
            a1 = torch.clamp(a1 + torch.randn_like(a1) * noise_std, -1.0, 1.0)
        #a_all = torch.cat([a0, a1], dim=1) # both actions
        q1 = self.agent.critic1_target(next_obs, a1)
        if self.agent.twin:
            q2 = self.agent.critic2_target(next_obs, a1)
            q = torch.min(q1, q2)
        else:
            q = q1
        return q

    def update(self):
        if self.buffer.size < self.cfg.batch_size:
            return
        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.cfg.batch_size)

        # ===== Update critics for each agent =====
        with torch.no_grad():
            target_q = rewards + (1.0 - dones) * self.cfg.gamma \
                       * self._critic_target(next_obs, self.cfg.target_noise_std, self.cfg.target_noise_clip)

        # current Q estimates
        q1 = self.agent.critic1(obs, actions)
        critic1_loss = F.mse_loss(q1, target_q)
        self.agent.critic1_opt.zero_grad()
        critic1_loss.backward()
        self.agent.critic1_opt.step()

        if self.agent.twin:
            q2 = self.agent.critic2(obs, actions)
            critic2_loss = F.mse_loss(q2, target_q)
            self.agent.critic2_opt.zero_grad()
            critic2_loss.backward()
            self.agent.critic2_opt.step()

        # ===== Delayed policy update =====
        if self.total_updates % self.cfg.policy_delay == 0:
            # compute current actions from actors (agent i differentiable, others detached)
            # We update each agent's actor w.r.t. its Q_i.
            # current actions
            '''with torch.no_grad():
                a0, _ = self.adversary_agent.actor.sample_and_logprob(obs)'''
            a1, _ = self.agent.actor.sample_and_logprob(obs)  # stochastic with grad
            #a_all = torch.cat([a0, a1], dim=-1)
            q1_pi = self.agent.critic1(obs, a1)
            if self.agent.twin:
                q2_pi = self.agent.critic2(obs, a1)
                q_pi = torch.min(q1_pi, q2_pi)
            else:
                q_pi = q1_pi

                # Policy loss: maximize Q -> minimize -Q
                actor_loss = (-q_pi).mean()
                self.agent.actor_opt.zero_grad()
                actor_loss.backward()
                self.agent.actor_opt.step()

            # soft update targets
            self.soft_update(self.agent.actor, self.agent.actor_target, self.cfg.tau)
            self.soft_update(self.agent.critic1, self.agent.critic1_target, self.cfg.tau)
            if self.agent.twin:
                self.soft_update(self.agent.critic2, self.agent.critic2_target, self.cfg.tau)

        self.total_updates += 1

    def train_best_response_p1(self, env: gym.Env, total_steps: int = 200_000, copy: bool = False, render_every: int = 0, i: int = 0):

        self.adversary_agent.actor.load_state_dict(torch.load(f"{adversary_actor_model_dir}", map_location=self.device, weights_only=True))

        if copy:
            self.agent.actor.load_state_dict(torch.load(f"{model_dir}/actor1.pth", map_location=device, weights_only=True))
            self.agent.actor_target.load_state_dict(torch.load(f"{model_dir}/actor1_target.pth", map_location=device, weights_only=True))
            self.agent.actor_opt.load_state_dict(torch.load(f"./{model_dir}/actor1_opt.pth", map_location=device, weights_only=True))

            self.agent.critic1.load_state_dict(torch.load(f"{model_dir}/critic11.pth", map_location=device, weights_only=True))
            self.agent.critic1_target.load_state_dict(torch.load(f"{model_dir}/critic11_target.pth", map_location=device, weights_only=True))
            self.agent.critic1_opt.load_state_dict(torch.load(f"{model_dir}/critic11_opt.pth", map_location=device, weights_only=True))

            if self.agent.twin:
                self.agent.critic2.load_state_dict(torch.load(f"{model_dir}/critic21.pth", map_location=device, weights_only=True))
                self.agent.critic2_target.load_state_dict(torch.load(f"{model_dir}/critic21_target.pth", map_location=device, weights_only=True))
                self.agent.critic2_opt.load_state_dict(torch.load(f"{model_dir}/critic21_opt.pth", map_location=device, weights_only=True))


        obs, _ = env.reset()
        ep_steps = 0
        episode = 0

        test_returns_0 = [0.0]
        test_returns_1 = [0.0]

        for t in range(total_steps):
            
            if t < self.cfg.start_steps and i == 0:
                action_all = env.action_space.sample()
                a1 = np.array([action_all[1].item()], dtype=np.float32)
            else:
                o_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                a0 = self.adversary_agent.actor.act(o_t, deterministic=False)
                a1 = self.agent.actor.act(o_t, deterministic=False)
                action_all = np.array([a0.item(), a1.item()], dtype=np.float32)
                a1 = np.array([a1.item()], dtype=np.float32)

            next_obs, reward, terminated, truncated, _ = env.step(action_all)
            done = terminated or truncated
            reward = np.array([reward[AGENT_IDX]], dtype=np.float32)

            self.buffer.add(obs, a1, reward, next_obs, done) # only store action of player 1
            obs = next_obs
            ep_steps += 1

            # update
            if (t >= self.cfg.start_steps and t % self.cfg.train_every == 0) or i > 0:
                for _ in range(self.cfg.updates_per_step):
                    print(f"UPDATE: timestep {t}")
                    self.update()

            '''if render_every and (t % render_every == 0):
                try:
                    env.render()
                except Exception:
                    pass'''
            if (t % TEST_FREQ == 0) and (t > 0):
                test_return_0, test_return_1 = self.evaluate(t, video_dir=video_dir, i=i)
                test_returns_0.append(test_return_0)
                test_returns_1.append(test_return_1)
                # Save the models
                '''if ((t >= VIDEO_FREQ) and (t % VIDEO_FREQ == 0)):
                    torch.save(self.agent.actor.state_dict(), f"{model_dir}/actor1_{t // VIDEO_FREQ}.pth")'''
                #exit(0)

            if done:
                obs, _ = env.reset()
                ep_steps = 0
                episode += 1
        
        test_return_0, test_return_1 = self.evaluate(t+1, video_dir=video_dir, i=i)
        test_returns_0.append(test_return_0)
        test_returns_1.append(test_return_1)
        torch.save(self.agent.actor.state_dict(), f"{model_dir}/actor1.pth")
        torch.save(self.agent.actor_target.state_dict(), f"{model_dir}/actor1_target.pth")
        torch.save(self.agent.critic1.state_dict(), f"{model_dir}/critic11.pth")
        torch.save(self.agent.critic1_target.state_dict(), f"{model_dir}/critic11_target.pth")
        torch.save(self.agent.critic2.state_dict(), f"{model_dir}/critic21.pth")
        torch.save(self.agent.critic2_target.state_dict(), f"{model_dir}/critic21_target.pth")
        torch.save(self.agent.actor_opt.state_dict(), f"{model_dir}/actor1_opt.pth")
        torch.save(self.agent.critic1_opt.state_dict(), f"{model_dir}/critic11_opt.pth")
        torch.save(self.agent.critic2_opt.state_dict(), f"{model_dir}/critic21_opt.pth")
        return np.array(test_returns_0), np.array(test_returns_1)

    @torch.no_grad()
    def evaluate(self, total_steps, video_dir: str, num_episodes: int = 10, device: str = "cuda", i: int = 0):
        """
        Runs evaluation of two trained actors in ContinuousPongEnv with video recording.

        Args:
            actor0: FlowActor for agent 0
            actor1: FlowActor for agent 1
            video_dir: directory to save videos
            num_episodes: number of test episodes (default 10)
            device: "cuda" or "cpu"
        Returns:
            mean_return0, mean_return1
        """
        # Create environment wrapped with RecordVideo
        env = ContinuousPongEnv(render_mode="rgb_array")
        if total_steps % VIDEO_FREQ == 0:
            env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_td3_{2* i + (total_steps // VIDEO_FREQ)}", episode_trigger=lambda x: x % 5 == 0)
        
        returns0 = []
        returns1 = []

        for ep in range(num_episodes):
            random.seed(10*ep)
            np.random.seed(10*ep)
            torch.manual_seed(10*ep)

            obs, _ = env.reset(seed=10*ep)
            done = False
            ep_ret0, ep_ret1 = 0.0, 0.0
            t = 0

            while not done:
                s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)


                with torch.no_grad():
                    a0 = self.adversary_agent.actor.act(s_t).cpu().numpy().item()
                    a1 = self.agent.actor.act(s_t).cpu().numpy().item()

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
        print(f"Mean returns over {num_episodes} episodes -> Agent0: {mean_r0:.2f}, Agent1: {mean_r1:.2f}")
        return mean_r0, mean_r1

