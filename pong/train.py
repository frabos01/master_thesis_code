import gymnasium as gym
from pong_env_3 import ContinuousPongEnv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nf_spline_3 import ConditionalNeuralSplineFlow
import matplotlib.pyplot as plt
import os
from gymnasium.wrappers import RecordVideo
from maddpg_spline import MADDPG, MADDPGConfig
from matd3_gaussian import Actor
from validation_p0 import validate_p0
from validation_p1 import validate_p1
import argparse


if __name__ == "__main__":
    
    image_dir_training = "./images_train/training"
    os.makedirs(image_dir_training, exist_ok=True)

    image_dir_validation = "./images_train/validation"
    os.makedirs(image_dir_validation, exist_ok=True)

    image_dir_br = "./images_train/br"
    os.makedirs(image_dir_br, exist_ok=True)

    model_dir = "./models_train/maddpg_spline_AAA"
    os.makedirs(model_dir, exist_ok=True)

    #returns_0_training = [0.0]
    returns_0_validation = [-1.0]

    #returns_1_training = [0.0]
    returns_1_validation = [-1.0]

    returns_best_response_0 = [1.0]
    returns_best_response_1 = [1.0]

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

    agent_0_best_response = Actor(obs_dim=6, action_dim=1).to(args.device)
    agent_1_best_response = Actor(obs_dim=6, action_dim=1).to(args.device)

    #agent_0_best_response.load_state_dict(torch.load("./models_train/matd3_gaussian_t2/actor0.pth", map_location=args.device, weights_only=True))
    agent_0_best_response.load_state_dict(torch.load("./models_train/matd3_gaussian_t4/actor0.pth", map_location=args.device, weights_only=True))
    agent_1_best_response.load_state_dict(torch.load("./models_train/matd3_gaussian_t4/actor1.pth", map_location=args.device, weights_only=True))

    '''parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000)
    #parser.add_argument("--render", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-twin", action="store_true", help="Disable twin critics")
    args = parser.parse_args()'''
    
    #cfg = TD3Config(twin_critics=not args.no_twin, device=args.device)

    #agent_0_best_response = TD3_p0(obs_dim=6, action_dim=1, config=cfg)

    #agent_1_best_response = TD3_p1(obs_dim=6, action_dim=1, config=cfg)


    copy = False
    for i in range(100):

        # Training

        returns_0, returns_1 = agents_MADDPG.train_env(env, total_steps=10_000, render_every=0, i=i, copy=copy)
        '''returns_0_training.extend(returns_0)
        returns_1_training.extend(returns_1)'''


        # Validation

        agents_MADDPG.agents[0].actor.load_state_dict(torch.load(f"{model_dir}/actor0.pth", map_location=args.device, weights_only=True))
        agents_MADDPG.agents[1].actor.load_state_dict(torch.load(f"{model_dir}/actor1.pth", map_location=args.device, weights_only=True))

        # Agent 0 freezed, Agent 1 BR
        returns_0, returns_1 = validate_p0(agents_MADDPG.agents[0].actor, agent_1_best_response, i)
        returns_0_validation.extend(returns_0)
        returns_best_response_1.extend(returns_1)

        # Agent 0 BR, Agent 1 freezed
        returns_0, returns_1 = validate_p1(agents_MADDPG.agents[1].actor, agent_0_best_response, i)
        returns_best_response_0.extend(returns_0)
        returns_1_validation.extend(returns_1)

        copy = True


# Training

    #timesteps = np.arange(0, len(returns_0_validation) * 10, 10)

    '''# Plot mean return Player 0
    plt.plot(timesteps, returns_0_training, label="Average Return", color='red', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_training}/returns_p0_training_F3.png")
    plt.close()

    # Plot mean return Player 1
    plt.plot(timesteps, returns_1_training, label="Average Return", color='blue', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_training}/returns_p1_training_F3.png")
    plt.close()'''


# Validation

    timesteps = np.arange(0, len(returns_0_validation)) * 0.01

    # Plot mean return Player 0
    plt.plot(timesteps, returns_0_validation, label="Average Return", color='red', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_validation}/returns_p0_validation_AAA.png")
    plt.close()


    # Plot mean return Player 1
    plt.plot(timesteps, returns_1_validation, label="Average Return", color='blue', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_validation}/returns_p1_validation_AAA.png")
    plt.close()


    # Best Response

    #timesteps = np.arange(0, len(returns_0_validation) * 10, 10)

    # Plot mean return Player 0
    plt.plot(timesteps, returns_best_response_0, label="Average Return", color='red', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_br}/returns_p0_br_AAA.png")
    plt.close()

    # Plot mean return Player 1
    plt.plot(timesteps, returns_best_response_1, label="Average Return", color='blue', marker='o')

    # Labels and legend
    plt.xlabel("Timesteps (1e6)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{image_dir_br}/returns_p1_br_AAA.png")
    plt.close()

