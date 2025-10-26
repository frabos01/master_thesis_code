import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from gymnasium.vector import SyncVectorEnv
from maze_env.nf import NormalizingFlow
from maze_env.critic import V_Critic
from maze_env.critic import Q_Critic
import numpy as np
import torch
import matplotlib.pyplot as plt
import copy
import os
import random

torch.manual_seed(0)

# Define the trigger function for recording
def video_trigger(episode_id):
    return (episode_id+1) % 5 == 0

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
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"test_{episode+1}", episode_trigger=lambda ep: ep % 5 == 0)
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

def entropy_computation(states, actor, num_envs, batch_size=128):
    #entropies = []
    #for i in range(num_envs):
        #state_i = states[i].expand(batch_size, 2)
    z = torch.randn(num_envs*batch_size, 2).to(device)
    states = states.repeat_interleave(batch_size, dim=0)
    actions, _ = actor.inverse(z, states)
    z, log_det = actor.forward(actions, states)
    log_prob = actor.log_prob(z, log_det)
    log_prob = log_prob.view(num_envs, batch_size)
    entropy = -torch.mean(log_prob, dim=1)
    #entropies.append(entropy.item())
    return entropy

# Soft update function
'''def soft_update_target_network(value_net, target_net, tau=0.001):
    for param, target_param in zip(value_net.parameters(), target_net.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)'''


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    actor = NormalizingFlow().to(device)  # Initialize the model and move it to the device
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)  # Optimizer for the actor
    v_critic = V_Critic(state_dim=2).to(device)
    #q_critic = Q_Critic(state_dim=2, action_dim=2).to(device)  # Initialize the critic and move it to the device
    #critic_target = copy.deepcopy(critic).to(device)  # Create a target critic for soft updates
    #critic_target.eval()  # Set target critic to evaluation mode
    v_critic_optimizer = torch.optim.Adam(v_critic.parameters(), lr=1e-3)  # Optimizer for the critic
    #q_critic_optimizer = torch.optim.Adam(q_critic.parameters(), lr=1e-3)  # Optimizer for the critic

    v_critic_target = copy.deepcopy(v_critic).to(device)  # Create a target critic for soft updates
    v_critic_target.eval()  # Set target critic to evaluation mode
    v_critic_target.load_state_dict(v_critic.state_dict())

    # Create the vectorized environment with parallel instances
    num_envs = 128

    # Create output directory for videos
    video_dir = "./maze_env/videos_reinforce_new_9"
    os.makedirs(video_dir, exist_ok=True)

    model_dir = "./maze_env/models/reinforce_9"
    os.makedirs(model_dir, exist_ok=True)

    env = gym.make("VectorizedContinuousMaze-v0", num_envs=num_envs, render_mode="rgb_array")  # Create the environment with the specified number of environments

    # Wrap the environment with RecordVideo
    #env = RecordVideo(env, video_dir, episode_trigger=video_trigger)

    # Environment for test
    '''env_test = gym.make("VectorizedContinuousMaze-v0", num_envs=1, render_mode="rgb_array")
    env_test = RecordVideo(env_test, video_dir)'''

    #NO_ACTION = np.zeros((2), dtype=np.float64)

    num_episodes = 60  # Number of episodes to run
    max_steps = 1000  # Maximum steps per episode

    mean_actor_losses = []  # List to store mean actor losse for each episode
    mean_v_critic_losses = []  # List to store mean v critic losses for each episode
    #mean_q_critic_losses = []  # List to store mean q critic losses for each episode

    best_loss = float('inf')  # Initialize best loss to infinity

    gamma = 0.99  # Discount factor for rewards
    tau = 0.001 # Soft update factor for the critic
    alpha = torch.ones([num_envs], dtype=float).to(device) * 0.01 # Entropy coefficient

    mean_returns = [0.0]
    std_returns = [0.0]
    mean_entropies = [0.0]

    for ep in range(num_episodes):  # Run episodes
        # Reset all environments
        states, _ = env.reset()  # state shape will be (num_envs, 2)

        states = torch.tensor(states, dtype=torch.float32).to(device)  # Convert state to tensor and move to device

        # Initialize dones array
        dones = np.zeros(num_envs, dtype=bool)

        rewards_list = []
        #log_probs = []
        actor_losses = []  # Reset actor losses for the new episode
        v_critic_losses = []  # Reset v critic losses for the new episode
        #q_critic_losses = []  # Reset q critic losses for the new episode

        t = 0  # Initialize time step
        #while not np.all(dones):
        print(f"Episode: {ep+1}")
        # Run until all environments are done
        while not np.all(dones):
        
            #print(t)
            t+=1

            # Check if any environments are done
            if np.any(dones):
                #print("Ciao")
                # Reset only the environments that are done
                states, _ = env.reset()
                states = torch.tensor(states, dtype=torch.float32).to(device)  # Convert state to tensor and move to device
            
            dones = np.zeros(num_envs, dtype=bool)  # Reset dones for the new step
            
            # Sample actions for all environments
            #new_actions = np.array([env.action_space.sample() for _ in range(num_envs)])
            #new_actions = np.array(env.action_space.sample())

            z = torch.randn(num_envs, 2).to(device)  # Sample from a standard normal distribution
            actions, _ = actor.inverse(z, states)  # z -> a
            #actions = torch.clamp(actions, min=-0.99, max=0.99)

            z, log_det = actor.forward(actions, states)  # a -> z
            #print(log_det1 - log_det)
            #print(log_det1)
            #print(log_det.shape)
            #exit(0)
            log_prob = actor.log_prob(z, log_det)  # Calculate log probabilities of the actions
            '''if log_prob.isnan().any():
                print("log prob NaN")
                exit(0)
            if log_prob.isinf().any():
                print("log prob inf")
                exit(0)'''

            #actions = torch.clamp(actions, min=-1.0, max=1.0)
            '''if ep > 0:
               print(actions[0])'''
            

            values = v_critic(states).squeeze(1) # Get current value estimate
            #print(f"Value: {values[0].item()}")
            #q_value = q_critic(state, actions).squeeze(1) # Get current q value estimate
            

            #log_prob = torch.clamp(log_prob, min=-10.0, max=10.0)  # Reasonable bounds
            #print(f"Log probability of actions: {log_prob}")
            
            #new_actions = new_actions.detach().cpu().numpy()  # Convert to numpy array
            #print(f"New actions: {new_actions[0]}")
            #new_actions = np.clip(new_actions, -1, 1)  # Ensure actions are within the valid range
            # Use new actions only for environments that are not done
            #actions = np.where(dones[:, None], NO_ACTION, new_actions)
            '''if(ep + 1) % 5 == 0:
                print(f"TIMESTEP {t}, Actions: {actions}")'''
            #print(f"Actions: {actions[0]}")

            dones = torch.tensor(dones, dtype=torch.bool).to(device)  # Convert dones to tensor and move to device
            #log_prob = torch.where(dones, torch.tensor(0.0, dtype=torch.float32).to(device), log_prob)  # Set log_prob to 0 for done environments
            #dones = dones.detach().cpu().numpy()  # Convert dones back to numpy array for the environment step

            actions = actions.detach().cpu().numpy()  # Convert actions to numpy array for the environment step
            #print(f"Action 0: {actions[0]}")
            # Step through all environments
            next_states, rewards, terminated, truncated, _ = env.step(actions)


            #reward[dones] = 0.0 # No reward for already done environments
            #print(f"TIMESTEP {t}, Reward: {reward[0]}")

            #dones = torch.tensor(dones, dtype=torch.bool).to(device)  # Convert dones to tensor and move to device

            rewards = torch.tensor(rewards, dtype=torch.float32).to(device)  # Convert rewards to tensor and move to device
            #reward = torch.where(dones, torch.tensor(0.0, dtype=torch.float32).to(device), reward)  # Set reward to 0 for done environments
            
            terminated = torch.tensor(terminated, dtype=torch.bool).to(device)  # Convert terminated to tensor and move to device
            truncated = torch.tensor(truncated, dtype=torch.bool).to(device)  # Convert truncated to tensor and move to device

            # Update dones (either terminated or truncated)
            dones = terminated | truncated

            '''if(ep == 1):
                print(terminated)
                print(truncated)
                print(dones)
                exit(0)'''
            #dones = torch.tensor(dones, dtype=torch.bool).to(device)  # Convert dones to tensor and move to device
            
            next_states = torch.tensor(next_states, dtype=torch.float32).to(device)  # Convert next_state to tensor and move to device
            next_values = v_critic_target(next_states).squeeze(1)


            # Calculate TD error
            dones = dones.to(dtype=torch.float32)  # Convert dones to float tensor
            with torch.no_grad():
                target_values = rewards + gamma * next_values * (1.0 - dones)
                td_error = target_values - values
            #print(td_error)

            # Collect rewards
            rewards_list.append(rewards)

            '''# Collect log probabilities
            log_probs.append(log_prob)'''
        
            # V critic update
            v_critic_loss = torch.mean(torch.square(values - target_values)) # MSE loss
            v_critic_optimizer.zero_grad()
            v_critic_loss.backward()
            v_critic_optimizer.step()
            v_critic_losses.append(v_critic_loss.item())


            # Actor update

            # Policy gradient loss: -E[δ * log π(a|s)]
            '''policy_grad_loss = -torch.mean(td_error * log_prob)
    
            # Entropy bonus: -E[α * log π(a|s)] (maximize entropy = minimize -H)
            entropy = entropy_computation(states, actor, num_envs, batch_size=128)
            entropy_loss = -alpha * torch.mean(entropy)
            
            # Total actor loss
            actor_loss = policy_grad_loss + entropy_loss'''

            alpha[(states[:, 0] >= -0.5) & (states[:, 0] <= 0.5) & (states[:, 1] >= -2.5) & (states[:, 1] <= -1.5)] = 25.0

            actor_loss = -torch.mean((td_error - alpha) * log_prob) # Actor loss using TD(0)-based advantage
            #print(f"TIMESTEP {t}, Actor Loss: {actor_loss:.4f}, Critic Loss: {critic_loss:.4f}")
            
            '''if actor_loss.isnan().any():
                print(f"Actor loss is NaN, timestep {t}")
                with open("./maze_env/log_files/losses.txt", "a") as f:
                    f.write(f"Actor loss is NaN, timestep {t}, TD error {td_error.isnan().any()}, Log Probs {log_prob.isnan().any()}, Reward {rewards.isnan().any()}\n")
                exit(0)'''

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            actor_losses.append(actor_loss.item())
            
            # Apply weight clipping to actor
            '''with torch.no_grad():
                actor.clip_weights(clip_value=10.0)'''

            states = next_states  # Update state for the next step
            #dones = dones.clone().detach().to(dtype=torch.bool, device=device)  # Convert dones to bool tensor and move to device
            dones = dones.detach().cpu().numpy()  # Convert dones back to numpy array for the next step

            for param, target_param in zip(v_critic.parameters(), v_critic_target.parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
            
            # Optional: Print status for each environment
            '''for i in range(num_envs):
                if dones[i]:
                    print(f"Environment {i} finished with reward {rewards[i]}")'''
        print(f"Episodes [{ep+1}] in each environment ended")

        # TEST
        if video_trigger(ep):
            mean_return, std_return, mean_entropy = test(actor, video_dir, ep) # Test and record video of the simulation
            mean_returns.append(mean_return)
            std_returns.append(std_return)
            mean_entropies.append(mean_entropy)
            torch.save(actor.state_dict(), f"{model_dir}/actor_model_{ep+1}.pth")
            torch.save(v_critic.state_dict(), f"{model_dir}/critic_model_{ep+1}.pth")
        
        #exit(0)
        #print(log_prob)

        '''if(ep + 1) % 100 == 0:
            env.close()  # Close the environment to stop rendering
            env = gym.make("VectorizedContinuousMaze-v0", num_envs=num_envs, render_mode="rgb_array")  # Recreate the environment for next episodes
        '''
        '''# Compute returns for all environments
        returns = compute_returns(np.array(rewards_list))
        returns = torch.tensor(returns, dtype=torch.float32).to(device)  # Convert returns to tensor and move to device
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        log_probs = torch.stack(log_probs).to(device)  # Stack log probabilities and move to device
        '''

        # After episode ended

        actor_losses_stacked = torch.tensor(actor_losses).to(device)  # Stack actor losses and move to device
        mean_actor_loss = torch.mean(actor_losses_stacked)  # Compute mean actor loss
        print(f"Episode {ep+1} Mean Actor Loss: {mean_actor_loss.item():.4f}")
        mean_actor_losses.append(mean_actor_loss.item())

        v_critic_losses_stacked = torch.tensor(v_critic_losses).to(device)  # Stack critic losses and move to device
        mean_v_critic_loss = torch.mean(v_critic_losses_stacked)  # Compute mean critic loss
        print(f"Episode {ep+1} Mean Critic Loss: {mean_v_critic_loss.item():.4f}")
        mean_v_critic_losses.append(mean_v_critic_loss.item())

        '''q_critic_losses_stacked = torch.tensor(q_critic_losses).to(device)  # Stack critic losses and move to device
        mean_q_critic_loss = torch.mean(q_critic_losses_stacked)  # Compute mean critic loss
        print(f"Episode {ep+1} Mean Critic Loss: {mean_q_critic_loss.item():.4f}")
        mean_q_critic_losses.append(mean_q_critic_loss.item())'''


        # Write loss in a file
        with open("./maze_env/log_files/losses.txt", "a") as f:
            f.write(f"Episode {ep+1}: Mean Actor Loss = {mean_actor_loss.item():.4f}\n")

        #if mean_actor_loss.item() < best_loss:
            #best_loss = mean_actor_loss.item()
            
            #torch.save(q_critic.state_dict(), "./maze_env/models/q_critic_best_model_reinforce_7.pth")'''
        

    # Close the environments
    env.close()
    #env_test.close()

    
    # Make graph of the losses
    mean_returns = np.array(mean_returns)
    std_returns = np.array(std_returns)
    mean_entropies = np.array(mean_entropies)

    timesteps = np.arange(0, len(mean_returns) * 5, 5)

    # Plot discounted mean entropy
    plt.plot(timesteps, mean_entropies, label="Average Entropy", color='blue')


    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Entropy")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    #plt.savefig("./maze_env/images/reinforce/entropies_9.png")
    plt.close()

    # Plot mean return
    plt.plot(timesteps, mean_returns, label="Average Return", color='blue')

    # Plot shaded area for ±2*std
    plt.fill_between(timesteps, mean_returns - 2*std_returns, mean_returns + 2*std_returns,
                    color='blue', alpha=0.2, label="±2 Std Dev")

    # Labels and legend
    plt.xlabel("Timesteps (1e3)")
    plt.ylabel("Average Return")
    #plt.title("Average Return")
    plt.legend()
    plt.grid(True)
    #plt.savefig("./maze_env/images/reinforce/returns_reinforce_new_9.png")
    plt.close()

    '''plt.plot(mean_actor_losses)
    plt.xlabel('Episode')
    plt.ylabel('Mean Actor Loss')
    plt.title('Mean Actor Loss Over Episodes')
    plt.savefig("./maze_env/images/mean_actor_loss_16.png")
    plt.close()

    plt.plot(mean_v_critic_losses)
    plt.xlabel('Episode')
    plt.ylabel('Mean V Critic Loss')
    plt.title('Mean V Critic Loss Over Episodes')
    plt.savefig("./maze_env/images/mean_v_critic_loss_16.png")
    plt.close()

    plt.plot(mean_q_critic_losses)
    plt.xlabel('Episode')
    plt.ylabel('Mean Q Critic Loss')
    plt.title('Mean Q Critic Loss Over Episodes')
    plt.savefig("./maze_env/images/mean_q_critic_loss_7.png")
    plt.close()'''