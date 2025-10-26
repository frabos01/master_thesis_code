import gymnasium as gym

gym.register(
    id="VectorizedContinuousMaze-v0",
    entry_point="maze_env.gym_continuous_maze:ContinuousMaze",
    max_episode_steps=10000,
    # This version explicitly expects num_envs to be provided
    kwargs={'num_envs': None}  # Must be specified when making the env
)