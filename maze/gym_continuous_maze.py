from typing import Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces
from pygame import gfxdraw
import math

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)



def get_intersect_batch(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Vectorized version of get_intersect that handles batches of segments.
    
    :param A: Start points of first segments (batch_size, 2)
    :param B: End points of first segments (batch_size, 2)
    :param C: Start points of second segments (batch_size, 2)
    :param D: End points of second segments (batch_size, 2)
    :return: Intersection points (batch_size, 2) with np.nan for non-intersecting segments
    """
    # Calculate determinants
    det = (B[..., 0] - A[..., 0]) * (C[..., 1] - D[..., 1]) - \
          (C[..., 0] - D[..., 0]) * (B[..., 1] - A[..., 1])
    

    valid_det_mask = det != 0

    # Initialize arrays with NaNs
    t1 = np.full_like(det, np.nan, dtype=np.float32)
    t2 = np.full_like(det, np.nan, dtype=np.float32)

    # Only compute numerators and denominators where det != 0
    t1_numerator = np.empty_like(det, dtype=np.float32)
    t2_numerator = np.empty_like(det, dtype=np.float32)

    # Compute only at valid indices
    t1_numerator[valid_det_mask] = (
        (C[..., 0][valid_det_mask] - A[..., 0][valid_det_mask]) * \
        (C[..., 1][valid_det_mask] - D[..., 1][valid_det_mask]) - \
        (C[..., 0][valid_det_mask] - D[..., 0][valid_det_mask]) * \
        (C[..., 1][valid_det_mask] - A[..., 1][valid_det_mask])
    )

    t2_numerator[valid_det_mask] = (
        (B[..., 0][valid_det_mask] - A[..., 0][valid_det_mask]) * \
        (C[..., 1][valid_det_mask] - A[..., 1][valid_det_mask]) - \
        (C[..., 0][valid_det_mask] - A[..., 0][valid_det_mask]) * \
        (B[..., 1][valid_det_mask] - A[..., 1][valid_det_mask])
    )

    # Compute t1 and t2 only where det != 0
    t1[valid_det_mask] = t1_numerator[valid_det_mask] / det[valid_det_mask]
    t2[valid_det_mask] = t2_numerator[valid_det_mask] / det[valid_det_mask]
    
    '''# Calculate t1 and t2
    t1_numerator = (C[..., 0] - A[..., 0]) * (C[..., 1] - D[..., 1]) - \
                (C[..., 0] - D[..., 0]) * (C[..., 1] - A[..., 1])
    t1 = t1_numerator / det
    
    t2_numerator = (B[..., 0] - A[..., 0]) * (C[..., 1] - A[..., 1]) - \
                (C[..., 0] - A[..., 0]) * (B[..., 1] - A[..., 1])
    t2 = t2_numerator / det'''
    
    # Find valid intersections (where 0 <= t1, t2 <= 1)
    valid = (t1 >= 0) & (t1 <= 1) & (t2 >= 0) & (t2 <= 1) & valid_det_mask
    
    # Calculate intersection points
    xi = A[..., 0] + t1 * (B[..., 0] - A[..., 0])
    yi = A[..., 1] + t1 * (B[..., 1] - A[..., 1])
    
    # Set invalid intersections to nan
    xi = np.where(valid, xi, np.nan)
    yi = np.where(valid, yi, np.nan)
    
    return np.stack([xi, yi], axis=-1)

# L1 distance function
def l1_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate the L1 distance between two points.
    
    :param a: First arraay of points
    :param b: Second array of points
    :return: L1 distances
    """
    return 15*np.abs(a[:, 0] - b[:, 0]) + np.abs(a[:, 1] - b[:, 1])

# Y distance function
def y_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate the y distance between two points.
    
    :param a: First array of points (2D numpy array)
    :param b: Second array of points (2D numpy array)
    :return: y distances
    """
    return np.abs(a[:, 1] - b[:, 1])

def x_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate the x distance between two points.
    
    :param a: First array of points (2D numpy array)
    :param b: Second array of points (2D numpy array)
    :return: x distances
    """
    return np.abs(a[:, 0] - b[:, 0])

class ContinuousMaze(gym.Env):
    """Continuous maze environment with vectorized operations for parallel trajectories."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, num_envs: int = 1, render_mode: str = "human"):
        super().__init__()
        self.num_envs = num_envs
        self.render_mode = render_mode
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_envs,2), dtype=np.float64)
        self.observation_space = spaces.Box(low=-12.0, high=12.0, shape=(self.num_envs,2), dtype=np.float64)

        self.total_steps = 0
        self.timesteps = np.zeros(self.num_envs, dtype=int)
        self.max_steps = 1000
        self.mask = np.zeros(self.num_envs, dtype=bool)

        # Start positions
        #self.start_pos = np.array([[1.0 - math.cos(math.radians(18)), -2.0 + math.sin(math.radians(18))]] * num_envs)
        self.start_pos = np.array([[0.0, -11.0]] * num_envs)
    
        # Goal positions
        arr = np.array([[-11.0, 11.0], [11.0, 11.0]])
        self.goal_pos = np.repeat(arr[np.newaxis, :, :], self.num_envs, axis=0)
        

        # Distance within which the goal is considered reached
        self.goal_threshold = 0.5
        
        # For rendering
        self.screen = None
        self.isopen = True
        self.all_pos = []
        self.pos = self.start_pos.copy()
        
        # Walls [(x, y) = (col, row)]
        self.walls = np.array(
            [
            [[12.0, -12.0], [12.0, 12.0]],
            [[-12.0, 12.0], [12.0, 12.0]],
            [[-12.0, -12.0], [12.0, -12.0]],
            [[-12.0, -12.0], [-12.0, 12.0]],

            [[-10.0, 12.0], [-10.0, 0.0]],
            [[10.0, 12.0], [10.0, 0.0]],
            [[-1.0, -12.0], [-1.0, -2.0]],
            [[1.0, -12.0], [1.0, -2.0]],
            [[-12.0, -2.0], [-1.0, -2.0]],
            [[1.0, -2.0], [12.0, -2.0]],
            [[-10.0, 0.0], [10.0, 0.0]],
            ]
        )

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        #self.steps = 0

        self.pos[self.mask] = np.broadcast_to(self.start_pos, (self.num_envs, 2))[self.mask]
        self.timesteps[self.mask] = 0
        #self.steps[self.mask] = 0
        self.all_pos = [self.pos.copy()]
        if np.all(self.mask):
            self.total_steps = 0
        self.mask = np.zeros(self.num_envs, dtype=bool)
        #print(self.pos)
        info = {"timestep": self.timesteps.copy()}
        
        return self.pos.copy(), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
        # Ensure action has shape (num_envs, 2)
        
        if action.shape != (self.num_envs, 2):
            action = np.broadcast_to(action, (self.num_envs, 2))

        self.total_steps += 1 # Increment steps
        self.timesteps += 1

        new_pos = self.pos + action

        hit_walls = [] # To collect hit wall information
        
        # Vectorized wall collision detection
        for wall in self.walls:
            # Broadcast wall segments to match batch size
            wall_start = np.broadcast_to(wall[0], (self.num_envs, 2))
            wall_end = np.broadcast_to(wall[1], (self.num_envs, 2))
            
            # Find intersections for all agents with this wall
            intersections = get_intersect_batch(wall_start, wall_end, self.pos, new_pos)
            
            # Find which agents hit this wall
            hit_wall = ~np.isnan(intersections[:, 0])
            hit_walls.append(hit_wall) # Collect hit wall information
                       
            # For agents that hit the wall, revert to previous position
            new_pos[hit_wall] = self.pos[hit_wall]

        
        hit_any_wall = np.any(hit_walls, axis=0) # Combine results from all walls
        
        self.pos = new_pos
        self.all_pos.append(self.pos.copy())

        # Check distance to goal
        '''dist_to_goal0 = np.linalg.norm(self.pos - self.goal_pos[:, 0, :], axis=1)
        dist_to_goal1 = np.linalg.norm(self.pos - self.goal_pos[:, 1, :], axis=1)
        terminated = np.logical_or(dist_to_goal0 < self.goal_threshold, dist_to_goal1 < self.goal_threshold)'''

        # L1 distance to goals
        l1_dist_to_goal0 = l1_distance(self.pos, self.goal_pos[:, 0, :])
        l1_dist_to_goal1 = l1_distance(self.pos, self.goal_pos[:, 1, :])

        
        #terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = self.total_steps >= self.max_steps
        '''if self.steps >= self.max_steps:
            print(truncated)
            exit(0)'''
        #truncated = np.array([end_condition] * self.num_envs, dtype=bool)
        '''if end_condition:
            print(hit_any_wall)'''
        
        # Mask for self.pos y coordinate greater than -2 and less than 0
        mask_y = np.logical_and(self.pos[:, 1] > -2.0, self.pos[:, 1] < 0.0)
        # Mask for self.pos x coordinate between -12 and -10 and 10 and 12
        mask_x = np.logical_or(
            self.pos[:, 0] < -10.0,
            self.pos[:, 0] > 10.0
        )

        # Check if goal reached
        terminated = self.pos[:, 1] > 10.5
        #mask_goal_y = self.pos[:, 1] > 10.5
        #mask_goal_x = mask_x
        #terminated = np.logical_and(mask_goal_y, mask_goal_x)

        '''mask_1 = self.pos[:, 1] <= -2.0
        mask_2 = np.logical_and(mask_y, ~mask_x)
        mask_3 = np.logical_and(mask_y, mask_x)
        mask_4 = self.pos[:, 1] >= 0.0'''


        
        self.mask = terminated | truncated


        # Mask for subgoal 1
        mask_subgoal1 = self.pos[:, 1] > -2.0
        # Mask for subgoal 2
        mask_subgoal2 = np.logical_or(self.pos[:, 0] < -10.0, self.pos[:, 0] > 10.0)
        # Mask for subgoal 3
        mask_subgoal3 = self.pos[:, 1] > 0.0

        # Calculate Y and X distances to goals
        y_dist_to_goal0 = y_distance(self.pos, self.goal_pos[:, 0, :])
        y_dist_to_goal1 = y_distance(self.pos, self.goal_pos[:, 1, :])
        x_dist_to_goal0 = x_distance(self.pos, self.goal_pos[:, 0, :])
        x_dist_to_goal1 = x_distance(self.pos, self.goal_pos[:, 1, :])


        # Calculate L1 distance to goals
        '''l1_dist_to_goal0 = l1_distance(self.pos, self.goal_pos[:, 0, :])
        l1_dist_to_goal1 = l1_distance(self.pos, self.goal_pos[:, 1, :])'''

        # Set rewards and termination
        #time_penalty = -0.1  # Small penalty for each step taken
        reward = np.zeros(self.num_envs, dtype=np.float32)
        '''reward[~hit_any_wall & mask_y & ~mask_x] = -np.minimum(x_dist_to_goal0[~hit_any_wall & mask_y & ~mask_x], x_dist_to_goal1[~hit_any_wall & mask_y & ~mask_x])
        reward[~hit_any_wall & ~mask_y] = -np.minimum(y_dist_to_goal0[~hit_any_wall & ~mask_y], y_dist_to_goal1[~hit_any_wall & ~mask_y])
        reward[~hit_any_wall & mask_y & mask_x] = -np.minimum(l1_dist_to_goal0[~hit_any_wall & mask_y & mask_x], l1_dist_to_goal1[~hit_any_wall & mask_y & mask_x])
        '''
        '''reward[mask_y & ~mask_x] = -np.minimum(x_dist_to_goal0[mask_y & ~mask_x], x_dist_to_goal1[mask_y & ~mask_x])
        reward[~mask_y] = -np.minimum(y_dist_to_goal0[~mask_y], y_dist_to_goal1[~mask_y])
        reward[mask_y & mask_x] = -np.minimum(l1_dist_to_goal0[mask_y & mask_x], l1_dist_to_goal1[mask_y & mask_x])'''

        '''reward[mask_y & (~mask_x)] = -np.minimum(x_dist_to_goal0[mask_y & (~mask_x)], x_dist_to_goal1[mask_y & (~mask_x)])
        reward[(~mask_y) | mask_x] = -np.minimum(y_dist_to_goal0[(~mask_y) | mask_x], y_dist_to_goal1[(~mask_y) | mask_x])'''

        mask_initial_corridor = self.pos[:, 1] < -3.0
        #hc_centre = -1.0
        '''cp_0 = (np.square(self.pos[:, 0] + 10.0) + np.square(self.pos[:, 1]) >= 0.25) & (np.square(self.pos[:, 0] + 10.0) + np.square(self.pos[:, 1]) <= 2.25)
        cp_1 = (np.square(self.pos[:, 0] - 10.0) + np.square(self.pos[:, 1]) >= 0.25) & (np.square(self.pos[:, 0] - 10.0) + np.square(self.pos[:, 1]) <= 2.25)
        h0 = (self.pos[:, 0] > -10.0) & (self.pos[:, 0] < -9.0)
        h1 = (self.pos[:, 0] > 9.0) & (self.pos[:, 0] < 10.0)
        v = (self.pos[:, 1] > -1.5) & (self.pos[:, 1] < -0.5)'''

        '''a = (self.pos[:, 0] > -0.5) & (self.pos[:, 0] < 0.5) & (self.pos[:, 1] > -11.0) & (self.pos[:, 1] <= -1.5)
        b = (self.pos[:, 1] > -1.5) & (self.pos[:, 1] < -0.5) & (self.pos[:, 0] > -11.5) & (self.pos[:, 0] < 11.5)
        c = (self.pos[:, 0] > -11.5) & (self.pos[:, 0] < -10.5) & (self.pos[:, 1] > -0.5)
        d = (self.pos[:, 0] > 10.5) & (self.pos[:, 0] < 11.5) & (self.pos[:, 1] > -0.5)'''

        #a = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] < -11.75) & (self.pos[:, 1] > -10.25)
        '''a1 = (self.pos[:, 1] < -11.9)
        a2 = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] > -10.1)'''
        a1 = (self.pos[:, 1] < -11.75)
        a2 = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] > -10.25)

        #b = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] > 11.75) & (self.pos[:, 1] < 10.25)
        '''b1 = (self.pos[:, 1] > 11.9)
        b2 = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] < 10.1)'''
        b1 = (self.pos[:, 1] > 11.75)
        b2 = (self.pos[:, 1] > 0.0) & (self.pos[:, 1] < 10.25)

        #c = (self.pos[:, 0] > -10.1) & (self.pos[:, 0] < 10.1) & (self.pos[:, 1] > -0.1)
        c = (self.pos[:, 0] > -10.25) & (self.pos[:, 0] < 10.25) & (self.pos[:, 1] > -0.25)


        # Horizontal corridor
        reward[~hit_any_wall & mask_y & (~mask_x)] = 2 * 1/(np.minimum(x_dist_to_goal0[~hit_any_wall & mask_y & (~mask_x)], x_dist_to_goal1[~hit_any_wall & mask_y & (~mask_x)]))
        
        reward[~hit_any_wall & (~mask_y | mask_x)] = 2 * 1/np.minimum(y_dist_to_goal0[~hit_any_wall & (~mask_y | mask_x)], y_dist_to_goal1[~hit_any_wall & (~mask_y | mask_x)])
        
        # Initial vertical corridor
        #reward[~hit_any_wall & (~mask_y) & (~mask_x)] = 13.0 * 1/np.minimum(y_dist_to_goal0[~hit_any_wall & (~mask_y) & (~mask_x)], y_dist_to_goal1[~hit_any_wall & (~mask_y) & (~mask_x)])
        
        # Two veritical corridors
        #reward[~hit_any_wall & (~mask_y & mask_x)] = 10.0 * 1/np.minimum(l1_dist_to_goal0[~hit_any_wall & (~mask_y & mask_x)], l1_dist_to_goal1[~hit_any_wall & (~mask_y & mask_x)])
        
        # Intersection between the horizontal corridor and the two vertical corridors
        #reward[~hit_any_wall & (mask_y & mask_x)] = 10.0 * 1/np.minimum(l1_dist_to_goal0[~hit_any_wall & (mask_y & mask_x)], l1_dist_to_goal1[~hit_any_wall & (mask_y & mask_x)])
        
        reward[~hit_any_wall & mask_subgoal1] += 1.0 # Reward for reaching subgoal 1
        ###reward[~hit_any_wall & mask_subgoal2] += 1.5 # Reward for reaching subgoal 2
        reward[~hit_any_wall & mask_subgoal2] += 2.0 # Reward for reaching subgoal 2
        reward[~hit_any_wall & mask_subgoal3] += 2.0 # Reward for reaching subgoal 3
        #reward[~hit_any_wall & mask_subgoal3] *= 1.5 # Reward for reaching subgoal 3
        reward[hit_any_wall] = -1.0 # Large penalty for hitting a wall
        reward[mask_initial_corridor] += -0.5
        reward[a1 | a2 | b1 | b2 | c] += -1.0
        #reward[a | b | c | d] += 2.0
        #reward[~hit_any_wall & ((cp_0 | cp_1) | ((h0 | h1) & v))] += 2.0
        #reward += -0.001 * self.timesteps # Small time penalty for each step taken
        ####reward[terminated] = 100.0 + (0.99**self.timesteps[terminated]) * 1000.0 # Reward for reaching one of the two goals
        reward[terminated] = 1000.0 # Reward for reaching one of the two goals 
       

        '''reward[~hit_any_wall & mask_1] = -4.0 - 0.1 * np.minimum(y_dist_to_goal0[~hit_any_wall & mask_1], y_dist_to_goal1[~hit_any_wall & mask_1])
        reward[~hit_any_wall & mask_2] = -2.0 - 0.1 * np.minimum(x_dist_to_goal0[~hit_any_wall & mask_2], x_dist_to_goal1[~hit_any_wall & mask_2])
        reward[~hit_any_wall & mask_3] = -1.5 - 0.1 * np.minimum(x_dist_to_goal0[~hit_any_wall & mask_3], x_dist_to_goal1[~hit_any_wall & mask_3])
        reward[~hit_any_wall & mask_4] = -0.1 * np.minimum(y_dist_to_goal0[~hit_any_wall & mask_4], y_dist_to_goal1[~hit_any_wall & mask_4])
        reward[hit_any_wall] = -10.0 # Large penalty for hitting a wall'''
        #reward[~hit_any_wall & mask_subgoal1] += 1.0 # Reward for reaching subgoal 1
        #reward[~hit_any_wall & mask_subgoal2] += 0.5 # Reward for reaching subgoal 2
        #reward[~hit_any_wall & mask_subgoal3] += 2.5 # Reward for reaching subgoal 3
        #reward[terminated] = 100.0 # Reward for reaching one of the two goals

        

        # Check for NaN values in rewards
        if np.isnan(reward).any():
            if np.isnan(reward[hit_any_wall]).any():
                print("Warning: NaN values in rewards for agents that hit walls. Setting to -10.0.")

            if np.isnan(reward[~hit_any_wall]).any():
                print("Warning: NaN values in rewards for agents that did not hit walls. Setting to -0.1 * distance to goal.")
            
            if np.isnan(reward[terminated]).any():
                print("Warning: NaN values in rewards for agents that reached the goal. Setting to 100.0.")
            print(reward)
            print(terminated)
            print(truncated)
        
            exit(0)

        #reward = np.zeros(self.num_envs, dtype=np.float32)
        #info = [{} for _ in range(self.num_envs)]
        info = {"timestep": self.timesteps.copy()}
        
        return self.pos.copy(), reward, terminated, truncated, info

    def render(self, mode: str = "human"):
        # For simplicity, I'll only render the first agent's trajectory
        '''if self.num_envs > 1:
            print("Warning: Only rendering first agent's trajectory")'''
            
        screen_dim = 500
        bound = 13
        scale = screen_dim / (bound * 2)
        offset = screen_dim // 2

        if self.screen is None:
            pygame.init()
            try:
                pygame.display.list_modes()
            except:
                import os
                os.environ["SDL_VIDEODRIVER"] = "dummy"
            self.screen = pygame.display.set_mode((screen_dim, screen_dim))

        self.surf = pygame.Surface((screen_dim, screen_dim))
        self.surf.fill(BLACK)

        # Plot all past positions of the agent
        for pos in [p[0] for p in self.all_pos]:
            x, y = pos * scale + offset
            gfxdraw.filled_circle(self.surf, int(x), int(y), 1, BLUE)

        # Square size (length of one side)
        square_size = 7
        
        # Plot the last position of the agent
        last_pos = self.all_pos[-1][0]
        x, y = last_pos * scale + offset
        #gfxdraw.filled_circle(self.surf, int(x), int(y), 1, RED)
        square = pygame.Rect(int(x - square_size / 2), int(y - square_size / 2), square_size, square_size)
        pygame.draw.rect(self.surf, RED, square)

        # Plot walls
        for wall in self.walls:
            x1, y1 = wall[0] * scale + offset
            x2, y2 = wall[1] * scale + offset
            gfxdraw.line(self.surf, int(x1), int(y1), int(x2), int(y2), WHITE)

        # Plot goal positions
        for goal in self.goal_pos[0]:
            x, y = goal * scale + offset
            #gfxdraw.filled_circle(self.surf, int(x), int(y), 1, GREEN)
            size = 5  # Length of each arm of the cross

            # Draw two intersecting lines to form a cross
            pygame.draw.line(self.surf, GREEN, (x - size, y - size), (x + size, y + size), width=2)
            pygame.draw.line(self.surf, GREEN, (x - size, y + size), (x + size, y - size), width=2)

        self.surf = pygame.transform.flip(self.surf, flip_x=False, flip_y=True)
        self.screen.blit(self.surf, (0, 0))

        if self.render_mode == "human":
            pygame.display.flip()
        elif self.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))
        else:
            return self.isopen

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.isopen = False
